"""Full HITS (doc/HITS_后见截获时间自模仿_构思方案.md, part 2): PPO plus self-imitation replay.

_update is the vendored skrl PPO update (third_party/skrl/skrl/agents/torch/ppo/ppo.py,
PPO._update) with one addition: after each minibatch's PPO backward, the HITS
replay loss of the paired replay chunk is backpropagated into the same gradients,
before gradient clipping and the optimizer step. The replay loss is the TSIL
authors' positive-gap SIL loss (utils/tsil_ppo.py: positive_gap_losses) with a
per-transition efficiency 1 + p_t.

Observation and value normalization stay the baseline's RunningStandardScalers.
With env.margin.hitsReplayCoef = 0 no replay forward pass runs and replay
sampling uses its own generator, so training equals PPO bit for bit (the
archive is still recorded and rescored, which touches neither).
"""

import copy
import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F

from skrl.agents.torch.ppo import PPO
from skrl.resources.schedulers.torch import KLAdaptiveLR

from utils.hits_replay import HITSReplay
from utils.tsil_ppo import positive_gap_losses

# Archived success actions whose log-likelihood is compared before and after an update.
_REFERENCE_SAMPLES = 1024


class HITSPPO(PPO):
    def __init__(self, models, memory=None, observation_space=None, action_space=None, device=None,
                 cfg=None, hits_env=None):
        if hits_env is None or getattr(hits_env, "hits_mode", "off") != "replay":
            raise ValueError("HITSPPO needs an environment with env.margin.hits = replay")
        configured = copy.deepcopy(cfg or {})
        if configured.get("rewards_shaper") is not None:
            raise ValueError("HITS replay rebuilds returns from raw reward components; rewards_shaper must be None")
        if configured.get("time_limit_bootstrap", False):
            raise ValueError("HITS replay keeps the finite task budget; disable time_limit_bootstrap")
        super().__init__(models=models, memory=memory, cfg=configured, observation_space=observation_space,
                         action_space=action_space, device=device)
        settings = hits_env.margin_settings
        self.hits_env = hits_env
        self._replay_coefficient = float(settings["hitsReplayCoef"])
        self._replay_value_coefficient = float(settings["hitsReplayValueCoef"])
        self.replay = None
        if self.memory is not None:
            policy = models["policy"]
            scaler_size = getattr(self._state_preprocessor, "running_mean", None)
            observation_size = (scaler_size.numel() if scaler_size is not None
                                else int(observation_space.shape[0]))
            scales = getattr(hits_env, "reward_scales", {})
            self.replay = HITSReplay(
                hits_env, observation_size=observation_size,
                history_frames=getattr(policy, "stacked_history_frames", 1),
                action_size=policy.num_actions, gamma=self._discount_factor,
                success_reward=scales.get("pick_up", 50.), shaping_scale=scales.get("margin_shaping", 0.),
                device=self.device, static_prefix_size=getattr(policy, "num_features", 0),
                seed=int(hits_env.cfg.get("seed", 0)) + 7919)

    def record_transition(self, states, actions, rewards, next_states, terminated, truncated,
                          infos, timestep, timesteps):
        super().record_transition(states, actions, rewards, next_states, terminated, truncated,
                                  infos, timestep, timesteps)
        if self.replay is None:
            return
        info = infos.get("hits") if isinstance(infos, dict) else None
        if info is None:
            raise ValueError("HITS replay: the environment did not publish infos['hits']")
        self.replay.record(states, actions, info)

    # -------------------------------------------------------------------- replay
    @torch.no_grad()
    def _screen_gap(self, raw_states, returns):
        states = self._state_preprocessor(raw_states)
        target = self._value_preprocessor(returns)
        values, _, _ = self.value.act({"states": states}, role="value")
        return (target - values).clamp_min(0).reshape(-1)

    def _prepare_replay(self):
        """This update's replay sample (None while warming up or with coefficient 0)."""
        if self.replay is None:
            return None
        self.replay.begin_update()
        if self._replay_coefficient <= 0:
            return None
        return self.replay.prepare(self._screen_gap)

    def _replay_loss(self, selection, indices):
        batch = selection.get_batch(indices)
        states = self._state_preprocessor(batch["states"])
        target = self._value_preprocessor(batch["returns"])
        _, log_prob, _ = self.policy.act({"states": states, "taken_actions": batch["actions"]}, role="policy")
        values, _, _ = self.value.act({"states": states}, role="value")
        policy_loss, value_loss, gap, _ = positive_gap_losses(log_prob, values, target, batch["efficiency"])
        loss = self._replay_coefficient * (policy_loss + self._replay_value_coefficient * value_loss)
        metrics = torch.stack((policy_loss.detach(), value_loss.detach(), (gap.detach() > 0).float().mean(),
                               log_prob.detach().mean()))
        return loss, metrics

    @torch.no_grad()
    def _reference_log_likelihood(self, selection, indices):
        if not indices.numel():
            return None
        batch = selection.get_batch(indices)
        _, log_prob, _ = self.policy.act({"states": self._state_preprocessor(batch["states"]),
                                          "taken_actions": batch["actions"]}, role="policy")
        return log_prob.mean()

    def _track_replay(self, selection, totals, updates, reference):
        self.track_data("HITS Replay / active", float(selection is not None))
        if self.replay is not None:
            for name, value in self.replay.stats().items():
                self.track_data("HITS Archive / " + name, value)
        if selection is None:
            return
        for name, value in selection.stats.items():
            self.track_data("HITS Replay / " + name, value)
        if updates:
            values = (totals / updates).cpu().tolist()
            for name, value in zip(("policy loss", "value loss", "positive fraction", "logp"), values):
                self.track_data("HITS Replay / " + name, value)
        before, after = reference
        if before is not None:
            self.track_data("HITS Replay / logp change", (after - before).item())

    # ------------------------------------------------------- vendored PPO update
    def _update(self, timestep: int, timesteps: int) -> None:
        """PPO._update (vendored skrl) plus the HITS replay loss; see the module docstring."""
        def compute_gae(rewards: torch.Tensor,
                        dones: torch.Tensor,
                        values: torch.Tensor,
                        next_values: torch.Tensor,
                        discount_factor: float = 0.99,
                        lambda_coefficient: float = 0.95) -> torch.Tensor:
            advantage = 0
            advantages = torch.zeros_like(rewards)
            not_dones = dones.logical_not()
            memory_size = rewards.shape[0]

            # advantages computation
            for i in reversed(range(memory_size)):
                next_values = values[i + 1] if i < memory_size - 1 else last_values
                advantage = rewards[i] - values[i] + discount_factor * not_dones[i] * (next_values + lambda_coefficient * advantage)
                advantages[i] = advantage
            # returns computation
            returns = advantages + values
            # normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            return returns, advantages

        # compute returns and advantages
        with torch.no_grad():
            self.value.train(False)
            last_values, _, _ = self.value.act({"states": self._state_preprocessor(self._current_next_states.float())}, role="value")
            self.value.train(True)
        last_values = self._value_preprocessor(last_values, inverse=True)

        values = self.memory.get_tensor_by_name("values")
        returns, advantages = compute_gae(rewards=self.memory.get_tensor_by_name("rewards"),
                                          dones=self.memory.get_tensor_by_name("terminated"),
                                          values=values,
                                          next_values=last_values,
                                          discount_factor=self._discount_factor,
                                          lambda_coefficient=self._lambda)
        explained_variance = 1 - (returns - values).var() / returns.var().clamp_min(1e-8)

        self.memory.set_tensor_by_name("values", self._value_preprocessor(values, train=True))
        self.memory.set_tensor_by_name("returns", self._value_preprocessor(returns, train=True))
        self.memory.set_tensor_by_name("advantages", advantages)
        self.track_data("Value / Explained variance", explained_variance.item())

        # HITS: rescoring and the replay sample (dedicated generator, no global RNG).
        selection = self._prepare_replay()

        # sample mini-batches from memory
        sampled_batches = self.memory.sample_all(names=self._tensors_names, mini_batches=self._mini_batches)

        reference_indices = None
        reference_before = None
        if selection is not None:
            reference_indices = torch.arange(min(len(selection), _REFERENCE_SAMPLES), device=self.device)
            reference_before = self._reference_log_likelihood(selection, reference_indices)
        replay_totals = torch.zeros(4, device=self.device)
        replay_updates = 0

        cumulative_policy_loss = 0
        cumulative_entropy_loss = 0
        cumulative_value_loss = 0

        # learning epochs
        for epoch in range(self._learning_epochs):
            kl_divergences = []
            replay_batches = None
            if selection is not None:
                permutation = torch.randperm(len(selection), generator=self.replay.generator, device=self.device)
                replay_batches = torch.tensor_split(permutation, self._mini_batches)

            # mini-batches loop
            for batch_index, (sampled_states, sampled_actions, sampled_log_prob, sampled_values,
                              sampled_returns, sampled_advantages) in enumerate(sampled_batches):

                sampled_states = self._state_preprocessor(sampled_states, train=not epoch)

                _, next_log_prob, _ = self.policy.act({"states": sampled_states, "taken_actions": sampled_actions}, role="policy")
                # compute approximate KL divergence
                with torch.no_grad():
                    ratio = next_log_prob - sampled_log_prob
                    kl_divergence = ((torch.exp(ratio) - 1) - ratio).mean()
                    kl_divergences.append(kl_divergence)

                # early stopping with KL divergence
                if self._kl_threshold and kl_divergence > self._kl_threshold:
                    break

                # compute entropy loss
                if self._entropy_loss_scale:
                    entropy_loss = -self._entropy_loss_scale * self.policy.get_entropy(role="policy").mean()
                else:
                    entropy_loss = 0

                # compute policy loss
                ratio = torch.exp(next_log_prob - sampled_log_prob)
                surrogate = sampled_advantages * ratio
                surrogate_clipped = sampled_advantages * torch.clip(ratio, 1.0 - self._ratio_clip, 1.0 + self._ratio_clip)

                policy_loss = -torch.min(surrogate, surrogate_clipped).mean()

                # compute value loss
                predicted_values, _, _ = self.value.act({"states": sampled_states}, role="value")

                if self._clip_predicted_values:
                    predicted_values = sampled_values + torch.clip(predicted_values - sampled_values,
                                                                   min=-self._value_clip,
                                                                   max=self._value_clip)
                value_loss = self._value_loss_scale * F.mse_loss(sampled_returns, predicted_values)

                # optimization step
                self.optimizer.zero_grad()
                (policy_loss + entropy_loss + value_loss).backward()
                # HITS: the paired replay chunk adds to the same gradients.
                if replay_batches is not None and replay_batches[batch_index].numel():
                    replay_loss, replay_metrics = self._replay_loss(selection, replay_batches[batch_index])
                    replay_loss.backward()
                    replay_totals += replay_metrics
                    replay_updates += 1
                if self._grad_norm_clip > 0:
                    if self.policy is self.value:
                        nn.utils.clip_grad_norm_(self.policy.parameters(), self._grad_norm_clip)
                    else:
                        nn.utils.clip_grad_norm_(itertools.chain(self.policy.parameters(), self.value.parameters()), self._grad_norm_clip)
                self.optimizer.step()

                # update cumulative losses
                cumulative_policy_loss += policy_loss.item()
                cumulative_value_loss += value_loss.item()
                if self._entropy_loss_scale:
                    cumulative_entropy_loss += entropy_loss.item()

            # update learning rate
            if self._learning_rate_scheduler:
                if isinstance(self.scheduler, KLAdaptiveLR):
                    self.scheduler.step(torch.tensor(kl_divergences).mean())
                else:
                    self.scheduler.step()

        # record data
        self.track_data("Loss / Policy loss", cumulative_policy_loss / (self._learning_epochs * self._mini_batches))
        self.track_data("Loss / Value loss", cumulative_value_loss / (self._learning_epochs * self._mini_batches))
        if self._entropy_loss_scale:
            self.track_data("Loss / Entropy loss", cumulative_entropy_loss / (self._learning_epochs * self._mini_batches))

        if self._learning_rate_scheduler:
            self.track_data("Learning / Learning rate", self.scheduler.get_last_lr()[0])

        reference_after = (self._reference_log_likelihood(selection, reference_indices)
                           if reference_before is not None else None)
        self._track_replay(selection, replay_totals, replay_updates, (reference_before, reference_after))
