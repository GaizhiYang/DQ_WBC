"""ESRA-v2 training side: PPO plus the privileged interception supervision.

doc/ESRA-v2_具身拦截监督的动态抓取选择_顶会构思方案.md, section 4.5:

    L = L_PPO + lambda(t) * w_aux * (w_sel L_sel + w_tau L_tau + w_pos L_p) + w_cons L_cons

_update is the vendored skrl PPO update (third_party/skrl/skrl/agents/torch/ppo/ppo.py,
PPO._update, as in utils/hits_ppo.py) with one addition per minibatch: the
auxiliary losses of modules.esra.esra_losses, computed from the same actor
forward pass. Their labels are the raw critic-only privileged block of each
sample's newest frame (memory stores raw states; the actor never reads it).

lambda(t) (modules.esra.esra_lambda) is 0 until the online T reaches its
held-out gate (env.esra.gateMae; a fixed or analytic T passes at once), 1 until
T freezes (env.margin.onlineFreezeFraction), then falls linearly to 0 at
env.esra.annealEndFraction, so the final objective is PPO's.

When the fixed wrist camera cannot measure a pose, the controller ignores
the sampled action. These transitions remain in GAE and value regression,
but contribute no actor, entropy, KL or auxiliary terms.

Without env.esra.supervision (the unsupervised cell of the 2x2 design) every
auxiliary weight is zero and the actor uses PPO on controlled steps; the
attention diagnostics are still logged. w_cons is constant, as in the doc: L_cons
uses no privileged information and stays as a commitment prior.

ESRAStateScaler is the RunningStandardScaler that the ESRA actor needs: the
geometry channels it un-normalizes are standardized without the +-5 sigma
clip, which would otherwise corrupt narrow-variance angles such as a tilting
object's roll. Its state dict equals the parent's.
"""

import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F

from skrl.agents.torch.ppo import PPO
from skrl.resources.preprocessors.torch import RunningStandardScaler
from skrl.resources.schedulers.torch import KLAdaptiveLR

from modules.esra import esra_lambda, esra_losses


class ESRAStateScaler(RunningStandardScaler):
    """RunningStandardScaler whose `unclipped` channels skip the clip (statistics unchanged)."""

    def __init__(self, size, unclipped=(), epsilon=1e-8, clip_threshold=5.0, device=None):
        super().__init__(size, epsilon=epsilon, clip_threshold=clip_threshold, device=device)
        mask = torch.zeros(self.running_mean.numel(), dtype=torch.bool, device=self.device)
        index = torch.as_tensor(list(unclipped), dtype=torch.long, device=self.device)
        if index.numel() and (int(index.min()) < 0 or int(index.max()) >= mask.numel()):
            raise ValueError("ESRAStateScaler channels must lie inside the observation")
        mask[index] = True
        # Not persistent: checkpoints keep the plain RunningStandardScaler format.
        self.register_buffer("unclipped_mask", mask, persistent=False)

    def _compute(self, x, train=False, inverse=False):
        if train:
            if x.dim() == 3:
                self._parallel_variance(torch.mean(x, dim=(0, 1)), torch.var(x, dim=(0, 1)),
                                        x.shape[0] * x.shape[1])
            else:
                self._parallel_variance(torch.mean(x, dim=0), torch.var(x, dim=0), x.shape[0])
        mean = self.running_mean.float()
        std = torch.sqrt(self.running_variance.float())
        clip = self.clip_threshold
        if inverse:
            return std * torch.where(self.unclipped_mask, x, torch.clamp(x, min=-clip, max=clip)) + mean
        standardized = (x - mean) / (std + self.epsilon)
        return torch.where(self.unclipped_mask, standardized,
                           torch.clamp(standardized, min=-clip, max=clip))

    def unnormalize(self, normalized, start=0):
        """Raw values of the channels [start, start + width) from their standardized values.

        Exact on unclipped channels (the policy checks its geometry channels are);
        clipped channels may come back saturated, so callers read only the former.
        """
        end = start + normalized.shape[-1]
        mean = self.running_mean[start:end].float()
        std = torch.sqrt(self.running_variance[start:end].float())
        return normalized * (std + self.epsilon) + mean


class ESRASchedule:
    """Checkpointed state of lambda(t): whether T has passed its gate, and when."""

    def __init__(self, device="cpu"):
        self.gate_open = False
        self.gate_step = -1
        self.device = device

    def state_dict(self):
        return {"gate_open": torch.tensor(self.gate_open), "gate_step": torch.tensor(self.gate_step)}

    def load_state_dict(self, state):
        self.gate_open = bool(state["gate_open"])
        self.gate_step = int(state["gate_step"])

    def eval(self):
        return self


class ESRAPPO(PPO):
    def __init__(self, models, memory=None, observation_space=None, action_space=None, device=None,
                 cfg=None, esra_env=None):
        policy = models["policy"]
        if getattr(policy, "esra_selector", None) is None:
            raise ValueError("ESRAPPO needs the ESRA-v2 actor (env.esra.enabled)")
        if esra_env is None or not hasattr(esra_env, "cfg"):
            raise ValueError("ESRAPPO needs the environment for the lambda schedule")
        super().__init__(models=models, memory=memory, cfg=cfg, observation_space=observation_space,
                         action_space=action_space, device=device)
        if not isinstance(self._state_preprocessor, ESRAStateScaler):
            raise ValueError("ESRAPPO needs ESRAStateScaler as the state preprocessor")
        policy.attach_state_scaler(self._state_preprocessor)
        settings = esra_env.cfg["env"]["esra"]
        margin = esra_env.cfg["env"].get("margin", {})
        self.esra_env = esra_env
        tracker = getattr(esra_env, "perception", None)
        self.missing_pose_index = (esra_env.perception_obs_index
                                   if getattr(tracker, "wrist_only", False) else None)
        self.esra_supervision = bool(settings["supervision"])
        weight = float(settings["auxWeight"]) if self.esra_supervision else 0.0
        self.esra_weights = {"sel": weight * float(settings["selWeight"]),
                             "tau": weight * float(settings["tauWeight"]),
                             "pos": weight * float(settings["posWeight"])}
        # All four auxiliary losses follow env.esra.supervision, so the unsupervised
        # cell of the 2x2 design is PPO; L_cons alone: supervision with auxWeight 0.
        self.esra_consistency = float(settings["consWeight"]) if self.esra_supervision else 0.0
        self.esra_aux_grad_clip = float(settings["auxGradClip"])
        self.esra_tau_clip = float(settings["tauClip"])
        self.esra_gate_mae = float(settings["gateMae"])
        self.esra_anneal = (float(margin.get("onlineFreezeFraction", 0.5)),
                            float(settings["annealEndFraction"]))
        self.esra_total = int(getattr(esra_env, "total_timesteps", 0) or 0)
        self.esra_schedule = ESRASchedule(self.device)
        self.checkpoint_modules["esra_schedule"] = self.esra_schedule
        if self.esra_supervision and policy.esra_label_channels is None:
            raise ValueError("ESRA supervision needs the privileged block (env.margin.reachModel)")

    # ----------------------------------------------------------------- schedule
    def _esra_gate(self, timestep):
        """Open the gate once (latched, checkpointed) when T is usable."""
        schedule = self.esra_schedule
        if schedule.gate_open:
            return True
        learner = getattr(self.esra_env, "margin_learner", None)
        if learner is None:
            ready = True  # a fixed T file or the analytic model
        else:
            quality = getattr(self.esra_env, "margin_validation", None) or {}
            error = quality.get("learned_mae")
            ready = error is not None and error <= self.esra_gate_mae
        if ready:
            schedule.gate_open, schedule.gate_step = True, int(timestep)
        return schedule.gate_open

    def esra_lambda(self, timestep):
        if not self.esra_supervision:
            return 0.0
        start, end = self.esra_anneal
        return esra_lambda(timestep, self.esra_total, self._esra_gate(timestep), start, end)

    def _esra_objective(self, outputs, raw_states, lam):
        """(auxiliary loss or None, metrics) of one minibatch."""
        output = outputs.get("esra")
        if output is None:
            raise ValueError("the ESRA actor did not return its attention outputs")
        policy = self.policy
        labels = None
        if policy.esra_label_channels is not None:
            labels = raw_states[:, policy.esra_label_channels]
        losses, metrics = esra_losses(output, labels, self.esra_tau_clip,
                                      output.get("previous_attention"))
        total = None
        terms = [(lam * self.esra_weights[name], losses.get(name)) for name in ("sel", "tau", "pos")]
        terms.append((self.esra_consistency, losses.get("cons")))
        for weight, loss in terms:
            if weight > 0 and loss is not None:
                total = weight * loss if total is None else total + weight * loss
        for name, loss in losses.items():
            metrics["loss " + name] = loss.detach()
        return total, metrics

    @staticmethod
    def _gradient_norm(parameters):
        norms = [p.grad.detach().norm() for p in parameters if p.grad is not None]
        return torch.stack(norms).norm() if norms else torch.zeros(())

    # ------------------------------------------------------- vendored PPO update
    def _update(self, timestep: int, timesteps: int) -> None:
        """PPO._update (vendored skrl) plus the ESRA auxiliary losses; see the module docstring."""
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

        # ESRA: this update's lambda; the previous frame's attention only for L_cons.
        lam = self.esra_lambda(timestep)
        policy_parameters = list(self.policy.parameters())
        all_parameters = (policy_parameters if self.policy is self.value
                          else list(itertools.chain(policy_parameters, self.value.parameters())))
        self.policy.esra_previous_attention = self.esra_consistency > 0
        metric_totals, metric_updates = {}, 0

        # sample mini-batches from memory
        sampled_batches = self.memory.sample_all(names=self._tensors_names, mini_batches=self._mini_batches)

        cumulative_policy_loss = 0
        cumulative_entropy_loss = 0
        cumulative_value_loss = 0

        try:
            # learning epochs
            for epoch in range(self._learning_epochs):
                kl_divergences = []

                # mini-batches loop
                for sampled_states, sampled_actions, sampled_log_prob, sampled_values, sampled_returns, sampled_advantages \
                        in sampled_batches:

                    raw_states = sampled_states
                    sampled_states = self._state_preprocessor(sampled_states, train=not epoch)

                    # The flag in the newest raw frame describes the action
                    # about to be executed, before the next camera sample.
                    actor_states = sampled_states
                    if self.missing_pose_index is not None:
                        controlled = (raw_states[:, self.missing_pose_index] == 0).nonzero().flatten()
                        actor_states = sampled_states[controlled]
                        raw_states = raw_states[controlled]
                        sampled_actions = sampled_actions[controlled]
                        sampled_advantages = sampled_advantages[controlled]
                        sampled_log_prob = sampled_log_prob[controlled]

                    if actor_states.shape[0]:
                        _, next_log_prob, outputs = self.policy.act({"states": actor_states, "taken_actions": sampled_actions}, role="policy")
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

                        # ESRA: auxiliary losses from the same forward pass.
                        aux_loss, metrics = self._esra_objective(outputs, raw_states, lam)
                    else:
                        # Still train V(s) on a minibatch of forced holds.
                        policy_loss = sampled_states.new_zeros(())
                        entropy_loss = policy_loss
                        aux_loss, metrics = None, {}

                    # compute value loss
                    predicted_values, _, _ = self.value.act({"states": sampled_states}, role="value")

                    if self._clip_predicted_values:
                        predicted_values = sampled_values + torch.clip(predicted_values - sampled_values,
                                                                       min=-self._value_clip,
                                                                       max=self._value_clip)
                    value_loss = self._value_loss_scale * F.mse_loss(sampled_returns, predicted_values)

                    # optimization step
                    self.optimizer.zero_grad()
                    if aux_loss is not None:
                        # The auxiliary gradient is clipped on its own first, so it
                        # can never shrink the PPO gradient through the shared clip.
                        aux_loss.backward(retain_graph=True)
                        metrics["aux grad norm"] = self._gradient_norm(policy_parameters)
                        if self.esra_aux_grad_clip > 0:
                            nn.utils.clip_grad_norm_(policy_parameters, self.esra_aux_grad_clip)
                    (policy_loss + entropy_loss + value_loss).backward()
                    if self._grad_norm_clip > 0:
                        metrics["total grad norm"] = nn.utils.clip_grad_norm_(all_parameters, self._grad_norm_clip).detach()
                    self.optimizer.step()

                    for name, value in metrics.items():
                        metric_totals[name] = metric_totals.get(name, 0.) + value.detach().float()
                    metric_updates += 1

                    # update cumulative losses
                    cumulative_policy_loss += policy_loss.item()
                    cumulative_value_loss += value_loss.item()
                    if self._entropy_loss_scale:
                        cumulative_entropy_loss += entropy_loss.item()

                # update learning rate
                if self._learning_rate_scheduler:
                    if isinstance(self.scheduler, KLAdaptiveLR):
                        if kl_divergences:
                            self.scheduler.step(torch.tensor(kl_divergences).mean())
                    else:
                        self.scheduler.step()
        finally:
            self.policy.esra_previous_attention = False

        # record data
        self.track_data("Loss / Policy loss", cumulative_policy_loss / (self._learning_epochs * self._mini_batches))
        self.track_data("Loss / Value loss", cumulative_value_loss / (self._learning_epochs * self._mini_batches))
        if self._entropy_loss_scale:
            self.track_data("Loss / Entropy loss", cumulative_entropy_loss / (self._learning_epochs * self._mini_batches))

        if self._learning_rate_scheduler:
            self.track_data("Learning / Learning rate", self.scheduler.get_last_lr()[0])

        self.track_data("ESRA / lambda", lam)
        self.track_data("ESRA / gate open", float(self.esra_schedule.gate_open))
        self.track_data("ESRA / temperature", self.policy.esra_selector.temperature().item())
        if metric_updates:
            for name, total in metric_totals.items():
                self.track_data("ESRA / " + name, (total / metric_updates).item())
