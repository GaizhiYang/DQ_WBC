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

Without env.esra.supervision or the separate Step V2 pose guidance, every
auxiliary weight is zero and the optimization equals PPO bit for bit; the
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
        prior = getattr(esra_env, "pose_prior", None)
        self.guidance = getattr(prior, "guidance", None)
        if self.guidance is not None and self._random_timesteps:
            raise ValueError("Pose guidance needs the actor mean on every rollout step")
        if prior is not None and prior.discriminator is not None:
            prior.attach(self._rollouts)
            self.checkpoint_modules["pose_prior"] = prior
        if self.esra_supervision and policy.esra_label_channels is None:
            raise ValueError("ESRA supervision needs the privileged block (env.margin.reachModel)")

    def init(self, trainer_cfg=None):
        super().init(trainer_cfg=trainer_cfg)
        if self.guidance is not None:
            self.memory.create_tensor(name="guidance", size=self.guidance.label_width, dtype=torch.float32)
            self._tensors_names.append("guidance")

    def act(self, states, timestep, timesteps):
        actions, log_prob, outputs = super().act(states, timestep, timesteps)
        if self.guidance is not None and self.training:
            # The simulator may reset inside step(). Write pre-action labels
            # into exactly the row record_transition will fill and advance.
            labels = self.guidance.collect(self.esra_env, self.esra_env.pose_prior, outputs["mean_actions"])
            self.memory.get_tensor_by_name("guidance")[self.memory.memory_index].copy_(labels)
        return actions, log_prob, outputs

    def write_tracking_data(self, timestep, timesteps):
        # Each snapshot covers the latest completed episodes, not an average of
        # per-step averages. This also runs on a partial final logging interval.
        tracker = getattr(self.esra_env, "pose_metrics", None)
        if tracker is not None:
            for tag, value in tracker.metrics().items():
                self.track_data_latest(tag, value)
        for name in ("yaw_metrics", "yaw_curriculum"):
            tracker = getattr(self.esra_env, name, None)
            if tracker is not None:
                for tag, value in tracker.metrics().items():
                    self.track_data_latest(tag, value)
        if self.guidance is not None:
            for tag, value in self.guidance.metrics().items():
                self.track_data_latest(tag, value)
        approach = getattr(self.esra_env, "joint_approach", None)
        if hasattr(approach, "metrics"):
            for tag, value in approach.metrics().items():
                self.track_data_latest(tag, value)
        super().write_tracking_data(timestep, timesteps)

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
    def _check_rollout(timestep, **tensors):
        """Validate [time, env, channel] tensors before they affect running statistics."""
        # A state rollout can be > 1 GiB. Reduce on device and transfer only the
        # flags together. Locate individual entries only on the failure path.
        bounds = torch.stack([v for x in tensors.values() for v in torch.aminmax(x)])
        finite = torch.isfinite(bounds.view(-1, 2)).all(dim=1).tolist()
        for (name, tensor), ok in zip(tensors.items(), finite):
            if ok:
                continue
            for step, frame in enumerate(tensor, start=timestep + 2 - len(tensor)):
                bad = ~torch.isfinite(frame)
                if bad.any():
                    env, channel = divmod(bad.byte().argmax().item(), frame.shape[-1])
                    raise FloatingPointError(
                        f"ESRA PPO non-finite {name} at step={step} env={env} channel={channel} "
                        f"value={frame[env, channel].item()} (update step={timestep + 1})")

    @staticmethod
    def _clip_gradients(parameters, limit, kind, timestep, epoch, batch):
        # Check before rescaling. One bad critic gradient would otherwise turn
        # every actor gradient into NaN through the shared clipping coefficient.
        try:
            return nn.utils.clip_grad_norm_(parameters, limit if limit > 0 else float("inf"),
                                            error_if_nonfinite=True).detach()
        except RuntimeError as error:
            raise RuntimeError(f"ESRA PPO {kind} gradients at step={timestep + 1} "
                               f"epoch={epoch + 1} minibatch={batch + 1}: {error}") from error

    # ------------------------------------------------------- vendored PPO update
    def _update(self, timestep: int, timesteps: int) -> None:
        """PPO._update (vendored skrl) plus the ESRA auxiliary losses; see the module docstring."""
        def compute_gae(rewards: torch.Tensor,
                        dones: torch.Tensor,
                        values: torch.Tensor,
                        last_values: torch.Tensor,
                        discount_factor: float = 0.99,
                        lambda_coefficient: float = 0.95) -> torch.Tensor:
            advantage = 0
            advantages = torch.zeros_like(rewards)
            memory_size = rewards.shape[0]

            # advantages computation
            for i in reversed(range(memory_size)):
                next_values = values[i + 1] if i < memory_size - 1 else last_values
                bootstrap = torch.where(dones[i], 0., next_values + lambda_coefficient * advantage)
                advantage = rewards[i] - values[i] + discount_factor * bootstrap
                advantages[i] = advantage
            # returns computation
            returns = advantages + values
            # normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            self._check_rollout(timestep, returns=returns, advantages=advantages)

            return returns, advantages

        # compute returns and advantages
        with torch.no_grad():
            self.value.train(False)
            last_values, _, _ = self.value.act({"states": self._state_preprocessor(self._current_next_states.float())}, role="value")
            self.value.train(True)
        rewards = self.memory.get_tensor_by_name("rewards")
        dones = self.memory.get_tensor_by_name("terminated")
        values = self.memory.get_tensor_by_name("values")
        # Terminal next observations can be invalid. They never contribute to
        # GAE, even if the critic returns NaN (multiplication by zero keeps NaN).
        last_values = last_values.masked_fill(dones[-1], 0.)
        self._check_rollout(timestep, rewards=rewards, values=values, last_values=last_values.unsqueeze(0),
                            states=self.memory.get_tensor_by_name("states"),
                            actions=self.memory.get_tensor_by_name("actions"),
                            log_prob=self.memory.get_tensor_by_name("log_prob"))
        last_values = self._value_preprocessor(last_values, inverse=True)
        returns, advantages = compute_gae(rewards=rewards,
                                          dones=dones,
                                          values=values,
                                          last_values=last_values,
                                          discount_factor=self._discount_factor,
                                          lambda_coefficient=self._lambda)
        explained_variance = 1 - (returns - values).var() / returns.var().clamp_min(1e-8)

        self.memory.set_tensor_by_name("values", self._value_preprocessor(values, train=True))
        self.memory.set_tensor_by_name("returns", self._value_preprocessor(returns, train=True))
        self.memory.set_tensor_by_name("advantages", advantages)
        self.track_data("Value / Explained variance", explained_variance.item())

        # ESRA: this update's lambda; the previous frame's attention only for L_cons.
        lam = self.esra_lambda(timestep)
        if self.guidance is not None:
            from utils.pose_guidance import direction_loss
            self._check_rollout(timestep, guidance=self.memory.get_tensor_by_name("guidance"))
            self.guidance.finish_rollout()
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
                for batch, (sampled_states, sampled_actions, sampled_log_prob, sampled_values, sampled_returns,
                            sampled_advantages, *extra) in enumerate(sampled_batches):

                    raw_states = sampled_states
                    sampled_states = self._state_preprocessor(sampled_states, train=not epoch)

                    _, next_log_prob, outputs = self.policy.act({"states": sampled_states, "taken_actions": sampled_actions}, role="policy")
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

                    # ESRA: auxiliary losses from the same forward pass.
                    aux_loss, metrics = self._esra_objective(outputs, raw_states, lam)
                    if self.guidance is not None:
                        cfg = self.guidance.cfg
                        loss, info = direction_loss(outputs["mean_actions"], extra[0], cfg["guidanceMargin"])
                        weighted = cfg["guidanceWeight"] * loss
                        if cfg["guidanceWeight"] > 0:
                            aux_loss = weighted if aux_loss is None else aux_loss + weighted
                        metrics["guidance weighted loss"] = weighted.detach()
                        metrics.update({"guidance " + k: v.detach() for k, v in info.items()})

                    # optimization step
                    self.optimizer.zero_grad()
                    if aux_loss is not None:
                        # Limit the auxiliary contribution before the shared gradient clip.
                        aux_loss.backward(retain_graph=True)
                        metrics["aux grad norm"] = self._clip_gradients(
                            policy_parameters, self.esra_aux_grad_clip, "auxiliary", timestep, epoch, batch)
                        if self.guidance is not None and self.esra_aux_grad_clip > 0:
                            metrics["aux grad clip fraction"] = (
                                metrics["aux grad norm"] > self.esra_aux_grad_clip).float()
                    (policy_loss + entropy_loss + value_loss).backward()
                    metrics["total grad norm"] = self._clip_gradients(
                        all_parameters, self._grad_norm_clip, "total", timestep, epoch, batch)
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

        # Rewards in memory were computed with fixed discriminator parameters.
        # Train once per rollout, independently of the number of PPO epochs.
        prior = self.checkpoint_modules.get("pose_prior")
        if prior is not None:
            for name, value in prior.update().items():
                self.track_data("Pose prior / " + name, value)
            if prior.guarded:
                self.track_data_latest("Pose prior / cumulative updates", prior.updates)
