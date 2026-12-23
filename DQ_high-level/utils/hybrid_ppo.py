"""PPO storage adapter for the conditional D1 grasp policy."""
import math

import torch

from modules.hybrid_grasp import (FREE, SAMPLE_WIDTH, after_close, bounded_vector,
                                  limit_local_swing, speed_scales)
from utils.d1_piper_ik import quat_to_matrix
from utils.d1_piper_orientation import integrate_rotation_vector
from utils.esra_ppo import ESRAPPO, ESRAStateScaler


class RolloutScaler(ESRAStateScaler):
    """Keep the exact same observation transform during collection and all PPO epochs."""

    def _compute(self, x, train=False, inverse=False):
        return super()._compute(x, train=False, inverse=inverse)

    @torch.no_grad()
    def observe_rollout(self, raw):
        # Reduce the entire [time, environments, features] buffer without
        # allocating a second normalized copy. This also works with one env.
        variance, mean = torch.var_mean(raw, dim=(0, 1), unbiased=False)
        self._parallel_variance(mean, variance, raw.size(0) * raw.size(1))


class AlignedESRAPPO(ESRAPPO):
    """Direct-action ESRA with the same observation update timing as Wide."""

    def _update(self, timestep, timesteps):
        super()._update(timestep, timesteps)
        self._state_preprocessor.observe_rollout(self.memory.get_tensor_by_name("states"))


class HybridPPO(AlignedESRAPPO):
    """Use one joint likelihood ratio in the existing ESRAPPO update."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.esra_supervision or self._entropy_loss_scale or self._random_timesteps
                or self.action_space != self.policy.packed_width or not isinstance(self._state_preprocessor, RolloutScaler)):
            raise ValueError("Hybrid PPO requires packed memory, RolloutScaler, no ESRA auxiliary "
                             "supervision, no entropy bonus and no random warmup")
        self._pending = None
        self._geometry_stats = None
        self._scale_gap_sum = None

    def act(self, states, timestep, timesteps):
        actions, log_prob, outputs = super().act(states, timestep, timesteps)
        self._pending = outputs["packed"].detach()
        # Keep the same diagnostics for the unpenalized Wide baseline.
        if self.training and not self.policy.deterministic:
            if hasattr(self.esra_env, "arm_ids"):
                self._observe_geometry(outputs)
            if self.policy.speed_mode != "off":
                # Independent sampling produces a gap even if the policy intends
                # identical speeds. Measure deterministic commands before noise.
                sp, sr = speed_scales(outputs["mean"].detach(), self.policy.speed_mode).unbind(1)
                gap = (sp - sr).abs().sum()
                self._scale_gap_sum = gap if self._scale_gap_sum is None else self._scale_gap_sum + gap
        return actions, log_prob, outputs

    @torch.no_grad()
    def _observe_geometry(self, info):
        """Sample before the action. POST has no chosen grasp, so exclude its placeholder."""
        raw = self.esra_env
        up = quat_to_matrix(raw._robot_root_states[:, 3:7])[:, 2, :]
        cutoff = -math.cos(math.radians(30.))
        candidate = (up * info["candidate_rotation"][:, :, 2]).sum(1) <= cutoff
        target = (up * info["target_rotation"][:, :, 2]).sum(1) <= cutoff
        actual = quat_to_matrix(raw.ee_orn)[:, 2, 2] <= cutoff
        pre = ~after_close(info["mode"], self.policy.post_mode)
        close = pre & after_close(self.policy.mode, self.policy.post_mode)
        lock = (info["mode"] == FREE) & (self.policy.mode != FREE) & ~close
        q = raw._dof_pos[:, raw.arm_ids]
        gap = torch.minimum(q - raw.dof_limits_lower[raw.arm_ids],
                            raw.dof_limits_upper[raw.arm_ids] - q)
        near = gap < math.radians(5.)
        any_near = near.any(1)
        counts = torch.stack((pre, pre & ~candidate, pre & ~candidate & target,
                              pre & candidate & ~target, close, close & actual,
                              lock, lock & candidate, lock & target,
                              pre & any_near, ~pre & any_near, torch.ones_like(pre),
                              *near.unbind(1)), dim=1).float()
        if self._geometry_stats is None:
            self._geometry_stats = torch.zeros_like(counts)
        self._geometry_stats.add_(counts)

    def _track_geometry(self):
        if self._geometry_stats is None:
            return
        # The shape loader cycles object IDs across environments, including a partial last row.
        names = self.esra_env.obj_list
        data = self._geometry_stats
        padded = torch.nn.functional.pad(data, (0, 0, 0, -len(data) % len(names)))
        per_object = padded.reshape(-1, len(names), data.size(1)).sum(0)
        rows = torch.cat((per_object.sum(0, keepdim=True), per_object)).cpu().tolist()
        data.zero_()
        for obj, values in zip(["all", *names], rows):
            (pre, side, to_top, to_side, close, top, lock, candidate_top, target_top,
             near_pre, near_post, total, *joints) = values
            for label, n, d in (("oblique to top", to_top, side), ("top to oblique", to_side, pre - side),
                                ("candidate top at lock", candidate_top, lock),
                                ("target top at lock", target_top, lock), ("top at close", top, close),
                                ("arm near", near_pre + near_post, total),
                                ("arm near pre", near_pre, pre), ("arm near post", near_post, total - pre)):
                if d:
                    self.track_data(f"Grasp geometry/{label}/{obj}", n / d)
            if total:
                for j, n in enumerate(joints, 1):
                    self.track_data(f"Grasp geometry/J{j} near/{obj}", n / total)

    def record_transition(self, states, actions, rewards, next_states, terminated, truncated, infos,
                          timestep, timesteps):
        if self._pending is None or actions.shape[-1] != 9:
            raise RuntimeError("Expected a fresh hybrid sample and its 9 executed controls")
        super().record_transition(states, self._pending, rewards, next_states, terminated, truncated,
                                  infos, timestep, timesteps)
        self._pending = None
        self.policy.clear(terminated | truncated)

    def _esra_objective(self, outputs, raw_states, lam):
        # No privileged target or consistency loss. The joint logp already
        # trains both heads through the ordinary clipped PPO objective.
        return None, {"discrete logp": outputs["log_d"].detach().mean(),
                      "continuous logp": outputs["log_c"].detach().mean()}

    @torch.no_grad()
    def _track_grasps(self):
        policy = self.policy
        rows = self.memory.get_tensor_by_name("actions").reshape(-1, policy.packed_width)
        mode, choice, sample = rows[:, 0].long(), rows[:, 1].long(), rows[:, 2:policy.sample_end]
        settings = policy.hybrid_settings
        closed = after_close(mode, policy.post_mode)
        pre = ~closed
        count = pre.sum().clamp_min(1)
        closed_count = closed.sum().clamp_min(1)

        def pre_mean(x):
            return (x * pre).sum() / count

        def closed_mean(x):
            return (x * closed).sum() / closed_count

        horizon = policy.esra_selector.horizons[choice // policy.grasp_count]
        translation = sample[:, :3].norm(dim=1).tanh()
        rotation = sample[:, 3:6].norm(dim=1).tanh()
        retreat = sample[:, 6].sigmoid()
        metrics = {
            "locked fraction": ((mode != FREE) & pre).float().mean(),
            "post close fraction": closed.float().mean(),
            "chosen horizon s": pre_mean(horizon),
            "translation mm": pre_mean(translation) * settings["positionLimit"] * 1000,
            "rotation deg": pre_mean(rotation) * settings["rotationLimitDeg"],
            "standoff mm": pre_mean(retreat) * settings["approachLimit"] * 1000,
            "pre close std": policy.pre_log_std[:SAMPLE_WIDTH].clamp(-20., 0.).exp().mean(),
            "correction std": policy.pre_log_std[:6].clamp(-20., 0.).exp().mean(),
        }
        if policy.single_head:
            metrics.update({
                "post close translation mm": closed_mean(translation) * settings["positionLimit"] * 1000,
                "post close rotation deg": closed_mean(rotation) * settings["rotationLimitDeg"],
                "post close standoff mm": closed_mean(retreat) * settings["approachLimit"] * 1000,
                "post close horizon s": closed_mean(horizon),
            })
        if policy.speed_mode != "off":
            # Log actual scale samples. A fixed channel in an ablation is 1.
            sp, sr = speed_scales(sample, policy.speed_mode).unbind(1)
            metrics.update({
                "pre close position scale": pre_mean(sp),
                "pre close rotation scale": pre_mean(sr),
                "post close position scale": closed_mean(sp),
                "post close rotation scale": closed_mean(sr),
                "speed logit std": policy.pre_log_std[SAMPLE_WIDTH:].clamp(-20., 0.).exp().mean(),
            })
            if self._scale_gap_sum is not None:
                metrics["policy scale gap"] = self._scale_gap_sum / len(rows)
                self._scale_gap_sum = None
        if policy.execution_feedback != "off":
            feedback = rows[:, policy.sample_end:]
            # The last columns are observations, never additional Gaussian actions.
            effect = torch.nn.functional.linear(feedback, policy.correction.weight[:6, -feedback.size(1):])
            metrics.update({
                "feedback rotation error deg": pre_mean(feedback[:, :3].norm(dim=1).rad2deg()),
                "feedback J5 lower": pre_mean(feedback[:, 3]),
                "feedback J5 upper": pre_mean(feedback[:, 4]),
                "feedback pose mean shift": pre_mean(effect.norm(dim=1)),
            })
        if settings.get("swingLimitDeg"):
            # Report the rotation actually decoded, not the wider pre-projection sample.
            delta = bounded_vector(sample[:, 3:6], math.radians(settings["rotationLimitDeg"]))
            identity = delta.new_tensor([0., 0., 0., 1.]).expand(len(delta), 4)
            raw = integrate_rotation_vector(identity, delta)
            clipped = limit_local_swing(raw, settings["swingLimitDeg"])
            metrics["rotation deg"] = pre_mean(2 * clipped[:, 3].clamp(-1, 1).acos().rad2deg())
            if policy.single_head:
                metrics["post close rotation deg"] = closed_mean(2 * clipped[:, 3].clamp(-1, 1).acos().rad2deg())
            metrics["approach deviation deg"] = pre_mean(2 * clipped[:, :2].norm(dim=1).clamp_max(1).asin().rad2deg())
            metrics["swing limited fraction"] = pre_mean(
                (raw[:, :2].norm(dim=1) > math.sin(math.radians(settings["swingLimitDeg"]) / 2)).float())
        values = dict(zip(metrics, torch.stack(tuple(metrics.values())).cpu().tolist()))
        post_fraction = values["post close fraction"]
        for name, value in values.items():
            # Empty phases have no speed observation, not a zero speed.
            if name.endswith(" scale"):
                if name.startswith("pre ") and post_fraction == 1.:
                    continue
                if name.startswith("post ") and post_fraction == 0.:
                    continue
            self.track_data("Hybrid grasp / " + name, value)

    def _update(self, timestep, timesteps):
        self._track_grasps()
        self._track_geometry()
        super()._update(timestep, timesteps)
