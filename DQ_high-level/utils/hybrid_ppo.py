"""PPO storage adapter for the conditional D1 grasp policy."""
import torch

from modules.hybrid_grasp import FREE, PACKED_WIDTH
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


class HybridPPO(ESRAPPO):
    """Use one joint likelihood ratio in the existing ESRAPPO update."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.esra_supervision or self._entropy_loss_scale or self._random_timesteps
                or self.action_space != PACKED_WIDTH or not isinstance(self._state_preprocessor, RolloutScaler)):
            raise ValueError("Hybrid PPO requires packed memory, RolloutScaler, no ESRA auxiliary "
                             "supervision, no entropy bonus and no random warmup")
        self._pending = None

    def act(self, states, timestep, timesteps):
        actions, log_prob, outputs = super().act(states, timestep, timesteps)
        self._pending = outputs["packed"].detach()
        return actions, log_prob, outputs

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
        rows = self.memory.get_tensor_by_name("actions").reshape(-1, PACKED_WIDTH)
        mode, choice, sample = rows[:, 0].long(), rows[:, 1].long(), rows[:, 2:]
        policy = self.policy
        settings = policy.hybrid_settings
        pre = mode != policy.post_mode
        count = pre.sum().clamp_min(1)

        def pre_mean(x):
            return (x * pre).sum() / count

        metrics = {
            "locked fraction": ((mode != FREE) & pre).float().mean(),
            "post close fraction": (~pre).float().mean(),
            "chosen horizon s": pre_mean(policy.esra_selector.horizons[choice // policy.grasp_count]),
            "translation mm": pre_mean(sample[:, :3].norm(dim=1).tanh()) * settings["positionLimit"] * 1000,
            "rotation deg": pre_mean(sample[:, 3:6].norm(dim=1).tanh()) * settings["rotationLimitDeg"],
            "standoff mm": pre_mean(sample[:, 6].sigmoid()) * settings["approachLimit"] * 1000,
            "pre close std": policy.pre_log_std.clamp(-20., 0.).exp().mean(),
            "correction std": policy.pre_log_std[:6].clamp(-20., 0.).exp().mean(),
        }
        for name, value in zip(metrics, torch.stack(tuple(metrics.values())).cpu().tolist()):
            self.track_data("Hybrid grasp / " + name, value)

    def _update(self, timestep, timesteps):
        self._track_grasps()
        super()._update(timestep, timesteps)
        self._state_preprocessor.observe_rollout(self.memory.get_tensor_by_name("states"))
