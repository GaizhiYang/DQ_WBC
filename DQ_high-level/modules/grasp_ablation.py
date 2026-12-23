"""Wide policy ablations shared by the Level01 teacher and Level02 launcher."""
import torch

from modules import hybrid_grasp as h


# Keep the approach distance, gripper and chassis controls. In dual-head
# runs the direct post-close head is independent of these corrections.
KEEP = {"no_pose": [6, 7, 8, 9], "no_pos": list(range(3, 10)),
        "no_rot": [0, 1, 2, 6, 7, 8, 9]}


def ablated_grasp(base, variant):
    """Return a policy subclass, leaving other policies in this process intact."""
    if variant not in (*KEEP, "nearest", "current", "no_lock"):
        raise ValueError(f"Unknown Wide ablation: {variant}")

    class AblatedGrasp(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # A mismatched evaluator must fail strict checkpoint loading.
            self.register_buffer("ablation_" + variant, torch.tensor(1))
            if variant in ("no_pos", "no_pose"):
                self.hybrid_settings["positionLimit"] = 0.
            if variant in ("no_rot", "no_pose"):
                self.hybrid_settings["rotationLimitDeg"] = 0.
            if variant == "no_lock":
                self.hybrid_settings["lockDistance"] = 0.

        def _select(self, tokens, query, valid, mode, saved_choice):
            if variant == "no_lock" and self.single_head:
                # Keep the negative mode for close/reopen diagnostics, but never
                # restrict the candidate ID, even after a near close or in PPO replay.
                mode = torch.zeros_like(mode)
            if variant == "current":
                valid = valid & (mode == self.post_mode)
            if variant == "nearest":
                # token_features: p(3), R(6), horizon(1), TCP-relative p(3).
                # During replay the original index is already in the action.
                near = (tokens[:, 0, :, 10:13].norm(dim=-1).argmin(1)
                        if saved_choice is None else saved_choice % self.grasp_count)
                mode = torch.where(mode == h.FREE, near + 1, mode)
            return super()._select(tokens, query, valid, mode, saved_choice)

        def act(self, inputs, role="policy"):
            controls, logp, info = super().act(inputs, role)
            if variant in KEEP:
                # Zero limits remove the physical effect. Marginalize the same
                # slots in both rollout and replay so they cannot change PPO ratios.
                keep = KEEP[variant] + list(range(h.SAMPLE_WIDTH, self.sample_width))
                mu = info["mean"][:, keep]
                std = self.pre_log_std[keep].clamp(-20., 0.).exp()
                raw = info["packed"][:, 2:][:, keep].detach()
                lp = torch.distributions.Normal(mu, std, validate_args=False).log_prob(raw)
                info["log_c"] = torch.where(info["mode"] == self.post_mode,
                                            info["log_c"], lp.sum(1))
                logp = (info["log_d"] + info["log_c"])[:, None]
            return controls, logp, info

    return AblatedGrasp
