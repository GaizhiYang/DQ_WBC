"""D1/Piper: choose one ESRA grasp and time, then adjust that pose locally.

The action optimized by PPO is (choice, raw Gaussian sample). The 9 controls
are a deterministic transform of it and are never used to infer the sample.
"""
import math

import torch
from torch import nn
from torch.distributions import Categorical, Normal
from torch.utils.checkpoint import checkpoint

from modules import esra
from modules.reachability import matrix_to_6d, quat_to_matrix
from utils.config import HYBRID_SPEED_WIDTHS
from utils.d1_piper_ik import rotation_vector
from utils.d1_piper_orientation import integrate_rotation_vector


# 0 = free, 1..C = locked object-frame grasp. After a near close, the dual
# head uses sentinel C+1. The single head keeps the ID, negated until reopen.
FREE = 0
# Legacy prefix. New speed logits follow these ten samples, before any feedback.
SAMPLE_WIDTH = 10
PACKED_WIDTH = 2 + SAMPLE_WIDTH  # mode before sampling, choice, original raw sample
FEEDBACK_WIDTH = 5  # previous target error (xyz, radians), J5 lower/upper proximity


def after_close(mode, post_mode):
    """Command phase for diagnostics/reopening, not evidence of a stable grasp."""
    return (mode < FREE) | (mode == post_mode)


def bounded_vector(x, limit):
    """Radial squash, so the bound applies to the norm, even on a diagonal."""
    norm = x.norm(dim=-1, keepdim=True)
    return x * (limit * norm.tanh() / norm.clamp_min(1e-8))


def align_jaws(rotation, command):
    """Choose between R and R diag(-1,-1,1), breaking exact ties consistently."""
    dot = (rotation[..., :2] * command[..., :2]).sum((-2, -1))
    jaw = rotation[..., 1]
    tie = jaw.gather(-1, jaw.abs().argmax(-1, keepdim=True)).squeeze(-1)
    flip = torch.where(dot.abs() < 1e-6, tie, dot) < 0
    return torch.where(flip[..., None, None], rotation * rotation.new_tensor([-1., -1., 1.]), rotation)


def _toward(error, limit):
    # Normalized action. The environment multiplies it by the per-axis limit.
    return error / error.abs().amax(dim=-1, keepdim=True).clamp_min(limit)


def speed_scales(sample, mode):
    """Return [translation, rotation] multipliers from the raw Gaussian action."""
    scales = sample[:, SAMPLE_WIDTH:].sigmoid()
    if mode == "independent":
        return scales
    if mode == "shared":
        return scales.expand(-1, 2)
    if mode == "position":
        return torch.cat((scales, torch.ones_like(scales)), dim=1)
    if mode == "rotation":
        return torch.cat((torch.ones_like(scales), scales), dim=1)
    if mode == "off":
        return sample.new_ones((len(sample), 2))
    raise ValueError(f"Unknown hybrid speed mode: {mode}")


def limit_local_swing(q, degrees):
    """Limit the change in the candidate's +Z, preserving twist around that axis.

    For a unit local xyzw quaternion, ||xy|| = sin(swing / 2) and normalized
    zw encodes the twist. No preferred world direction or object label is used.
    """
    half = math.radians(degrees) * .5
    xy, zw = q[:, :2], q[:, 2:]
    sin_half = xy.norm(dim=1, keepdim=True)
    cos_half = zw.norm(dim=1, keepdim=True)
    twist = torch.where(cos_half > 1.e-7, zw / cos_half.clamp_min(1.e-7),
                        q.new_tensor([0., 1.]))
    bounded = torch.cat((xy * (math.sin(half) / sin_half.clamp_min(1.e-7)),
                         twist * math.cos(half)), dim=1)
    return torch.where(sin_half > math.sin(half), bounded, q)


def decode_grasp(sample, position, rotation, command_p, command_r, post, settings, ee_limits):
    """Both the candidate and previous TCP command are in the arm base frame."""
    delta_p = bounded_vector(sample[:, :3], settings["positionLimit"])
    delta_r = bounded_vector(sample[:, 3:6], math.radians(settings["rotationLimitDeg"]))
    identity = sample.new_tensor([0., 0., 0., 1.]).expand(len(sample), 4)
    residual = integrate_rotation_vector(identity, delta_r)
    if settings.get("swingLimitDeg", 0.) > 0.:
        residual = limit_local_swing(residual, settings["swingLimitDeg"])
    target_r = rotation @ quat_to_matrix(residual)
    center = position + (rotation @ delta_p.unsqueeze(-1)).squeeze(-1)
    retreat = settings["approachLimit"] * sample[:, 6:7].sigmoid()
    waypoint = center - retreat * target_r[:, :, 2]
    translation = _toward(waypoint - command_p, ee_limits["eeDeltaPositionLimit"])
    turn = _toward(rotation_vector(target_r @ command_r.transpose(-1, -2)),
                   ee_limits["eeDeltaRotationLimit"])
    arm = torch.where(post[:, None], sample[:, :6].tanh(), torch.cat((translation, turn), dim=1))
    speed_mode = settings.get("speedMode", "off")
    if speed_mode != "off":
        # Scaling the error before _toward would cancel out on saturated moves.
        # Keep the full target for feedback and scale only this step's motion.
        scales = speed_scales(sample, speed_mode)
        arm = torch.cat((arm[:, :3] * scales[:, :1], arm[:, 3:] * scales[:, 1:]), dim=1)
    controls = torch.cat((arm, sample[:, 7:SAMPLE_WIDTH].tanh()), dim=1)
    return controls, center, target_r, waypoint


def _post_slots(x, correction):
    # Dual POST replaces the first ten slots (including a masked retreat).
    # Optional speed outputs remain active, including their own exploration std.
    return torch.cat((x[..., :6], torch.zeros_like(x[..., 6:7]), x[..., 6:],
                      correction[..., SAMPLE_WIDTH:]), dim=-1)


class HybridGraspMixin:
    """Conditional grasp policy with a shared correction head or the original dual heads."""

    def __init__(self, *args, hybrid_settings, ee_limits, tcp_x_down=False,
                 feedback_source=None, **kwargs):
        super().__init__(*args, **kwargs)
        if (not self.esra_enabled or not self.static_feature_size or self.num_actions != 9
                or self.action_scaling != "normalized" or self.transform_func is not None):
            raise ValueError("Hybrid grasp requires compact D1 ESRA and 9 normalized controls without use_tanh")
        self.hybrid_settings = dict(hybrid_settings)
        self.tcp_x_down = tcp_x_down
        self.ee_limits = dict(ee_limits)
        self.grasp_count = self.esra_layout["num_candidates"]
        self.post_mode = self.grasp_count + 1
        # The TCP command follows the velocity commands in D1PiperPickMulti.
        self.command_start = sum(self.esra_layout["commands"])
        self.esra_geometry_channels = sorted(set(self.esra_geometry_channels).union(
            range(self.command_start, self.command_start + 9)))
        self.correction = nn.Linear(self.net[-1].in_features, SAMPLE_WIDTH)
        self.single_head = hybrid_settings.get("actionHead", "dual") == "single"
        if self.single_head:
            # Discard the inherited 9-D output and noise after initialization so
            # the shared layers and critic have the same initial RNG stream.
            del self.net[-1]
            del self.log_std_parameter
        self.execution_feedback = hybrid_settings.get("executionFeedback", "off")
        self.feedback_source = feedback_source
        self.speed_mode = hybrid_settings.get("speedMode", "off")
        speed_width = HYBRID_SPEED_WIDTHS[self.speed_mode]
        self.sample_width = SAMPLE_WIDTH + speed_width
        self.sample_end = PACKED_WIDTH + speed_width
        self.packed_width = self.sample_end
        with torch.no_grad():
            self.correction.weight.mul_(0.01)
            self.correction.bias.zero_()
            if speed_width:
                # Pad after initialization so all modes start with identical
                # grasp, gripper, chassis and critic parameters for a given seed.
                self.correction.weight = nn.Parameter(nn.functional.pad(
                    self.correction.weight, (0, 0, 0, speed_width)))
                self.correction.bias = nn.Parameter(nn.functional.pad(
                    self.correction.bias, (0, speed_width), value=math.log(9.)))  # sigmoid -> 0.90
                self.correction.out_features = self.sample_width
                # Several modes use one slot but give it different meanings.
                self.register_buffer("speed_mode_" + self.speed_mode, torch.tensor(1))
            if self.execution_feedback != "off":
                # Keep the exact Wide initialization and RNG stream, including the critic.
                self.correction.weight = nn.Parameter(nn.functional.pad(
                    self.correction.weight, (0, FEEDBACK_WIDTH)))
                self.correction.in_features += FEEDBACK_WIDTH
                self.packed_width += FEEDBACK_WIDTH
        initial_log_std = torch.full((self.sample_width,), math.log(0.5))
        initial_log_std[:6] = math.log(hybrid_settings["correctionStd"])
        self.pre_log_std = nn.Parameter(initial_log_std)
        self.mode = None  # live environment state only, never restored from weights
        self._target_world = None
        self._target_valid = None

    def clear(self, reset_mask=None):
        if reset_mask is None:
            self.mode = None
            self._target_world = self._target_valid = None
        elif self.mode is not None:
            reset = reset_mask.flatten().bool()
            self.mode.masked_fill_(reset, FREE)
            if self._target_valid is not None:
                self._target_valid.masked_fill_(reset, False)

    @torch.no_grad()
    def _read_feedback(self, post):
        """Live rollout only. Use the last full target, before per-step rate limiting."""
        if self.feedback_source is None:
            raise RuntimeError("Execution feedback needs the current base, TCP and J5 measurements")
        base_q, tcp_q, proximity = self.feedback_source()
        feedback = proximity.new_zeros((len(post), FEEDBACK_WIDTH), device=post.device)
        base_r = None
        if self.execution_feedback in ("rotation", "both"):
            base_r = quat_to_matrix(base_q.to(post.device))
            if self._target_world is not None:
                # Compute the world-frame error, then express it in the current arm frame.
                tcp_r = quat_to_matrix(tcp_q.to(post.device))
                error_world = rotation_vector(self._target_world @ tcp_r.transpose(1, 2))
                error = (base_r.transpose(1, 2) @ error_world.unsqueeze(-1)).squeeze(-1)
                feedback[:, :3] = error.masked_fill(~self._target_valid[:, None], 0.)
        if self.execution_feedback in ("j5", "both"):
            feedback[:, 3:] = proximity.to(post.device)
        return feedback.masked_fill_(post[:, None], 0.), base_r

    def _encode_hybrid(self, states):
        width = self.frame_observations
        actor = states[:, -self.actor_history_frames * width:].reshape(-1, width)
        body = actor[:, :-self.notrain_obs_num - self.num_actions]
        for start, size in self.critic_only_blocks:
            body = torch.cat((body[:, :start], body[:, start + size:]), dim=1)
        history = torch.cat((body, actor[:, -self.num_actions:]), dim=1).reshape(len(states), -1)
        feature = self.feature_encoder(states[:, :self.static_feature_size])
        current = states[:, -width:]
        raw = self._esra_scaler.unnormalize(current, states.size(-1) - width)
        layout = self.esra_layout

        def block(key, size):
            return raw[:, layout[key]:layout[key] + size]

        obj = block("object_pose", 6)
        obj_r = esra.rpy_to_matrix(obj[:, 3:])
        selector = self.esra_selector
        horizons = selector.num_horizons - 1
        future = block("future_poses", 6 * horizons).reshape(-1, horizons, 6)
        valid = raw[:, layout["future_valid"]] > 0.5
        future = torch.where(valid[:, None, None], future, obj[:, None])
        tcp = block("ee_position", 3)
        tcp_r = esra.rotation6d_to_matrix(block("ee_rotation", 6))
        start = self.command_start
        cmd = raw[:, start:start + 3]
        cmd_r = esra.rotation6d_to_matrix(raw[:, start + 3:start + 9])
        count = self.grasp_count
        p, r = esra.spatiotemporal_candidates(
            obj[:, :3], obj_r, future[:, :, :3], esra.rpy_to_matrix(future[:, :, 3:]),
            block("grasp_positions", 3 * count).reshape(-1, count, 3),
            esra.rpy_to_matrix(block("grasp_rotations", 3 * count).reshape(-1, count, 3)))
        # A half-turn about TCP Z would reverse the bank's prescribed X direction.
        if not self.tcp_x_down:
            r = align_jaws(r, cmd_r[:, None, None])
        tokens = esra.token_features(p, r, selector.horizons, tcp, tcp_r, valid,
                                     selector.velocity_floor, selector.max_horizon)
        extra = current.index_select(-1, self.esra_query_channels)
        query = selector.query_mlp(torch.cat((feature, obj[:, :3], matrix_to_6d(obj_r), tcp,
                                              matrix_to_6d(tcp_r), extra), dim=1))
        distance = (tcp - obj[:, :3]).norm(dim=1)
        return torch.cat((history, feature), dim=1), tokens, query, valid, p, r, cmd, cmd_r, distance

    def _select(self, tokens, query, valid, mode, saved_choice):
        """Replay uses the original choice and mask, even in shuffled minibatches."""
        selector = self.esra_selector
        keys, scores = selector.score_tokens(tokens, selector.score_query(query))
        allowed_time = (selector.horizons[None, :, None] == 0) | valid[:, None, None]
        logits = (scores / selector.temperature()).masked_fill(~allowed_time, -torch.inf)
        post = mode == self.post_mode
        candidates = torch.arange(self.grasp_count, device=mode.device)
        locked_id = mode.abs() if self.single_head else mode
        allowed_grasp = (mode[:, None] == FREE) | (locked_id[:, None] == candidates[None] + 1)
        masked = logits.masked_fill(~allowed_grasp[:, None], -torch.inf).flatten(1)
        if not self.single_head:
            # A point mass at k=0 contributes zero discrete logp in legacy POST.
            padding = torch.arange(masked.shape[1], device=mode.device) == 0
            masked = masked.masked_fill(post[:, None] & padding[None], 0.)
        dist = Categorical(logits=masked, validate_args=False)
        choice = saved_choice
        if choice is None:
            choice = masked.argmax(dim=1) if self.deterministic else dist.sample()
        row = torch.arange(len(choice), device=mode.device)
        chosen = selector.value_mlp(keys.flatten(1, 2)[row, choice])
        if not self.single_head:
            # Only the legacy lift head uses the pooled context.
            weights = logits.flatten(1).softmax(-1).view_as(logits)
            pooled = torch.einsum("bhc,bhcd->bd", weights, selector.value_mlp(keys))
            chosen = torch.where(post[:, None], pooled, chosen)
        z = selector.readout(chosen)
        return choice, dist.log_prob(choice), z, dist.probs.detach()

    def compute(self, inputs, role="policy"):
        raise RuntimeError("Hybrid grasp uses a conditional distribution. Call policy.act() to get the controls.")

    def act(self, inputs, role="policy"):
        states = inputs["states"]
        saved = inputs.get("taken_actions")
        ctx, tokens, query, valid, p, r, cmd, cmd_r, distance = self._encode_hybrid(states)
        if saved is None:
            if self.mode is None:
                self.mode = torch.zeros(len(states), dtype=torch.long, device=states.device)
            mode, choice = self.mode, None
        else:
            if saved.shape != (len(states), self.packed_width):
                raise ValueError(f"Hybrid PPO expects {self.packed_width} columns for replay")
            mode, choice = saved[:, 0].long(), saved[:, 1].long()
        args = (tokens, query, valid, mode, choice)
        if saved is not None and self.esra_selector.checkpoint_tokens and torch.is_grad_enabled():
            choice, log_d, z, probs = checkpoint(self._select, *args, use_reentrant=False)
        else:
            choice, log_d, z, probs = self._select(*args)
        post = mode == self.post_mode
        trunk = self.net if self.single_head else self.net[:-1]
        hidden = trunk(torch.cat((ctx, z), dim=1))
        correction_input = hidden
        feedback = base_r = None
        if self.execution_feedback != "off":
            if saved is None:
                feedback, base_r = self._read_feedback(post)
            else:
                # A shuffled PPO minibatch has no relationship to the current simulator state.
                feedback = saved[:, self.sample_end:]
            correction_input = torch.cat((hidden, feedback), dim=1)
        mean = self.correction(correction_input)
        log_std = self.pre_log_std
        if not self.single_head:
            mean = torch.where(post[:, None], _post_slots(self.net[-1](hidden), mean), mean)
            log_std = torch.where(post[:, None], _post_slots(self.log_std_parameter, log_std), log_std)
        normal = Normal(mean, log_std.clamp(-20., 0.).exp(), validate_args=False)
        pad = post[:, None] & (torch.arange(self.sample_width, device=states.device) == 6)
        if saved is not None:
            sample = saved[:, 2:self.sample_end]
        else:
            sample = (mean if self.deterministic else normal.sample()).masked_fill(pad, 0.)
        log_c = normal.log_prob(sample).masked_fill(pad, 0.).sum(dim=1)
        log_prob = (log_d + log_c)[:, None]

        with torch.no_grad():
            row = torch.arange(len(states), device=states.device)
            grasp = choice % self.grasp_count
            horizon = choice // self.grasp_count
            controls, center, target_r, waypoint = decode_grasp(
                sample, p[row, horizon, grasp], r[row, horizon, grasp], cmd, cmd_r,
                post, self.hybrid_settings, self.ee_limits)
            if saved is None:
                # The sampled mask is final. State changes apply to the NEXT control step.
                fields = [mode[:, None].float(), choice[:, None].float(), sample]
                if feedback is not None:
                    fields.append(feedback)
                saved = torch.cat(fields, dim=1)
                close = controls[:, 6] < 0
                lock = (mode == FREE) & (distance < self.hybrid_settings["lockDistance"])
                near_close = close & (distance < self.hybrid_settings["closeDistance"])
                next_mode = torch.where(lock, grasp + 1, mode)
                # In single-head mode a close keeps the candidate, continuous
                # distribution, standoff and feedback. Only reopening releases it.
                closed_mode = -(grasp + 1) if self.single_head else self.post_mode
                next_mode = torch.where(near_close, closed_mode, next_mode)
                reopen = after_close(mode, self.post_mode) & ~close
                self.mode = torch.where(reopen, FREE, next_mode)
                if base_r is not None:
                    self._target_world = base_r @ target_r
                    self._target_valid = ~reopen if self.single_head else ~post & ~near_close
            info = dict(packed=saved, mode=mode, choice=choice, probabilities=probs,
                        center=center, target_rotation=target_r, waypoint=waypoint,
                        horizon=self.esra_selector.horizons[horizon], controls=controls)
            if "taken_actions" not in inputs:
                info["candidate_rotation"] = r[row, horizon, grasp]
            if feedback is not None:
                info["feedback"] = feedback
            if self.deterministic:
                info["mean_actions"] = controls
        info.update(log_d=log_d, log_c=log_c, mean=mean)
        return controls, log_prob, info
