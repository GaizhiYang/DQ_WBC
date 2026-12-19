"""ESRA-v2: embodied, spatiotemporal, reachability-supervised grasp attention.

doc/ESRA-v2_具身拦截监督的动态抓取选择_顶会构思方案.md, sections 4.4-4.6.

Actor side (deployed, section 4.4). The current grasp candidates G_c(t) are
carried along the relative EKF forecast,
    G_{h,c} = X(t+h) X(t)^-1 G_c(t),  h in {0} + the EKF horizons (<= 0.9 s),
and every token is described in frame A, in the measured EE frame, and by the
velocity needed to reach it on time. An embodied query (object feature, object
pose, EE pose, arm joints, gripper, base commands, last action) scores the
tokens with an MLP; a softmax with a learned temperature pools them, and a
nonlinear readout z replaces the 6-d GFM output in the actor MLP. Only the
existing D1 observations are used: no T, odometry, IMU or world frame.

Training side (sections 4.2, 4.5, 4.6). R-online's privileged interception
search labels each state with the candidate c*, the earliest interception
time tau*, its horizon h* and the target p* (frame A). The labels reach the
critic and the auxiliary losses through a critic-only observation block whose
channels are ESRA_PRIVILEGED_NAMES.

Pure torch: no Isaac Gym and no skrl, so the tests run on CPU.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from modules.reachability import matrix_from_6d, matrix_to_6d, quat_to_matrix, yaw_matrix

# Critic-only block written by utils/margin_task.py, one row per environment.
ESRA_PRIVILEGED_NAMES = (
    "candidate",         # c*: candidate index (0..29) as a float
    "intercept_s",       # tau*: earliest interception time
    "horizon_s",         # h*: search horizon of the label (first reached, else the last)
    "margin_s",          # privileged margin M, clipped to env.margin.clip
    "target_x", "target_y", "target_z",  # p*: c* at h*, frame A
    "table_vx", "table_vy",  # carrier planar velocity, robot heading frame
    "table_yaw_rate",
    "reached",           # 1 if some candidate is reachable within the search horizon
)
ESRA_PRIVILEGED_WIDTH = len(ESRA_PRIVILEGED_NAMES)
ESRA_LABEL = {name: index for index, name in enumerate(ESRA_PRIVILEGED_NAMES)}

# Per token: position (frame A), rotation (6D), horizon / max horizon, position
# and rotation in the measured EE frame, asinh(required velocity), forecast validity.
TOKEN_FEATURE_NAMES = (
    "pos_x", "pos_y", "pos_z", "rot6d_0", "rot6d_1", "rot6d_2", "rot6d_3", "rot6d_4", "rot6d_5",
    "horizon", "ee_pos_x", "ee_pos_y", "ee_pos_z", "ee_rot6d_0", "ee_rot6d_1", "ee_rot6d_2",
    "ee_rot6d_3", "ee_rot6d_4", "ee_rot6d_5", "required_vx", "required_vy", "required_vz", "valid")
TOKEN_FEATURES = len(TOKEN_FEATURE_NAMES)
# Query: object pose and EE pose, each position + 6D rotation.
QUERY_POSE_FEATURES = 18

# Frame-layout keys (see validate_esra_layout). The geometry channels are
# consumed unnormalized; the query channels are used as normalized features.
GEOMETRY_BLOCKS = (("object_pose", 6), ("ee_position", 3), ("ee_rotation", 6),
                   ("grasp_positions", None), ("grasp_rotations", None))
QUERY_BLOCKS = ("arm_joints", "gripper", "commands", "last_action")


# --------------------------------------------------------------------- geometry
def rpy_to_matrix(rpy):
    """R = Rz(yaw) Ry(pitch) Rx(roll) of [..., 3] angles.

    The convention of every RPY observation in the teacher: isaacgym's
    quat_from_euler_xyz / euler_from_quat and PredictPoint._rpy_to_matrix.
    Continuous in the angles, so the +-pi wrap of the observation is harmless.
    """
    roll, pitch, yaw = rpy.unbind(-1)
    cr, sr, cp, sp, cy, sy = (torch.cos(roll), torch.sin(roll), torch.cos(pitch),
                              torch.sin(pitch), torch.cos(yaw), torch.sin(yaw))
    return torch.stack((
        cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
        -sp, cp * sr, cp * cr), dim=-1).reshape(*rpy.shape[:-1], 3, 3)


# Gram-Schmidt of the first two columns [R[:, 0], R[:, 1]] (rotation_6d's order).
rotation6d_to_matrix = matrix_from_6d


def spatiotemporal_candidates(object_position, object_rotation, future_positions, future_rotations,
                              grasp_positions, grasp_rotations):
    """Candidate poses carried along the forecast object motion, h = 0 first.

    object_* [B, 3] / [B, 3, 3] and future_* [B, K, 3] / [B, K, 3, 3] are object
    poses in frame A now and at the K forecast horizons; grasp_* [B, C, 3] /
    [B, C, 3, 3] are the current candidates in frame A. Returns positions
    [B, K + 1, C, 3] and rotations [B, K + 1, C, 3, 3] of X(t+h) X(t)^-1 G_c(t).
    """
    delta = future_rotations @ object_rotation.transpose(-1, -2).unsqueeze(1)  # [B, K, 3, 3]
    lever = grasp_positions - object_position.unsqueeze(1)                    # [B, C, 3]
    moved = torch.einsum("bkij,bcj->bkci", delta, lever) + future_positions.unsqueeze(2)
    turned = delta.unsqueeze(2) @ grasp_rotations.unsqueeze(1)                 # [B, K, C, 3, 3]
    positions = torch.cat((grasp_positions.unsqueeze(1), moved), dim=1)
    rotations = torch.cat((grasp_rotations.unsqueeze(1), turned), dim=1)
    return positions, rotations


def token_features(positions, rotations, horizons, ee_position, ee_rotation, valid,
                   velocity_floor=0.15, max_horizon=0.9):
    """[B, H, C, TOKEN_FEATURES] descriptors of the spatiotemporal tokens.

    horizons [H] start at 0; valid [B] is the EKF forecast validity (h = 0 is
    always valid). The required velocity (p - p_EE) / max(h, velocity_floor)
    is in frame A, where the EE-goal increments act; asinh keeps its scale.
    """
    batch, count, candidates, _ = positions.shape
    offset = positions - ee_position[:, None, None, :]
    inverse = ee_rotation.transpose(-1, -2)
    local_position = torch.einsum("bij,bhcj->bhci", inverse, offset)
    local_rotation = inverse[:, None, None] @ rotations
    duration = horizons.clamp_min(velocity_floor).view(1, count, 1, 1)
    horizon = (horizons / max_horizon).view(1, count, 1, 1).expand(batch, count, candidates, 1)
    is_current = (horizons == 0).view(1, count, 1, 1)
    valid = valid.to(positions.dtype).view(batch, 1, 1, 1)
    validity = torch.where(is_current, torch.ones_like(valid), valid).expand(batch, count, candidates, 1)
    return torch.cat((positions, matrix_to_6d(rotations), horizon, local_position,
                      matrix_to_6d(local_rotation), torch.asinh(offset / duration), validity), dim=-1)


def query_to_arm_frame(points, yaw, base_quat):
    """Query-frame points [N, 3] (yaw-aligned, z up) into frame A (full base rotation).

    Both frames have their origin at the arm base (modules.reachability.query_frame
    and utils.object_pose.object_pose_in_arm_frame use the same mount).
    """
    world = yaw_matrix(yaw) @ points.unsqueeze(-1)
    return (quat_to_matrix(base_quat).transpose(-1, -2) @ world).squeeze(-1)


def carrier_velocity_in_heading_frame(body_velocity, carrier_yaw, heading_yaw):
    """Carrier body-frame planar velocity [N, 2] in the frame of heading_yaw [N]."""
    world_yaw = carrier_yaw - heading_yaw
    cos, sin = torch.cos(world_yaw), torch.sin(world_yaw)
    vx, vy = body_velocity[:, 0], body_velocity[:, 1]
    return torch.stack((cos * vx - sin * vy, sin * vx + cos * vy), dim=-1)


# ----------------------------------------------------------------------- labels
def interception_labels(best, candidate):
    """Label horizon index k*, candidate c* and the reached flag (section 4.2).

    best [N, H] are the per-horizon best margins h_k - T of
    reachability.interception_margin, candidate [N, H] their candidates. k* is
    the first horizon with a nonnegative margin (the one intercept_time
    interpolates up to), or the last horizon if none; c* is the best candidate
    there, so without a crossing it is the best one at the last horizon.
    """
    reached_mask = best >= 0
    reached = reached_mask.any(dim=-1)
    first = reached_mask.to(best.dtype).argmax(dim=-1)
    index = torch.where(reached, first, torch.full_like(first, best.shape[1] - 1))
    chosen = candidate.gather(1, index.unsqueeze(1)).squeeze(1)
    return index, chosen, reached


def privileged_block(candidate, intercept, horizon, margin, target, table_velocity, table_yaw_rate,
                     reached):
    """Rows of the critic-only block in ESRA_PRIVILEGED_NAMES order, [N, ESRA_PRIVILEGED_WIDTH]."""
    columns = (candidate.to(intercept.dtype), intercept, horizon, margin, target[:, 0], target[:, 1],
               target[:, 2], table_velocity[:, 0], table_velocity[:, 1], table_yaw_rate,
               reached.to(intercept.dtype))
    return torch.stack(columns, dim=-1)


# ------------------------------------------------------------------------ layout
def validate_esra_layout(layout):
    """Check a frame layout published by the environment (D1PiperPickMulti.esra_frame_layout).

    Offsets count from the start of one raw frame (object features first);
    "gripper", "commands" and "last_action" are [offset, width] pairs.
    """
    required = ("frame_width", "object_pose", "ee_position", "ee_rotation", "arm_joints", "gripper",
                "commands", "future_poses", "future_valid", "horizons", "grasp_positions",
                "grasp_rotations", "num_candidates", "last_action")
    missing = [key for key in required if key not in layout]
    if missing:
        raise ValueError("ESRA frame layout misses " + ", ".join(missing))
    horizons = [float(value) for value in layout["horizons"]]
    if not horizons or any(value <= 0 for value in horizons) or horizons != sorted(set(horizons)):
        raise ValueError("ESRA forecast horizons must be positive and strictly increasing")
    width = int(layout["frame_width"])
    taken = set()
    for start, size in _layout_ranges(layout):
        if start < 0 or start + size > width:
            raise ValueError("ESRA frame layout range lies outside the frame")
        channels = set(range(start, start + size))
        if taken & channels:
            raise ValueError("ESRA frame layout ranges overlap")
        taken |= channels
    return layout


def _layout_ranges(layout):
    candidates = int(layout["num_candidates"])
    horizons = len(layout["horizons"])
    ranges = [(int(layout["object_pose"]), 6), (int(layout["ee_position"]), 3),
              (int(layout["ee_rotation"]), 6), (int(layout["arm_joints"]), 6),
              (int(layout["future_poses"]), 6 * horizons), (int(layout["future_valid"]), 1),
              (int(layout["grasp_positions"]), 3 * candidates),
              (int(layout["grasp_rotations"]), 3 * candidates)]
    ranges += [(int(layout[key][0]), int(layout[key][1])) for key in ("gripper", "commands", "last_action")]
    return ranges


def esra_geometry_channels(layout):
    """Frame-relative channels the selector reads unnormalized (sorted list)."""
    candidates = int(layout["num_candidates"])
    horizons = len(layout["horizons"])
    ranges = ((layout["object_pose"], 6), (layout["ee_position"], 3), (layout["ee_rotation"], 6),
              (layout["future_poses"], 6 * horizons), (layout["future_valid"], 1),
              (layout["grasp_positions"], 3 * candidates), (layout["grasp_rotations"], 3 * candidates))
    return sorted(channel for start, size in ranges for channel in range(int(start), int(start) + size))


def esra_query_channels(layout):
    """Frame-relative normalized query channels: arm joints, gripper, commands, last action."""
    ranges = [(layout["arm_joints"], 6)] + [tuple(layout[key]) for key in QUERY_BLOCKS[1:]]
    return [channel for start, size in ranges for channel in range(int(start), int(start) + int(size))]


def stacked_channels(frame_channels, frame_width, frames):
    """The same channels in every frame of a stacked observation (oldest frame first)."""
    return [frame * frame_width + channel for frame in range(frames) for channel in frame_channels]


# ---------------------------------------------------------------------- selector
class ESRASelector(nn.Module):
    """Spatiotemporal grasp attention with an embodied query and a nonlinear readout."""

    def __init__(self, obj_feat_dim, query_extra_dim, horizons, num_candidates=30, token_dim=32,
                 readout_dim=32, velocity_floor=0.15, max_horizon=0.9, checkpoint_tokens=False):
        super().__init__()
        horizons = [float(value) for value in horizons]
        if not horizons or any(value <= 0 or value > max_horizon + 1e-9 for value in horizons):
            raise ValueError("ESRA token horizons must lie in (0, max_horizon]")
        if min(token_dim, readout_dim, num_candidates) < 1 or velocity_floor <= 0:
            raise ValueError("ESRA sizes must be positive")
        self.num_candidates = int(num_candidates)
        self.max_horizon = float(max_horizon)
        self.velocity_floor = float(velocity_floor)
        self.readout_dim = int(readout_dim)
        # Recompute the per-token networks in the backward pass instead of storing
        # their activations (a PPO minibatch has 32768 x 120 tokens; at D1 sizes the
        # actor's saved activations drop from 5.6 to 1.8 GB). Same values and
        # gradients, one extra token forward.
        self.checkpoint_tokens = bool(checkpoint_tokens)
        self.register_buffer("horizons", torch.tensor([0.0] + horizons), persistent=False)
        d = int(token_dim)
        self.token_mlp = nn.Sequential(nn.Linear(TOKEN_FEATURES, d), nn.ELU(), nn.Linear(d, d))
        # Raw horizons enter the features too; the slot embedding marks each token's time.
        self.horizon_embedding = nn.Parameter(torch.zeros(len(horizons) + 1, d))
        self.query_mlp = nn.Sequential(nn.Linear(obj_feat_dim + QUERY_POSE_FEATURES + query_extra_dim, 64),
                                       nn.ELU(), nn.Linear(64, d))
        # s = MLP([q; k]) with the query half computed once per sample.
        self.score_query = nn.Linear(d, d)
        self.score_key = nn.Linear(d, d, bias=False)
        self.score_out = nn.Linear(d, 1)
        self.log_temperature = nn.Parameter(torch.zeros(()))
        self.value_mlp = nn.Sequential(nn.Linear(d, d), nn.ELU())
        self.readout = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.Linear(d, self.readout_dim))
        # Auxiliary heads (L_tau, L_p). Present in every run so the actor's
        # checkpoint layout does not depend on whether supervision is on.
        self.tau_head = nn.Linear(self.readout_dim, 1)
        self.target_head = nn.Linear(self.readout_dim, 3)

    @property
    def num_horizons(self):
        return self.horizons.numel()

    def temperature(self):
        return self.log_temperature.clamp(math.log(0.05), math.log(10.0)).exp()

    def forward(self, obj_feat, object_pose, future_poses, future_valid, grasp_positions, grasp_rpy,
                ee_position, ee_rotation6d, query_extra):
        """All poses in frame A and unnormalized.

        obj_feat [B, F]; object_pose [B, 6] (position, RPY); future_poses [B, K, 6];
        future_valid [B]; grasp_positions / grasp_rpy [B, C, 3]; ee_position [B, 3];
        ee_rotation6d [B, 6]; query_extra [B, E] (normalized proprioception, commands
        and last action). Returns z [B, R], attention / logits [B, K + 1, C], and the
        auxiliary predictions tau [B] and target [B, 3].
        """
        object_rotation = rpy_to_matrix(object_pose[:, 3:6])
        ee_rotation = rotation6d_to_matrix(ee_rotation6d)
        positions, rotations = spatiotemporal_candidates(
            object_pose[:, :3], object_rotation, future_poses[..., :3], rpy_to_matrix(future_poses[..., 3:6]),
            grasp_positions, rpy_to_matrix(grasp_rpy))
        features = token_features(positions, rotations, self.horizons, ee_position, ee_rotation,
                                  future_valid, self.velocity_floor, self.max_horizon)
        query = self.query_mlp(torch.cat((obj_feat, object_pose[:, :3], matrix_to_6d(object_rotation),
                                          ee_position, matrix_to_6d(ee_rotation), query_extra), dim=-1))
        arguments = (features, self.score_query(query), self.temperature())
        if self.checkpoint_tokens and torch.is_grad_enabled():
            logits, attention, pooled = checkpoint(self._attend, *arguments, use_reentrant=False)
        else:
            logits, attention, pooled = self._attend(*arguments)
        z = self.readout(pooled)
        return {"z": z, "attention": attention, "logits": logits, "horizons": self.horizons,
                "tau": self.tau_head(z).squeeze(-1), "target": self.target_head(z)}

    def score_tokens(self, features, query_hidden):
        """Shared by the pooled ESRA actor and the discrete grasp selector."""
        keys = self.token_mlp(features) + self.horizon_embedding[None, :, None, :]
        hidden = F.elu(self.score_key(keys) + query_hidden[:, None, None, :])
        return keys, self.score_out(hidden).squeeze(-1)

    def _attend(self, features, query_hidden, temperature):
        """Per-token networks: logits / attention [B, H, C] and the pooled value [B, d]."""
        keys, logits = self.score_tokens(features, query_hidden)
        batch, count, candidates = logits.shape
        attention = torch.softmax(logits.reshape(batch, -1) / temperature, dim=-1)
        attention = attention.reshape(batch, count, candidates)
        pooled = torch.einsum("bhc,bhcd->bd", attention, self.value_mlp(keys))
        return logits, attention, pooled


# ------------------------------------------------------------------- objectives
def esra_lambda(step, total, gate_open, anneal_start_fraction, anneal_end_fraction):
    """lambda(t) in [0, 1] (section 4.5): 0 until T passes its gate, 1 until the
    T freeze, then linear to 0 at anneal_end_fraction of the planned steps."""
    if not gate_open:
        return 0.0
    start, end = anneal_start_fraction * total, anneal_end_fraction * total
    if step <= start:
        return 1.0
    if step >= end:
        return 0.0
    return 1.0 - (step - start) / (end - start)


def esra_losses(output, labels, tau_clip, previous_attention=None):
    """Auxiliary losses of section 4.5 and diagnostics, from one actor forward pass.

    output: ESRASelector.forward's dict (newest frame). labels [B, ESRA_PRIVILEGED_WIDTH]:
    the raw privileged block of the same frame, or None (consistency only).
    previous_attention [B, H, C] (no gradient): the previous frame's attention.

      L_sel  = -log sum_h alpha[h, c*]  (+ -log alpha[h_near, c*] where tau* <= the
               largest token horizon; h_near is the token horizon nearest to tau*,
               averaged over the whole batch)
      L_tau  = Huber(tau_hat, clip(tau*, 0, tau_clip))
      L_p    = Huber(p_hat, p*), summed over xyz
      L_cons = KL(beta_t || sg(beta_t-1)) on the candidate marginals beta = sum_h alpha:
               commitment to a grasp; the joint (h, c) attention is expected to
               move to shorter horizons as the interception approaches.
    Returns (losses: name -> scalar tensor, metrics: name -> detached scalar tensor;
    callers average the metrics over minibatches and synchronize once).
    """
    attention = output["attention"]
    batch, count, candidates = attention.shape
    marginal = attention.sum(dim=1)
    log_marginal = marginal.clamp_min(1e-8).log()
    losses, metrics = {}, {}
    with torch.no_grad():
        flat = attention.reshape(batch, -1)
        entropy = -(flat * flat.clamp_min(1e-12).log()).sum(-1)
        metrics["attention entropy (normalized)"] = (entropy / math.log(count * candidates)).mean()
        metrics["attention max weight"] = flat.max(dim=-1).values.mean()
        horizon_mass = attention.sum(dim=-1).mean(dim=0)
        for index in range(count):
            metrics[f"attention mass h{index}"] = horizon_mass[index]
    if labels is not None:
        chosen = labels[:, ESRA_LABEL["candidate"]].round().long().clamp(0, candidates - 1)
        tau = labels[:, ESRA_LABEL["intercept_s"]]
        target = labels[:, ESRA_LABEL["target_x"]:ESRA_LABEL["target_z"] + 1]
        horizons = output.get("horizons")
        if horizons is None:
            raise ValueError("esra_losses needs the token horizons in output['horizons']")
        selection = -log_marginal.gather(1, chosen[:, None]).squeeze(1)
        near = tau <= horizons[-1] + 1e-6
        nearest = (horizons.view(1, -1) - tau.view(-1, 1)).abs().argmin(dim=-1)
        joint = attention[torch.arange(batch, device=attention.device), nearest, chosen]
        joint_loss = torch.where(near, -joint.clamp_min(1e-8).log(), torch.zeros_like(joint))
        losses["sel"] = selection.mean() + joint_loss.mean()
        tau_target = tau.clamp(0.0, tau_clip)
        losses["tau"] = F.huber_loss(output["tau"], tau_target)
        losses["pos"] = F.huber_loss(output["target"], target, reduction="none").sum(-1).mean()
        with torch.no_grad():
            metrics["selection accuracy"] = (marginal.argmax(dim=-1) == chosen).float().mean()
            predicted = flat.argmax(dim=-1)
            joint_hit = (predicted // candidates == nearest) & (predicted % candidates == chosen) & near
            # Among states whose interception lies inside the token window (0 if none).
            metrics["joint accuracy (tau* in window)"] = (
                joint_hit.float().sum() / near.float().sum().clamp_min(1.0))
            metrics["label in token window fraction"] = near.float().mean()
            metrics["label reached fraction"] = labels[:, ESRA_LABEL["reached"]].mean()
            metrics["tau MAE (s)"] = (output["tau"] - tau_target).abs().mean()
            metrics["target error (m)"] = (output["target"] - target).norm(dim=-1).mean()
    if previous_attention is not None:
        previous = previous_attention.sum(dim=1).clamp_min(1e-8).log()
        losses["cons"] = (marginal * (log_marginal - previous)).sum(-1).mean()
        with torch.no_grad():
            metrics["candidate switch fraction"] = (
                marginal.argmax(dim=-1) != previous.argmax(dim=-1)).float().mean()
    return losses, metrics
