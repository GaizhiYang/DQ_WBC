"""Offline, three-waypoint reachability check in piper_base_link.

The transforms already use the Piper TCP convention. Keep one shoulder, elbow,
wrist branch and one finger assignment throughout a motion. The test checks
the three poses and rejects large joint discontinuities. Contact and the path
between poses must still be verified in the simulator.
"""
from functools import lru_cache

import numpy as np
import torch

from utils.d1_piper_ik import PiperIK, rotation_vector


@lru_cache(maxsize=2)
def _solver(device):
    return PiperIK(device=device)


def _solve_batch(ik, poses, approach, lift, allow_flip):
    n = len(poses)
    center = poses[:, :3, 3]
    rot = poses[:, :3, :3]
    targets = torch.stack(
        (center - approach * rot[:, :, 2], center, center + center.new_tensor([0.0, 0.0, lift])), dim=1
    )
    # Local Z is the approach axis. A half-turn interchanges the fingers.
    options = torch.stack((rot, rot * rot.new_tensor([-1.0, -1.0, 1.0])), dim=1) if allow_flip else rot[:, None]
    choices = options.shape[1]
    xyz = targets[:, None].expand(-1, choices, -1, -1).reshape(-1, 3)
    rotations = options[:, :, None].expand(-1, -1, 3, -1, -1).reshape(-1, 3, 3)
    q, feasible = ik.branches(xyz, rotations, xyz.new_zeros(len(xyz), 6))
    q = q.reshape(n, choices, 3, 8, 6).transpose(2, 3)
    good = feasible.reshape(n, choices, 3, 8).all(dim=2)
    delta = (q[..., 1:, :] - q[..., :-1, :]).abs().amax(dim=(-1, -2))
    # Short Cartesian strokes must not force an elbow/wrist wraparound.
    good = good & (delta <= 1.5)
    margin = torch.minimum(q - ik.lower, ik.upper - q).amin(dim=(-1, -2))
    quality = 0.5 * (margin / 0.25).clamp(0.0, 1.0) + 0.5 * torch.exp(-delta)
    score = quality.masked_fill(~good, -1.0).reshape(n, -1)
    best, index = score.max(dim=1)
    row = torch.arange(n, device=poses.device)
    flip = index >= 8
    # Return bounded reference values even for a rejected proposal. Only
    # rows with valid=True should ever be sent to the simulator.
    q = q[row, index // 8, index % 8].clamp(ik.lower, ik.upper)
    p_fk, r_fk = ik.forward(q)
    r_target = options[row, index // 8][:, None]
    pos_error = (targets - p_fk).norm(dim=-1).amax(dim=-1)
    rot_error = rotation_vector(r_target @ r_fk.transpose(-1, -2)).norm(dim=-1).amax(dim=-1)
    valid = (best >= 0.0) & (pos_error <= 0.001) & (rot_error <= 0.01)
    return dict(
        valid=valid,
        q=q,
        flip=flip,
        pos_error=pos_error,
        rot_error=rot_error,
        quality=torch.where(valid, best, torch.zeros_like(best)),
    )


@torch.no_grad()
def solve_paths(poses, device='cpu', approach=0.06, lift=0.12, *, allow_flip=True):
    """Solve N object grasp targets, shape (N,4,4), in arm-base TCP axes.

    Returns NumPy arrays. q is (N,3,6) float32 radians in joint1..joint6
    order for pregrasp, grasp and lift. Pregrasp backs off along TCP -Z,
    lift moves along arm-base +Z. flip=True uses R @ diag(-1,-1,1).
    Set allow_flip=False to require the supplied TCP axes at all waypoints.
    pos_error (m) and rot_error (rad) are maximum waypoint errors. Quality
    in [0, 1] rewards joint-limit clearance and small inter-waypoint jumps.
    """
    a = np.asarray(poses, dtype=np.float32)
    if a.ndim != 3 or a.shape[1:] != (4, 4) or not np.isfinite(a).all():
        raise ValueError("poses must contain finite (N,4,4) transforms")
    if not (np.isfinite([approach, lift]).all() and approach >= 0 and lift >= 0):
        raise ValueError("approach and lift must be nonnegative finite distances")
    r = a[:, :3, :3]
    if not (
        np.allclose(a[:, 3], [0.0, 0.0, 0.0, 1.0])
        and np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-3)
        and np.allclose(np.linalg.det(r), 1.0, atol=1e-3)
    ):
        raise ValueError("poses must be proper homogeneous transforms")
    if not len(a):
        return dict(
            valid=np.empty(0, bool),
            q=np.empty((0, 3, 6), np.float32),
            flip=np.empty(0, bool),
            pos_error=np.empty(0, np.float32),
            rot_error=np.empty(0, np.float32),
            quality=np.empty(0, np.float32),
        )
    ik = _solver(torch.device(device))
    batches = []
    for start in range(0, len(a), 4096):
        t = torch.as_tensor(a[start : start + 4096], device=device)
        batches.append(_solve_batch(ik, t, float(approach), float(lift), allow_flip))
    return {key: torch.cat([b[key] for b in batches]).cpu().numpy() for key in batches[0]}
