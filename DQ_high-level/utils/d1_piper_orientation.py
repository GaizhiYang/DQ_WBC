"""Continuous Piper TCP orientation features and local-frame rotation actions.

Quaternions are xyzw. Features are the first two rotation-matrix columns,
concatenated as [R[:, 0], R[:, 1]], and are invariant to quaternion sign.
"""
import torch
import torch.nn.functional as F


@torch.jit.script
def rotation_6d(quaternion: torch.Tensor) -> torch.Tensor:
    q = F.normalize(quaternion, dim=-1)
    x, y, z, w = q.unbind(-1)
    return torch.stack((1 - 2 * (y*y + z*z), 2 * (x*y + w*z),
                        2 * (x*z - w*y), 2 * (x*y - w*z),
                        1 - 2 * (x*x + z*z), 2 * (y*z + w*x)), -1)


@torch.jit.script
def integrate_rotation_vector(quaternion: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Left-compose Exp(delta) in the arm-base frame, with no Euler singularity."""
    theta = delta.norm(p=2, dim=-1, keepdim=True)
    scale = torch.where(theta > 1e-6, torch.sin(theta * .5) / theta.clamp_min(1e-12),
                        .5 - theta.square() / 48.)
    vector, scalar = delta * scale, torch.cos(theta * .5)
    q = F.normalize(quaternion, dim=-1)
    result = torch.cat((scalar * q[..., :3] + q[..., 3:] * vector
                        + torch.cross(vector, q[..., :3], dim=-1),
                        scalar * q[..., 3:] - (vector * q[..., :3]).sum(-1, keepdim=True)), -1)
    return F.normalize(result, dim=-1)
