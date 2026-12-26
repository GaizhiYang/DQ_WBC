"""Build V4 object-frame TCP references once, without changing the actor bank."""
import math

import numpy as np
import torch

from utils.d1_piper_ik import PiperIK, quat_to_matrix, rotation_vector
from utils.pose_samples import distance_bin


def valid_entries(entries, valid_path, world_obj, height):
    """V4 fixture support plus the live table-height test in world coordinates."""
    above = (entries * world_obj[:, None, 2]).sum(-1) + height[:, None] >= 0.
    return valid_path & above


def select_entry(bank, entries, valid_path, previous, pos, rot, world_obj, height, scale):
    """Keep the same screened V4 entry until it becomes invalid, in object coordinates."""
    valid = valid_entries(entries, valid_path, world_obj, height)
    keep = (previous >= 0) & valid.gather(1, previous.clamp_min(0)[:, None]).squeeze(1)
    trace = (bank[..., :3, :3] * rot[:, None]).sum((-1, -2))
    angle = ((trace - 1.) * .5).clamp(-1., 1.).acos()
    cost = (entries - pos[:, None]).square().sum(-1) + (scale * angle).square()
    best_cost, best = cost.masked_fill(~valid, torch.inf).min(1)
    return torch.where(keep, previous, torch.where(best_cost.isfinite(), best, -1)), keep


@torch.no_grad()
def backoff_references(path, names, candidates, *, return_support=False):
    """Keep each 0..20 cm prefix that passes same-branch IK at the bank fixture.

    The saved joint solution fixes finger assignment. The 5 degree clearance
    filters synthetic examples only, never policy actions or observed poses.
    """
    if not path or not names:
        raise ValueError('Stepwise V4 references require a screened Piper TCP bank and object names')
    device = candidates.device
    n = min(len(names), len(candidates))
    with np.load(path, allow_pickle=False) as bank:
        def read(prefix):
            return torch.as_tensor(np.stack([bank[prefix + name] for name in names[:n]]),
                                   device=device, dtype=torch.float32)
        try:
            initial = read('screen/initial/').reshape(-1, 7)
            reference = read('screen/q/').reshape(-1, 3, 6)[:, 1]
        except KeyError as exc:
            raise ValueError('Stepwise backoff requires V4 screen/initial and screen/q') from exc

    bank_pos = candidates[:n, :, :3, 3]
    local = candidates[:n, :, :3, :3].reshape(-1, 3, 3)
    world = quat_to_matrix(initial[:, 3:])
    pos = (world @ bank_pos.reshape(-1, 3, 1)).squeeze(-1) + initial[:, :3]
    rot = world @ local
    ik = PiperIK(device=device)
    row = torch.arange(len(pos), device=device)
    qs, valid = ik.branches(pos, rot, reference)
    branch = (qs - reference[:, None]).norm(dim=-1).masked_fill(~valid, torch.inf).argmin(1)
    if not (qs[row, branch] - reference).abs().lt(.01).all():
        raise ValueError('V4 TCP candidates do not match the stored IK solutions')

    previous = reference
    valid_path = torch.ones(len(pos), dtype=torch.bool, device=device)
    masks = []
    for cm in range(21):
        target = pos - (.01 * cm) * rot[:, :, 2]
        qs, valid = ik.branches(target, rot, previous)
        q = qs[row, branch]
        actual, axes = ik.forward(q)
        valid_path &= valid[row, branch] & ((actual - target).norm(dim=-1) <= .001)
        valid_path &= rotation_vector(rot @ axes.transpose(-1, -2)).norm(dim=-1) <= .01
        valid_path &= (q - previous).abs().amax(dim=-1) <= 1.5
        valid_path &= torch.minimum(q - ik.lower, ik.upper - q).amin(-1) >= math.radians(5)
        masks.append(valid_path.clone())
        previous = q

    # The closest grasp may differ from the one which generated this example.
    # Bin by measured nearest distance, rounding only synthetic float32 noise.
    support = torch.stack(masks)
    cm, index = support.nonzero(as_tuple=True)
    obj = index // bank_pos.size(1)
    axis = local[index]
    xyz = bank_pos.reshape(-1, 3)[index] - (.01 * cm[:, None]) * axis[:, :, 2]
    nearest = (xyz[:, None] - bank_pos[obj]).norm(dim=-1).amin(dim=1)
    bins = distance_bin((nearest * 1.e6).round() / 1.e6)
    if not len(obj) or not ((bins >= 0) & (bins < 10)).all():
        raise ValueError('V4 produced invalid reference distances')
    from utils.pose_prior import pose_vector
    result = pose_vector(xyz, axis), obj * 15 + bins
    if return_support:
        return (*result, support.view(21, n, -1))
    return result
