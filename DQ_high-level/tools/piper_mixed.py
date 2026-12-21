"""Kinematic coverage, fixed source prescreen and physical replacements for Level02."""
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from tools.piper_bank_ik import solve_paths
from utils.d1_piper_robot import load_d1_piper_spec


def coverage(entry, poses):
    """72 design layouts, fixed finger order, 6 cm pregrasp and 12 cm vertical lift."""
    dist, height, yaw = np.array(list(product(
        (.35, .42, .51), (.32, .45, .58), range(0, 360, 45)
    ))).T
    world = np.tile(np.eye(4), (len(dist), 1, 1))
    rest = Rotation.from_quat(entry['orientation'])
    world[:, :3, :3] = (Rotation.from_euler('z', yaw, degrees=True) * rest).as_matrix()
    world[:, 0, 3] = dist
    world[:, 2, 3] = height - .54 + entry['height'] + .002
    tcp = world[:, None] @ poses[None]
    path = solve_paths(tcp.reshape(-1, 4, 4), allow_flip=False)
    q = path['q']
    smooth = (np.abs(np.diff(q, axis=1)).max(2) < [.59, .83]).all(1)
    spec = load_d1_piper_spec()
    lower, upper = (np.asarray(x[16:22], np.float32) for x in (spec.lower, spec.upper))
    margin = np.minimum(q - lower, upper - q).min((1, 2))
    return (path['valid'] & smooth & (margin >= np.deg2rad(5))).reshape(len(dist), -1)


def spread(poses):
    """Two grasps are near duplicates if their centers and both axes are close."""
    p = poses[:, :3, 3]
    y, z = poses[:, :3, 1], poses[:, :3, 2]
    return np.maximum.reduce([
        np.linalg.norm(p[:, None] - p[None, :], axis=2) / .003,
        np.arccos(np.clip(abs(y @ y.T), 0, 1)) / np.deg2rad(5),
        np.arccos(np.clip(z @ z.T, -1, 1)) / np.deg2rad(5),
    ])


def _best(ids, good, gap, selected, *, strict):
    if selected:
        novelty = gap[np.ix_(ids, selected)].min(axis=1)
        if strict or (novelty >= 1).any():
            ids, novelty = ids[novelty >= 1], novelty[novelty >= 1]
    else:
        novelty = np.zeros(len(ids))
    if not len(ids):
        return None
    # First cover layouts with no options, then those with just 1, 2, 3, 4.
    count = good[:, selected].sum(axis=1)
    gain = [good[count == i][:, ids].sum(0) for i in range(5)]
    prefer_oblique = (ids >= 30) & (ids < 60)
    return ids[np.lexsort([novelty, prefer_oblique, *gain[::-1]])[-1]]


def _quota(ids, selected):
    v2 = sum(i < 30 for i in selected)
    v3 = sum(30 <= i < 60 for i in selected)
    return ids[((ids < 30) & (v2 < 15)) | ((ids >= 30) & (ids < 60) & (v3 < 15))]


def preselect(good, gap):
    """Reproduce the 15+15 proposal from the first 60 entries, before physics."""
    order = []
    for _ in range(30):
        ids = _quota(np.setdiff1d(np.arange(60), order), order)
        order.append(_best(ids, good, gap, order, strict=False))
    return np.asarray(order)


def _recover_layouts(kept, proposal, good, gap):
    """Trade a redundant slot for a new contact only if it closes a gap without opening one."""
    while len(kept) == 30:
        count = good[:, kept].sum(1)
        fresh = np.flatnonzero(good[count == 0].any(0))
        fresh = fresh[fresh >= 60]
        if not len(fresh):
            return
        best = None
        for j, old in enumerate(kept):
            rest = kept[:j] + kept[j+1:]
            ids = fresh[gap[np.ix_(fresh, rest)].min(axis=1) >= 1]
            updated = count[:, None] - good[:, old, None] + good[:, ids]
            # Keep all previously covered layouts, even when many new ones could be added.
            eligible = np.flatnonzero((updated[count > 0] > 0).all(0))
            for k in eligible:
                score = (np.count_nonzero(updated[:, k]), np.minimum(updated[:, k], 5).sum(),
                         old not in proposal, updated[:, k].sum())
                if best is None or score > best[0]:
                    best = score, j, ids[k]
        if best is None:
            return
        kept[best[1]] = best[2]


def choose(entry, row):
    """Retain distinct passing proposals and fill gaps with verified alternatives."""
    ok = row['valid'] & row['success'].all(1)
    # Include all 60 originals for the prescreen, but only simulate coverage for passing extras.
    pool = np.r_[np.arange(60), np.flatnonzero(ok[60:]) + 60]
    poses = row['poses'][pool]
    good, gap = coverage(entry, poses), spread(poses)
    proposal = preselect(good, gap)
    kept = []
    for i in proposal:
        if ok[i] and (not kept or gap[i, kept].min() >= 1):
            kept.append(i)
    while len(kept) < 30:
        ids = np.setdiff1d(np.flatnonzero(ok[pool]), kept)
        pick = _best(_quota(ids, kept), good, gap, kept, strict=True)
        if pick is None:
            # Only break the quota if it leaves no distinct, tested candidate.
            pick = _best(ids, good, gap, kept, strict=True)
        if pick is None:
            break
        kept.append(pick)
    _recover_layouts(kept, proposal, good, gap)
    return pool[kept], proposal, good[:, kept].sum(1)
