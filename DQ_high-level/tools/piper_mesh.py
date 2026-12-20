"""Offline Level02 antipodal grasp sampler. Distances in m, rotations in SO(3).

Output follows the original object-frame bank: raw +X is the closing axis,
+Z points into the object. Right-multiply rotation by Piper's correction for
the actual TCP frame. Collision checks use sampled surfaces and convex gripper
sweeps; they are a geometric prefilter, not a physics grasp test.
"""
import base64
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from tools.grasp_mesh import gripper_meshes
from tools.shape_pointnet import triangles
from utils.conveyor import conveyor_objects
from utils.d1_piper_robot import load_d1_piper_spec
from utils.grasp_candidates import grasp_frame

DATA = Path(__file__).resolve().parents[1] / 'data/asset'
OPEN = load_d1_piper_spec().gripper_max_width
STANDOFF = 0.08
GRID = 0.001
OBLIQUE_BOUNDS = (31, 75)


def as_piper_tcp_bank(bank):
    """Convert once at export, after mesh sweeps and IK in the sampler's X-jaw frame."""
    if grasp_frame(bank) == 'piper_tcp':
        raise ValueError('Grasps are already in the Piper TCP frame')
    correction = np.asarray(load_d1_piper_spec().grasp_rotation_correction)
    result = dict(bank)
    for key, source in bank.items():
        if key.startswith('grasp/'):
            pose = source.copy()
            pose[..., :3, :3] = source[..., :3, :3] @ correction
            result[key] = pose
    result['metadata/grasp_frame'] = 'piper_tcp'
    return result


def orient_tcp_x_down(poses, entry):
    """Choose the finger assignment in the Level02 resting frame, independent of world yaw."""
    rest = Rotation.from_quat(entry['orientation']).as_matrix()
    result = poses.copy()
    up = (rest @ poses[:, :3, :3])[:, 2, 0] > 0
    # A local half-turn preserves the approach, contact line and handedness.
    result[up, :3, :2] *= -1
    return result, up


def oblique_mask(tilt_deg):
    """Angle between the world-down vector and the TCP approach at belt reset."""
    lo, hi = OBLIQUE_BOUNDS
    return (tilt_deg >= lo) & (tilt_deg <= hi)


def _mesh(name, entry):
    urdf = DATA / entry.get('urdf', f'obj_set/{name}/model.urdf')
    link = ET.parse(urdf).find('link')

    def get(kind):
        part = link.find(kind)
        mesh = part.find('geometry/mesh')
        path = urdf.parent / mesh.get('filename')
        tri = triangles(path) * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
        origin = part.find('origin')
        if origin is not None:
            xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
            angles = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
            tri = tri @ Rotation.from_euler('xyz', angles).as_matrix().T + xyz
        return tri

    visual, collision = get('visual'), get('collision')
    # A few objects use a smaller collision model than the textured surface.
    # Fit only when the mismatch exceeds mesh simplification noise.
    ratio = np.ptp(collision, axis=(0, 1)) / np.ptp(visual, axis=(0, 1))
    if abs(np.median(ratio) - 1) > 0.05:
        visual = (visual - visual.min((0, 1))) * ratio + collision.min((0, 1))
    return visual, collision


def _surface(tri, n, rng):
    v = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(v, axis=1)
    idx = rng.choice(len(tri), n, p=area / area.sum())
    u, w = np.sort(rng.random((2, n)), axis=0)
    p = np.einsum('ijk,ij->ik', tri[idx], np.stack((u, w - u, 1 - w), axis=1))
    return p, v[idx] / area[idx, None]


def _contacts(tri, rng):
    p, normal = _surface(tri, 23000, rng)
    # Sample inward normal rays, with extra short intervals for walls and rims.
    depths = np.r_[0.001, 0.002, 0.003, 0.0045, 0.006, 0.008, np.arange(0.01, 0.098, 0.004)]
    tree = cKDTree(p)
    _, j = tree.query(p[:, None] - depths[None, :, None] * normal[:, None], distance_upper_bound=0.003)
    i, k = np.where(j < len(p))
    j = j[i, k]
    i, j = np.unique(np.sort(np.column_stack((i, j)), axis=1), axis=0).T
    line = p[j] - p[i]
    width = np.linalg.norm(line, axis=1)
    axis = line / np.maximum(width[:, None], 1.0e-9)
    quality = np.minimum((-axis * normal[i]).sum(1), (axis * normal[j]).sum(1))
    valid = (quality > 0.77) & (width > 0.001) & (width < OPEN - 0.004) & (abs(axis[:, 2]) < 0.8)
    if not valid.any():
        raise ValueError("No feasible antipodal contacts on this mesh")
    return ((p[i] + p[j]) / 2)[valid], axis[valid], width[valid], quality[valid]


def _sweep_mask(points, dim):
    # In each 1 mm column, store both boundaries of the convex hull. Translating
    # it along dim continuously sweeps a single interval in that column.
    other = [k for k in range(3) if k != dim]
    index = np.rint(points[:, other] / GRID).astype(int)
    a, b = index.min(0), index.max(0)
    grid = np.mgrid[a[0] : b[0] + 1, a[1] : b[1] + 1] * GRID
    lo, hi = np.full(grid.shape[1:], -np.inf), np.full(grid.shape[1:], np.inf)
    for plane in ConvexHull(points).equations:
        offset = 0.00035 - plane[3] - grid[0] * plane[other[0]] - grid[1] * plane[other[1]]
        if abs(plane[dim]) < 1.0e-7:
            hi[offset < 0] = -np.inf
        elif plane[dim] < 0:
            lo = np.maximum(lo, offset / plane[dim])
        else:
            hi = np.minimum(hi, offset / plane[dim])

    def hit(x, y, z, start, stop, contact_width=None):
        values = (x, y, z)
        u, v = (np.rint(values[k] / GRID).astype(np.int32) - s for k, s in zip(other, a))
        i, j = np.where((u >= 0) & (u < lo.shape[0]) & (v >= 0) & (v < lo.shape[1]))
        rows, cols = u[i, j], v[i, j]
        bottom, top = lo[rows, cols], hi[rows, cols]
        coord = values[dim][i, j]
        inside = (
            (bottom <= top)
            & (coord >= bottom + (start[i] if np.ndim(start) else start))
            & (coord <= top + (stop[i] if np.ndim(stop) else stop))
        )
        if contact_width is not None:
            # A curved wall or the edge of a flat pad can touch before the
            # sampled centerline. Exempt only points on the pad within 9 mm
            # of the expected contact along the closing direction.
            on_pad = (z[i, j] >= 0.005) & (abs(y[i, j]) <= 0.016)
            inside &= ~(on_pad & (abs(coord) <= contact_width[i] / 2 + 0.009))
        return np.bincount(i[inside], minlength=len(x))

    return hit


@lru_cache(maxsize=1)
def _piper():
    c = np.array(load_d1_piper_spec().grasp_rotation_correction)
    gripper = gripper_meshes(DATA / 'd1_piper_l/d1_piper_l.xml')
    out = []
    for part in gripper:
        # MJCF's visual and collision STLs for both fingers and palm coincide.
        p = np.frombuffer(base64.b64decode(part['p']), '<f4').reshape(-1, 3) @ c.T
        p = p[ConvexHull(p).vertices]
        axis = np.array(part['axis']) @ c.T
        assert np.linalg.norm(axis[1:]) < 1.0e-6
        opened = p + OPEN * axis
        out.append((p, opened, axis[0], _sweep_mask(opened, 2), _sweep_mask(p, 0) if axis[0] else None))
    return out


def _clearance(R, position):
    # The lowest vertex over both linear sweeps occurs at an endpoint.
    clearance = np.full(len(R), np.inf)
    for p, opened, _, _, _ in _piper():
        for v in (p, opened):
            clearance = np.minimum(clearance, (R[:, 2] @ v.T).min(1))
    return clearance + position[:, 2]


def _intersections(cloud, positions, rotations, widths):
    counts = []
    for idx in np.array_split(np.arange(len(positions)), (len(positions) + 39) // 40):
        r = rotations[idx]
        q = cloud @ r - (positions[idx, None, :] @ r)
        x, y, z = np.moveaxis(q, -1, 0)
        hits = np.zeros((len(idx), 2), dtype=int)
        for _, _, axis, approach, closure in _piper():
            hits[:, 0] += approach(x, y, z, -STANDOFF, 0.0)
            if closure:
                gap = widths[idx]
                hits[:, 1] += closure(
                    x,
                    y,
                    z,
                    np.minimum(axis * gap, axis * OPEN),
                    np.maximum(axis * gap, axis * OPEN),
                    gap,
                )
        counts.append(hits)
    return np.concatenate(counts)


def _score(center, root, R, quality, depth, width):
    # Heuristic ranking only. Prefer opposing surfaces near the object origin,
    # top-down approaches, level fingers and contacts near the pad center.
    return (
        quality
        - 1.7 * np.linalg.norm(center - root, axis=1)
        - 0.15 * R[:, 2, 2]
        - 0.10 * abs(R[:, 2, 0])
        - 3 * abs(depth - 0.023)
        - 0.28 * (width < 0.006)
    )


def generate(name, entry, seed=44, *, oblique=False):
    """Rank object-frame poses using a resolved Level02 shape asset entry.

    Return the collision-free subset first, followed by rejected candidates
    for diagnostics. Always apply collision_free before execution. The pad
    contact midpoint in object coordinates is p_tcp + pad_depth * R[:, 2].
    """
    rng = np.random.default_rng(seed)
    entry = conveyor_objects({name: entry})[name]
    root = np.array([0.0, 0.0, entry['height']])
    rot = Rotation.from_quat(entry['orientation']).as_matrix()
    visual, collision = _mesh(name, entry)
    visual, collision = visual @ rot.T + root, collision @ rot.T + root
    center, jaw, width, quality = _contacts(visual, rng)
    # Project world down onto the plane normal to the closing axis.
    side = np.cross(jaw, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    down = np.cross(jaw, side)
    # Rotate about the closing axis without turning in through the table.
    options = []
    angles = (0.0, -25.0, 25.0, -55.0, 55.0, -80.0, 80.0)
    if oblique:
        # Sample BOTH ways around the contact line. Recompute the TCP
        # from each pad contact instead of twisting a finished TCP in place.
        angles = tuple(sign * a for a in (32., 38., 46., 56., 66.) for sign in (-1, 1))
    for angle in angles:
        theta = np.deg2rad(angle)
        approach = down * np.cos(theta) + side * np.sin(theta)
        R = np.stack((jaw, np.cross(approach, jaw), approach), axis=2)
        # TCP is 42.5 mm behind the fingertip. Target contacts along the pads,
        # rather than moving the TCP origin itself to the surface contact.
        depth = rng.uniform(0.014, 0.040, len(R))
        position = center - approach * depth[:, None]
        clearance = _clearance(R, position)
        score = _score(center, root, R, quality, depth, width)
        rank = score + rng.uniform(0, 0.55, len(score)) - 100 * np.maximum(0.002 - clearance, 0)
        if oblique:
            rank -= 0.15 * np.abs(R[:, 2, 2] + np.sqrt(0.5))
        take = np.argsort(-rank)[: (1150 if angle == 0 else 340)]
        options.append(
            (
                position[take],
                R[take],
                width[take],
                score[take],
                clearance[take],
                depth[take],
                quality[take],
            )
        )
    position, R, width, score, clearance, depth, quality = map(np.concatenate, zip(*options))
    cloud, _ = _surface(collision, 5400, rng)
    hits = _intersections(cloud, position, R, width)
    # Around a narrow handle or rim, angular clearance can be much smaller
    # than 25 degrees. Refine the least obstructed contact pairs and recheck.
    if np.sum((hits.sum(1) == 0) & (clearance > 0.001)) < 100:
        order = np.lexsort((-score, hits.sum(1), clearance <= 0.001))
        idx = np.repeat(order[:96], 32)
        pair = position[idx] + R[idx, :, 2] * depth[idx, None]
        angle = rng.uniform(-0.24, 0.24, len(idx))
        r = Rotation.from_rotvec(R[idx, :, 0] * angle[:, None]).as_matrix() @ R[idx]
        idx, pair, r = (a[r[:, 2, 2] < 0] for a in (idx, pair, r))
        d = rng.uniform(0.028, 0.041, len(idx))
        p = pair - r[:, :, 2] * d[:, None]
        hits = np.concatenate((hits, _intersections(cloud, p, r, width[idx])))
        score = np.r_[score, _score(pair, root, r, quality[idx], d, width[idx])]
        clearance = np.r_[clearance, _clearance(r, p)]
        R, position = np.concatenate((R, r)), np.concatenate((position, p))
        width, depth = np.r_[width, width[idx]], np.r_[depth, d]
    free = (hits.sum(1) == 0) & (clearance > 0.001)
    if oblique:
        # The contact line may itself be inclined. Test the final approach
        # axis after local refinement, before truncating the shortlist.
        tilt = np.degrees(np.arccos(np.clip(-R[:, 2, 2], -1., 1.)))
        free &= oblique_mask(tilt)
        score -= .005 * abs(tilt - 46.)
    score -= (
        np.log1p(hits[:, 0]) * 0.16 + np.log1p(hits[:, 1]) * 0.09 + 100 * np.maximum(0.001 - clearance, 0)
    )
    transforms = np.tile(np.eye(4), (len(position), 1, 1))
    transforms[:, :3, :3] = rot.T @ R
    transforms[:, :3, 3] = (position - root) @ rot
    # Retain rejected samples for diagnostics if fewer than 1100 are feasible.
    order = np.lexsort((-score, ~free))[:1100]
    return dict(
        poses=transforms[order].astype(np.float32),
        width=width[order].astype(np.float32),
        score=score[order].astype(np.float32),
        collision_free=free[order],
        table_clearance=clearance[order].astype(np.float32),
        tilt_deg=np.rad2deg(np.arccos(-R[order, 2, 2])).astype(np.float32),
        pad_depth=depth[order].astype(np.float32),
        approach_hits=hits[order, 0],
        closure_hits=hits[order, 1],
    )


def refine(name, entry, row, seed):
    """Revisit successful contact pairs, rotating around the jaw and varying insertion."""
    rng = np.random.default_rng(seed)
    stable = np.flatnonzero(row['success'].all(1))
    if len(stable) < 4:
        stable = np.flatnonzero(row['success'][:, 0])
    if not len(stable):
        raise ValueError(f'No successful contact for {name} to refine')
    idx = rng.choice(stable, 2400)
    root = np.array([0.0, 0.0, entry['height']])
    rot = Rotation.from_quat(entry['orientation']).as_matrix()
    tcp = row['poses'][idx]
    R = rot @ tcp[:, :3, :3]
    center = tcp[:, :3, 3] @ rot.T + root + R[:, :, 2] * row['pad_depth'][idx, None]
    angle = rng.uniform(-0.30, 0.30, len(idx))
    R = Rotation.from_rotvec(R[:, :, 0] * angle[:, None]).as_matrix() @ R
    if name == 'can':
        # This round can is centred by its URDF. A few successful chords
        # otherwise leave entire azimuths uncovered. Recheck the rotated
        # contacts against the actual mesh and simulator like all proposals.
        spin = Rotation.from_euler('z', rng.uniform(-np.pi, np.pi, len(idx))).as_matrix()
        center = np.einsum('nij,nj->ni', spin, center - root) + root
        R = spin @ R
    depth = rng.uniform(
        np.maximum(0.014, row['pad_depth'][idx] - 0.012), np.minimum(0.041, row['pad_depth'][idx] + 0.012)
    )
    position = center - R[:, :, 2] * depth[:, None]
    width = row['width'][idx]
    _, collision = _mesh(name, entry)
    cloud, _ = _surface(collision @ rot.T + root, 7200, rng)
    score = row['score'][idx] - abs(angle) * 0.1 - 3 * abs(depth - row['pad_depth'][idx])
    return _screen(position, R, depth, width, cloud, score, rot, root)


def _screen(position, R, depth, width, cloud, score, rot, root):
    clearance = _clearance(R, position)
    hits = _intersections(cloud, position, R, width)
    free = (hits.sum(1) == 0) & (clearance > 0.001) & (R[:, 2, 2] < 0)
    transforms = np.tile(np.eye(4), (len(position), 1, 1))
    transforms[:, :3, :3] = rot.T @ R
    transforms[:, :3, 3] = (position - root) @ rot
    return dict(
        poses=transforms.astype(np.float32),
        width=width,
        score=score.astype(np.float32),
        collision_free=free,
        table_clearance=clearance.astype(np.float32),
        tilt_deg=np.rad2deg(np.arccos(-R[:, 2, 2])).astype(np.float32),
        pad_depth=depth.astype(np.float32),
        approach_hits=hits[:, 0],
        closure_hits=hits[:, 1],
    )


def upper_edge(name, entry, seed):
    """Add steep approaches to protrusions when side grasps leave yaw gaps."""
    visual, collision = _mesh(name, entry)
    rot = Rotation.from_quat(entry['orientation']).as_matrix()
    root = np.array([0.0, 0.0, entry['height']])
    rng = np.random.default_rng(seed)
    center, jaw, width, quality = _contacts(visual @ rot.T + root, rng)
    radius = np.linalg.norm(center[:, :2], axis=1)
    # Pair across a handle/spout near the top, not radially across the vessel.
    candidates = np.flatnonzero(
        (radius > 0.74 * radius.max())
        & (abs((jaw[:, :2] * center[:, :2]).sum(1)) < 0.7 * radius)
        & (width > 0.008)
        & (center[:, 2] > root[2] * 1.63)
    )
    if not len(candidates):
        return None
    idx = rng.choice(candidates, 14400)
    center, jaw, width, quality = (z[idx] for z in (center, jaw, width, quality))
    side = np.cross(jaw, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    angle = rng.uniform(-0.75, 0.75, len(idx))
    approach = np.cross(jaw, side) * np.cos(angle[:, None]) + side * np.sin(angle[:, None])
    R = np.stack([jaw, np.cross(approach, jaw), approach], axis=2)
    depth = rng.uniform(0.010, 0.041, len(idx))
    position = center - approach * depth[:, None]
    cloud, _ = _surface(collision @ rot.T + root, 6000, rng)
    score = _score(center, root, R, quality, depth, width)
    return _screen(position, R, depth, width, cloud, score, rot, root)
