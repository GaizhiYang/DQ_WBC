"""Build the 45-object Level02 oblique bank in Piper TCP coordinates."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_piper_bank import (
    BANK,
    CONFIG45,
    COUNT,
    TRAIN_TRIALS,
    compare,
    conveyor_objects,
    generate,
    layouts,
    load_cfg,
    load_d1_piper_spec,
    package,
    refine,
    save,
    screen_lift,
    select,
    shortlist,
    simulate,
)
import numpy as np
from scipy.spatial.transform import Rotation
from tools import piper_mesh as pm
from utils.grasp_candidates import grasp_frame

REFERENCE = BANK / 'inputs_v2_45.npz'
DRILL = 'power_drill'
DRILL_LIFT = 0.19


def combine(rows):
    return {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}


def final_lift(name):
    return DRILL_LIFT if name == DRILL else screen_lift(name)


def xdown_bank(source, objects):
    """Keep the chosen contact lines. Check the directed TCPs without using the old flip/physics labels."""
    if grasp_frame(source) != 'piper_tcp':
        raise ValueError('Orient the Piper TCP, not the sampler frame')
    bank = {key: source[key] for key in ('metadata/seed', 'metadata/tilt_bounds_deg', 'metadata/source_sha256')
            if key in source}
    bank['metadata/grasp_frame'] = 'piper_tcp'
    bank['metadata/tcp_x_down'] = True
    bank['metadata/width_source'] = 'source_bank_hold'
    stats = {}
    for name, entry in objects.items():
        down, changed = pm.orient_tcp_x_down(source['grasp/' + name], entry)
        world = Rotation.from_quat(entry['orientation']).as_matrix() @ down[:, :3, :3]
        tilt = np.rad2deg(np.arccos(np.clip(-world[:, 2, 2], -1, 1)))
        if len(down) != COUNT or (world[:, 2, 0] > 0).any() or not pm.oblique_mask(tilt).all():
            raise ValueError(f'{name}: invalid directed oblique poses')
        angle = np.rad2deg(np.arcsin(np.clip(world[:, 2, 0], -1, 1)))
        up = down.copy()
        up[:, :3, :2] *= -1
        # Matched comparison: 3 distances x 8 yaws, 6 cm approach and 12 cm lift.
        paired = layouts(np.concatenate((down, up)), entry, directed_tcp=True)
        down_ok, up_ok = np.split(paired['reachable'], 2)
        # Separately find one feasible fixture per candidate at the object's screening lift.
        lift = final_lift(name)
        fit = {k: paired[k][:COUNT].copy() for k in ('valid', 'initial')}
        if lift != 0.12:
            fit = layouts(down, entry, lift=lift, directed_tcp=True)
        missing = ~fit['valid']
        if missing.any():
            extra = layouts(down[missing], entry, lift=lift, directed_tcp=True,
                            distances=(0.35, 0.42, 0.51, 0.55, 0.60), yaw_steps=72)
            if not extra['valid'].all():
                raise ValueError(f"{name}: fixed X-down IK failed at {np.flatnonzero(missing)[~extra['valid']]}")
            fit['initial'][missing] = extra['initial']
        for prefix in ('feature/', 'width/'):
            bank[prefix + name] = source[prefix + name]
        bank['grasp/' + name] = down
        bank['ik/initial/' + name] = fit['initial']
        bank['ik/down/' + name] = down_ok
        bank['ik/up/' + name] = up_ok
        stats[name] = dict(object=name, count=len(down), changed=changed.sum(),
                           x_min_deg=angle.min(), x_max_deg=angle.max(), lift_m=lift,
                           expanded_search=missing.sum(), paired_trials=down_ok.size,
                           down_ik=down_ok.sum(), up_ik=up_ok.sum(),
                           down_layouts=down_ok.any(0).sum(), up_layouts=up_ok.any(0).sum())
    return bank, stats


def assemble(objects, rows, seed, friction):
    chosen, stats = {}, {}
    correction = np.array(load_d1_piper_spec().grasp_rotation_correction)
    for name, entry in objects.items():
        row = rows[name]
        chosen[name] = pick = select(name, row)
        world = Rotation.from_quat(entry['orientation']).as_matrix()
        tcp = world @ pick['poses'][:, :3, :3] @ correction
        tilt = np.rad2deg(np.arccos(np.clip(-tcp[:, 2, 2], -1, 1)))
        if not pm.oblique_mask(tilt).all() or not pick['collision_free'].all():
            raise ValueError(f'{name}: invalid final approach')
        np.testing.assert_allclose(tilt, pick['tilt_deg'], atol=1e-4)
        stats[name] = dict(
            object=name,
            screen_lift_m=final_lift(name),
            tested=len(row['poses']),
            pass3=row['success'].all(1).sum(),
            selected=len(tilt),
            tilt_min_deg=tilt.min(),
            tilt_median_deg=np.median(tilt),
            tilt_max_deg=tilt.max(),
            min_hold_m=pick['hold'].min(),
            min_contact=pick['contact'].min(),
            layouts=pick['reachable'].any(0).sum(),
        )
    bank = package(chosen)
    bank['metadata/seed'] = seed
    bank['metadata/robot_friction'] = friction
    bank['metadata/tilt_bounds_deg'] = np.array(pm.OBLIQUE_BOUNDS)
    bank['metadata/reference_sha256'] = hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    return bank, stats


def tune(name, entry, r, seed, ids, ang, ins, pos, yaw, *, oblique=True):
    """Perturb the orientation around a pad contact, then redo the swept collision test."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(ids, 4800)
    root = np.array([0.0, 0.0, entry['height']])
    rot = Rotation.from_quat(entry['orientation']).as_matrix()
    orig = r['poses'][idx]
    R = rot @ orig[:, :3, :3]
    center = orig[:, :3, 3] @ rot.T + root + R[:, :, 2] * r['pad_depth'][idx, None]
    R = R @ Rotation.from_rotvec(rng.uniform(-1, 1, (len(idx), 3)) * [ang, yaw, yaw]).as_matrix()
    center += rng.uniform(-pos, pos, center.shape)
    width = r['width'][idx]
    depth = np.clip(r['pad_depth'][idx] + rng.uniform(-ins, ins, len(idx)), 0.014, 0.041)
    position = center - depth[:, None] * R[:, :, 2]
    _, collision = pm._mesh(name, entry)
    cloud, _ = pm._surface(collision @ rot.T + root, 8400, rng)
    score = r['score'][idx] - 3 * abs(depth - r['pad_depth'][idx])
    m = pm._screen(position, R, depth, width, cloud, score, rot, root)
    if oblique:
        m["collision_free"] &= pm.oblique_mask(m["tilt_deg"])
    return m


def fixture(cfg, objects, rows, slots, device):
    """Limit the number of simultaneous assets on small GPUs."""
    simulate(cfg, {n: objects[n] for n in rows}, list(rows.values()), slots, TRAIN_TRIALS, device)


def drill_candidates(cfg, objects, probe, seed, device):
    # The lying drill pivots about the handle. Find its contact patches from
    # the short trial, then require the full hold test with a longer lift.
    support = (probe['contact'].min(1) > 0.60) & (probe['hold'].min(1) > 0.035)
    ids = np.flatnonzero(support)
    if not len(ids):
        raise ValueError('No supported drill handles to refine')
    entry = objects[DRILL]
    result = []
    for i in range(6):
        if i and probe['success'].all(1).any():
            ids = np.flatnonzero(probe['success'].all(1))
            scale = (0.065, 0.003, 0.0015, 0.042)
        else:
            scale = (0.15, 0.008, 0.002, 0.08)
        m = tune(DRILL, entry, probe, seed + 3 + i, ids, *scale)
        r, _ = shortlist(m, entry, 1400, DRILL_LIFT, offset=np.deg2rad(20))
        fixture(cfg, objects, {DRILL: r}, len(r['q']), device)
        result.append(r)
        if r['success'].all(1).any():
            probe = r
        if i >= 2 and sum(v['success'].all(1).sum() for v in result) >= COUNT:
            break
    return combine(result)


def build(cfg, objects, seed, device):
    rows = {}
    for name, entry in objects.items():
        m = generate(name, entry, seed, oblique=True)
        rows[name], _ = shortlist(m, entry, 160, screen_lift(name))
        print(name, len(rows[name]['poses']), 'initial candidates', flush=True)
    for first, last in [(0, 13), (13, 26), (26, 45)]:
        fixture(cfg, objects, dict(list(rows.items())[first:last]), 80, device)
    extra = {}
    for name, row in rows.items():
        if name == DRILL or row['success'].all(1).sum() >= COUNT:
            continue
        if row['success'][:, 0].any():
            mesh = refine(name, objects[name], row, seed + 1)
            mesh['collision_free'] &= pm.oblique_mask(mesh['tilt_deg'])
            extra[name], _ = shortlist(mesh, objects[name], 320, screen_lift(name))
    for i in range(0, len(extra), 4):
        fixture(cfg, objects, dict(list(extra.items())[i : i + 4]), 320, device)
    for name, r in extra.items():
        rows[name] = combine([rows[name], r])
    for name, entry in objects.items():
        if name == DRILL:
            rows[name] = drill_candidates(cfg, objects, rows[name], seed, device)
            continue
        for i in range(3):
            r = rows[name]
            if r['success'].all(1).sum() >= COUNT:
                break
            ids = np.flatnonzero(r['success'].all(1))
            if not len(ids):
                ids = np.flatnonzero(r['success'].any(1))
            if not len(ids):
                raise ValueError(f'{name}: no successful contact for refinement')
            m = tune(name, entry, r, seed + 2 + i, ids, 0.12, 0.004, 0.0015, 0.065)
            add, _ = shortlist(m, entry, 640, screen_lift(name))
            fixture(cfg, objects, {name: add}, 640, device)
            rows[name] = combine([r, add])
    return assemble(objects, rows, seed, np.mean(cfg['env']['robotFrictionRange']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    mode = parser.add_mutually_exclusive_group()
    parser.add_argument('--from-bank', type=Path, help='Reuse a screened V3 NPZ and its CSV without resampling.')
    mode.add_argument('--free-x', action='store_true', help='Export the original TCP bank with either X direction.')
    mode.add_argument('--legacy-frame', action='store_true', help='Keep the original X-jaw convention.')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', default=44, type=int)
    args = parser.parse_args()
    suffix = '' if args.legacy_frame else '_tcp' if args.free_x else '_xdown'
    out = args.output or BANK / f'inputs_v3_45{suffix}.npz'
    if args.from_bank and args.legacy_frame:
        parser.error('--legacy-frame is only available for a fresh mesh build')
    if out.suffix != '.npz' or out.exists() or out.with_suffix('.csv').exists():
        parser.error('Choose a new --output .npz path. The adjacent CSV must also be new.')
    cfg = load_cfg(str(CONFIG45))
    objects = conveyor_objects(cfg['env']['asset']['asset_multi'])
    if args.from_bank:
        with np.load(args.from_bank, allow_pickle=False) as src:
            bank = dict(src)
        with args.from_bank.with_suffix('.csv').open(newline='') as src:
            stats = {r['object']: r for r in csv.DictReader(src)}
        if list(stats) != list(objects) or {k[6:] for k in bank if k.startswith('grasp/')} != set(objects):
            parser.error('Expected a complete 45-object Level02 bank and matching report')
        np.testing.assert_array_equal(bank['metadata/tilt_bounds_deg'], pm.OBLIQUE_BOUNDS)
        for name in objects:
            if not bank['screen/success/' + name].all() or not pm.oblique_mask(bank['screen/tilt_deg/' + name]).all():
                parser.error(f'{name}: expected screened oblique poses')
        bank['metadata/source_sha256'] = hashlib.sha256(args.from_bank.read_bytes()).hexdigest()
    else:
        if len(objects) != 45 or not REFERENCE.is_file():
            parser.error('Expected 45 assets and inputs_v2_45.npz for the matched comparison.')
        bank, stats = build(cfg, objects, args.seed, args.device)
        if args.legacy_frame or args.free_x:
            # The V2 comparison allows finger swaps. It only describes undirected grasps.
            order = [k for k in objects if k != DRILL] + [DRILL]
            for i in range(0, len(order), 11):
                group = {k: objects[k] for k in order[i : i + 11]}
                compare(cfg, group, bank, stats, args.device, fixed=True, reference=REFERENCE, tags=('v2', 'v3'))
    if not args.legacy_frame:
        if grasp_frame(bank) != 'piper_tcp':
            bank = pm.as_piper_tcp_bank(bank)
        if not args.free_x:
            bank, stats = xdown_bank(bank, objects)
    save(bank, stats, out)


if __name__ == '__main__':
    main()
