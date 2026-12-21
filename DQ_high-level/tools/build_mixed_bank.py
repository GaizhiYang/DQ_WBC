"""Build the Level02 V4 mixed bank. All IK and trials use the stored finger order."""
import argparse
import hashlib
import multiprocessing
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_piper_bank import (BANK, CONFIG45, COUNT, TRAIN_TRIALS, conveyor_objects,
                                    diverse, layouts, load_cfg, load_d1_piper_spec, package, save, simulate, take)
from tools.build_oblique_bank import final_lift, combine, tune
from tools import piper_mesh as pm
from tools.piper_mixed import choose, coverage
from utils.grasp_candidates import grasp_frame
import numpy as np
from scipy.spatial.transform import Rotation

SOURCES = (BANK / 'inputs_v2_45.npz', BANK / 'inputs_v3_45_xdown.npz')
OUTPUT = BANK / 'inputs_v4_45.npz'
SPEC = load_d1_piper_spec()
LOWER, UPPER = [np.array(v[16:22]) for v in (SPEC.lower, SPEC.upper)]


def candidates(objects):
    with np.load(SOURCES[0], allow_pickle=False) as a, np.load(SOURCES[1], allow_pickle=False) as b:
        v2 = pm.as_piper_tcp_bank(dict(a))
        if grasp_frame(b) != 'piper_tcp' or b['metadata/tcp_x_down'].item() is not True:
            raise ValueError('Expected V3 XDown in the Piper frame')
        result = {}
        for name, entry in objects.items():
            np.testing.assert_array_equal(a['feature/' + name], b['feature/' + name])
            x, _ = pm.orient_tcp_x_down(v2['grasp/' + name], entry)
            y = b['grasp/' + name]
            result[name] = np.concatenate((x, y))
    return result


def plan(name, entry, poses, *, offset=0., yaw_steps=16, distances=(.35, .42, .48, .54, .59)):
    """Find a fixture with the same arm branch and at least five degrees of clearance."""
    row = layouts(poses, entry, offset=offset, lift=final_lift(name), directed_tcp=True,
                  yaw_steps=yaw_steps, distances=distances)
    assert not row['flip'].any()
    margin = np.degrees(np.minimum(row['q'] - LOWER, UPPER - row['q'])).min((1, 2))
    row['valid'] &= margin >= 5.
    row['margin_deg'] = margin
    row['poses'] = poses
    del row['reachable']
    return row


def try_group(cfg, objects, rows, device):
    """Never feed infeasible paths to PhysX. Padding belongs only to extra, discarded lanes."""
    feasible = {n: take(r, r['valid']) for n, r in rows.items() if r['valid'].any()}
    if not feasible:
        return
    slots = min(max(len(r['q']) for r in feasible.values()), 1200 // len(feasible))
    simulate(cfg, {n: objects[n] for n in feasible}, list(feasible.values()), slots, TRAIN_TRIALS, device)
    for name, r in feasible.items():
        row = rows[name]
        for key in r.keys() - row.keys():
            row[key] = np.zeros((len(row['q']), *r[key].shape[1:]), dtype=r[key].dtype)
            row[key][row['valid']] = r[key]


def initial_trials(cfg, objects, pools, device, work):
    rows = {}
    for start in range(0, len(objects), 15):
        part = list(objects)[start:start+15]
        batch = {name: plan(name, objects[name], pools[name]) for name in part}
        try_group(cfg, objects, batch, device)
        for name, row in batch.items():
            if 'success' not in row:
                raise ValueError(f'{name}: no valid fixture')
            ok = row['success'].all(1)
            print(name, 'IK', row['valid'].sum(), 'passed', ok.sum(), ok[:30].sum(), ok[30:].sum(), flush=True)
            if work:
                np.savez(work / f'initial_{name}.npz', **row)
        rows.update(batch)
    return rows


def alternatives(name, entry, row):
    """Retest failed source IDs at different distances and azimuths, still with fixed fingers."""
    ids = np.flatnonzero(~row['success'].all(1))
    attempts = []
    for i, dist in enumerate((.36, .40, .44, .47, .50, .52, .55, .57)):
        trial = plan(name, entry, row['poses'][ids], offset=(i + 1) * np.pi / 72,
                     yaw_steps=12, distances=(dist,))
        trial['id'] = ids
        attempts.append(trial)
    return combine(attempts)


def run_retry(cfg, objects, rows, device):
    trials = {n: alternatives(n, objects[n], r) for n, r in rows.items() if not r["success"].all()}
    try_group(cfg, objects, trials, device)
    for name, trial in trials.items():
        if 'success' not in trial:
            continue
        row = rows[name]
        for i in np.unique(trial['id']):
            valid = np.flatnonzero((trial['id'] == i) & trial['success'].all(1))
            if len(valid):
                best = valid[trial['margin_deg'][valid].argmax()]
                for key in row:
                    row[key][i] = trial[key][best]
        print(name, 'after retry', row['success'].all(1).sum(), flush=True)
    return rows


def supplemental(name, entry, seed):
    """Generate fresh contact pairs and test for collisions before converting the jaw frame."""
    mesh = pm.generate(name, entry, seed)
    return mesh_plan(name, entry, shortlist(mesh, 560))


def shortlist(mesh, limit):
    free = take(mesh, mesh['collision_free'])
    ids = diverse(free['poses'], free['score'], limit, .55)
    return take(free, ids)


def mesh_plan(name, entry, mesh):
    key = 'grasp/' + name
    poses = pm.as_piper_tcp_bank({key: mesh['poses']})[key]
    poses, _ = pm.orient_tcp_x_down(poses, entry)
    return plan(name, entry, poses)


def drill_samples(entry, seed):
    """Resample around both the handle and body, without losing steep approaches."""
    name = 'power_drill'
    with np.load(SOURCES[0]) as a, np.load(SOURCES[1]) as b:
        v3 = b['grasp/' + name].copy()
        v3[:, :3, :3] = v3[:, :3, :3] @ np.array(SPEC.grasp_rotation_correction).T
        raw = np.concatenate((a['grasp/' + name], v3))
        width = np.concatenate((a['width/' + name], b['width/' + name]))
    probe = dict(poses=raw, width=width, pad_depth=np.repeat([.033, .028], COUNT), score=np.ones(60))
    mesh = tune(name, entry, probe, seed, np.arange(60), .20, .007, .004, .09, oblique=False)
    return mesh_plan(name, entry, shortlist(mesh, 960))


def side_samples(name, entry, seed, work, refine):
    """Probe more sides of the pitcher and book holder, then refine promising new contacts."""
    sample = pm.upper_edge if name == 'pitcher' else pm.generate
    raw = shortlist(sample(name, entry, seed + 4), 480)
    if refine:
        original = read(work, 'retry' if name in RETRY else 'initial', name)
        _, _, count = choose(entry, original)
        probe = read(work, 'edge', name)
        gain = coverage(entry, probe['poses'])[count == 0].any(0)
        # A single pass only qualifies the contact as a seed, never as an exported grasp.
        ids = np.flatnonzero(probe['success'].any(1) & gain)
        if not len(ids):
            return None
        raw = shortlist(tune(name, entry, raw, seed + 5, ids, .22, .009, .005, .11, oblique=False), 600)
    return mesh_plan(name, entry, raw)


# These objects have too few well separated physical passes at the first placement.
RETRY = ('power_drill', 'conditioner', 'repellent', 'book_holder_3', 'square_plate_1')
MESH = ('power_drill', 'repellent')
SIDES = ('pitcher', 'book_holder_3')


def worker(job, work, seed, device):
    """Give each group a fresh PhysX context. Never consume output from a failed group."""
    cfg = load_cfg(str(CONFIG45))
    objects = conveyor_objects(cfg['env']['asset']['asset_multi'])
    if isinstance(job, tuple):
        group = dict(list(objects.items())[slice(*job)])
        initial_trials(cfg, group, candidates(group), device, work)
        return
    if job == 'retry':
        rows = {n: read(work, 'initial', n) for n in RETRY}
        run_retry(cfg, objects, rows, device)
    else:
        if job == 'mesh':
            rows = {n: supplemental(n, objects[n], seed) for n in MESH}
        elif job in ('edge', 'refine'):
            rows = {}
            for name in SIDES:
                row = side_samples(name, objects[name], seed, work, job == 'refine')
                if row is not None:
                    rows[name] = row
        elif job == 'local':
            rows = {'power_drill': drill_samples(objects['power_drill'], seed + 1)}
        else:
            raise ValueError(job)
        try_group(cfg, objects, rows, device)
    for name, row in rows.items():
        print(job, name, 'tested', row['valid'].sum(), 'passed', row['success'].all(1).sum(), flush=True)
        np.savez(work / f'{job}_{name}.npz', **row)


def read(work, stage, name):
    with np.load(work / f'{stage}_{name}.npz', allow_pickle=False) as f:
        return dict(f)


def assemble(work, seed):
    cfg = load_cfg(str(CONFIG45))
    objects = conveyor_objects(cfg['env']['asset']['asset_multi'])
    original = candidates(objects)
    selected, stats, extra = {}, {}, {}
    for name, entry in objects.items():
        first = read(work, 'initial', name)
        source = read(work, 'retry', name) if name in RETRY else first
        np.testing.assert_array_equal(source['poses'], original[name])
        batches = [source]
        if name in MESH:
            batches.append(read(work, 'mesh', name))
        if name == 'power_drill':
            batches.append(read(work, 'local', name))
        if name in SIDES:
            batches.append(read(work, 'edge', name))
            if (work / f'refine_{name}.npz').exists():
                batches.append(read(work, 'refine', name))
        pool = combine(batches)
        ids, proposal, count = choose(entry, pool)
        if len(ids) != COUNT:
            raise ValueError(f'{name}: only {len(ids)} distinct, verified grasps. Resample before export.')
        pick = take(pool, ids)
        world = Rotation.from_quat(entry['orientation']).as_matrix() @ pick['poses'][:, :3, :3]
        if (world[:, 2, 0] > 1.e-6).any() or pick['flip'].any() or not pick['success'].all():
            raise ValueError(f'{name}: orientation or trial failure')
        if not np.isfinite(pick['margin_deg']).all() or pick['margin_deg'].min() < 5.:
            raise ValueError(f'{name}: joint clearance')
        tilt = np.degrees(np.arccos(np.clip(-world[:, 2, 2], -1, 1)))
        pick['tilt_deg'] = tilt
        selected[name] = pick
        version = np.where(ids < 30, 2, np.where(ids < 60, 3, 4))
        # Bank 4 indexes the new contact pool followed by any local refinements.
        extra['source/bank/' + name] = version
        extra['source/index/' + name] = np.where(ids < 60, ids % 30, ids - 60)
        extra['screen/lift_m/' + name] = final_lift(name)
        for k in ('q', 'margin_deg', 'drift', 'error', 'bad', 'hold_width'):
            extra[f'screen/{k}/{name}'] = pick[k]
        stats[name] = dict(
            object=name, initial_pass3=first['success'].all(1).sum(),
            original_pass3=source['success'].all(1).sum(),
            mesh_tested=pool['valid'][60:].sum(), mesh_pass3=pool['success'][60:].all(1).sum(),
            kept_fixed=len(np.intersect1d(ids, proposal)), selected=len(ids),
            from_v2=(version == 2).sum(), from_v3=(version == 3).sum(), from_mesh=(version == 4).sum(),
            top=(tilt <= 30.).sum(), screen_lift_m=final_lift(name),
            min_margin_deg=pick['margin_deg'].min(), min_hold_m=pick['hold'].min(),
            min_contact=pick['contact'].min(), design_zero=(count == 0).sum(), design_few=(count < 5).sum(),
        )
    bank = package(selected)
    bank.update(extra)
    bank['metadata/version'] = 'v4_mixed'
    bank['metadata/grasp_frame'] = 'piper_tcp'
    bank['metadata/tcp_x_down'] = True
    bank['metadata/seed'] = seed
    bank['metadata/robot_friction'] = np.mean(cfg['env']['robotFrictionRange'])
    bank['metadata/trials_dx_dy_yaw_deg'] = np.array(TRAIN_TRIALS)
    for i, src in enumerate(SOURCES, 2):
        bank[f'metadata/v{i}_sha256'] = hashlib.sha256(src.read_bytes()).hexdigest()
        with np.load(src) as data:
            for name in objects:
                np.testing.assert_array_equal(data['feature/' + name], bank['feature/' + name])
    return bank, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=44)
    args = parser.parse_args()
    if args.output.suffix != '.npz' or args.output.exists() or args.output.with_suffix('.csv').exists():
        parser.error('Choose a new --output path (.npz). Both the NPZ and CSV must be new.')
    ctx = multiprocessing.get_context('spawn')
    with tempfile.TemporaryDirectory(prefix='piper_mixed_') as tmp:
        work = Path(tmp)
        for job in ((0, 13), (13, 26), (26, 45), 'retry', 'mesh', 'local', 'edge', 'refine'):
            proc = ctx.Process(target=worker, args=(job, work, args.seed, args.device))
            proc.start()
            proc.join()
            if proc.exitcode:
                raise RuntimeError(f'Failed V4 screening batch {job} (exit {proc.exitcode})')
        bank, stats = assemble(work, args.seed)
        save(bank, stats, args.output)


if __name__ == '__main__':
    main()
