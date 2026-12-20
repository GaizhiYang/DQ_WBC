"""Build a Level02 Piper bank, or extend the shipped 26-object bank to 45."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.piper_bank_sim import Fixture, BASE_Z, TABLE_Z  # Isaac must precede torch
import numpy as np
from scipy.spatial.transform import Rotation

from tools.piper_bank_ik import solve_paths
from tools.piper_mesh import generate, refine, upper_edge
from utils.config import load_cfg
from utils.conveyor import conveyor_objects
from utils.d1_piper_robot import load_d1_piper_spec

BANK = ROOT / 'data/asset/d1_shapes'
V1 = BANK / 'inputs_v1.npz'
V2 = BANK / 'inputs_v2.npz'
CONFIG = ROOT / 'data/cfg/DQ_teacher_d1_piper_shapes26.yaml'
CONFIG45 = CONFIG.with_name('DQ_teacher_d1_piper_shapes.yaml')
COUNT = 30
PLATES = ('grey_plate', 'square_plate_1')
PLATE_LIFT = 0.20


def layouts(raw, entry, offset=0.0, fixed=False, lift=0.12, *, directed_tcp=False,
            distances=(0.42, 0.35, 0.51), yaw_steps=8):
    """Search fixture placements. Directed poses are already in TCP axes and cannot swap fingers."""
    n = len(raw)
    yaw = np.tile(np.arange(yaw_steps) * (2 * np.pi / yaw_steps) + offset, len(distances))
    rot = Rotation.from_euler('z', yaw) * Rotation.from_quat(entry['orientation'])
    xyz = np.zeros((len(yaw), 3))
    xyz[:, 0] = np.repeat(distances, yaw_steps)
    xyz[:, 2] = TABLE_Z - BASE_Z + entry['height'] + 0.002
    c = np.eye(3) if directed_tcp else np.array(load_d1_piper_spec().grasp_rotation_correction)
    tcp = np.broadcast_to(np.eye(4), (len(yaw), n, 4, 4)).copy()
    tcp[:, :, :3, :3] = rot.as_matrix()[:, None] @ raw[None, :, :3, :3] @ c
    tcp[:, :, :3, 3] = xyz[:, None] + np.einsum('kij,nj->kni', rot.as_matrix(), raw[:, :3, 3])
    sol = solve_paths(tcp.reshape(-1, 4, 4), lift=lift, allow_flip=not directed_tcp)
    q = sol['q'].reshape(-1, n, 3, 6)
    valid = (
        sol['valid'].reshape(-1, n)
        & (np.abs(q[:, :, 1] - q[:, :, 0]).max(2) < 0.59)
        & (np.abs(q[:, :, 2] - q[:, :, 1]).max(2) < 0.83)
    )
    if fixed:
        # Evaluate each yaw at the first distance without optimizing the layout.
        return dict(
            valid=valid[:yaw_steps].reshape(-1),
            q=q[:yaw_steps].reshape(-1, 3, 6),
            goal=tcp[:yaw_steps, :, :3, 3].reshape(-1, 3),
            initial=np.repeat(np.column_stack([xyz, rot.as_quat()])[:yaw_steps], n, axis=0),
        )
    best = np.where(valid, sol['quality'].reshape(-1, n), -1).argmax(0)
    ix = best, np.arange(n)
    return dict(
        valid=valid.any(0),
        reachable=valid.T,
        q=q[ix],
        coverage=valid.mean(0),
        flip=sol['flip'].reshape(-1, n)[ix],
        goal=tcp[ix][:, :3, 3],
        initial=np.column_stack([xyz, rot.as_quat()])[best],
    )


def take(d, order):
    return {k: v[order] for k, v in d.items()}


def diverse(poses, quality, count, weight):
    """Cover distinct centers, approach directions and unoriented jaw axes."""
    p = poses[:, :3, 3]
    x, z = poses[:, :3, 0], poses[:, :3, 2]
    gap = np.ones(len(poses))
    score = quality.astype(float).copy()
    ids = []
    for _ in range(min(count, len(poses))):
        i = (score + weight * gap).argmax()
        if not np.isfinite(score[i]):
            break
        ids.append(i)
        dist = np.linalg.norm(p - p[i], axis=1) / 0.024 + 3 * (1 - abs(x @ x[i])) + 2 * (1 - z @ z[i])
        gap = np.minimum(gap, dist)
        score[gap < 1.0e-4] = -np.inf
        score[i] = -np.inf
    return np.asarray(ids, dtype=int)


def shortlist(mesh, entry, count, lift=0.12, *, offset=0.0):
    d = take(mesh, mesh['collision_free'])
    if not len(d['poses']):
        raise ValueError("no collision-free candidates")
    d.update(layouts(d['poses'], entry, offset=offset, lift=lift))
    d = take(d, d['valid'])
    idx = diverse(d['poses'], d['score'] + 0.25 * d['coverage'], count, 0.35)
    return take(d, idx), len(d['poses'])


def batch(d, k, start, slots):
    # Fixture lane order is slot-major. Padded lanes are discarded on return.
    return np.stack([r[k][np.arange(start, start + slots) % len(r[k])] for r in d], axis=1).reshape(
        -1, *d[0][k].shape[1:]
    )


def trial(sim, rows, start, slots, dx, dy, yaw_deg):
    initial = batch(rows, 'initial', start, slots)
    initial[:, :2] += [dx, dy]
    rz = Rotation.from_euler('z', yaw_deg, degrees=True)
    initial[:, 3:] = (rz * Rotation.from_quat(initial[:, 3:])).as_quat()
    out = sim.run(batch(rows, 'q', start, slots), initial, batch(rows, 'goal', start, slots))
    return [
        {k: v[i :: len(rows)][: max(0, len(r['q']) - start)] for k, v in out.items()}
        for i, r in enumerate(rows)
    ]


TRAIN_TRIALS = [(0, 0, 0), (0.004, 0, 3), (-0.004, 0, -3)]


def check(sim, rows, slots, trials):
    result = [dict() for _ in rows]
    for start in range(0, max(len(r['q']) for r in rows), slots):
        runs = [trial(sim, rows, start, slots, *offset) for offset in trials]
        for i, res in enumerate(result):
            for key in runs[0][i]:
                res.setdefault(key, []).append(np.stack([t[i][key] for t in runs], axis=1))
        print("Tested through slot", start + slots, flush=True)
    for row, res in zip(rows, result):
        row.update({k: np.concatenate(v) for k, v in res.items()})
        row['success'] &= row['valid'][:, None]


def simulate(cfg, objects, rows, slots, trials, device):
    sim = Fixture(cfg, objects, slots, device)
    try:
        check(sim, rows, slots, trials)
    finally:
        sim.close()


def select(name, r):
    good = r['success'].all(1)
    # Prefer a high minimum lift, small pre-close push and more feasible
    # placements. Cover alternatives rather than 30 copies of a local optimum.
    quality = (
        0.12 * r['score']
        + 0.23 * r['coverage']
        + 0.32 * np.clip((r['hold'].min(1) - 0.075) / 0.045, 0, 1)
        - 4 * r['pushed'].max(1)
        - 2 * r['error'].max(1)
    )
    ix = diverse(r['poses'], np.where(good, quality, -np.inf), COUNT, 0.40)
    if len(ix) != COUNT:
        raise ValueError(f'{name}: only {len(ix)} distinct three-trial passes')
    return take(r, ix)


def screen_lift(name):
    # A plate held by one rim can pivot by almost its radius. Give its centre
    # room to clear the table without relaxing the 75 mm hold requirement.
    return PLATE_LIFT if name in PLATES else 0.12


def build(cfg, objects, seed, device):
    rows, stats = {}, {}
    for name, entry in objects.items():
        m = generate(name, entry, seed)
        r, valid = shortlist(m, entry, 160, screen_lift(name))
        if not len(r['poses']):
            raise ValueError(f'{name}: no reachable candidate')
        rows[name] = r
        stats[name] = dict(
            object=name,
            proposed=len(m['poses']),
            collision_free=m['collision_free'].sum(),
            ik=valid,
            tested=len(r['q']),
        )
        print(name, stats[name], flush=True)
    simulate(cfg, objects, list(rows.values()), 80, TRAIN_TRIALS, device)
    extra = {}
    for name, r in rows.items():
        passes = r['success'].all(1).sum()
        print(name, 'three-trial passes:', passes, '/', len(r['q']), flush=True)
        stats[name].update(
            pass3=passes, refined=0, refined_free=0, refined_ik=0, refined_tested=0, refined_pass3=0
        )
        if passes < COUNT:
            m = refine(name, objects[name], r, seed + 1)
            add, valid = shortlist(m, objects[name], 320, screen_lift(name))
            if not len(add['poses']):
                raise ValueError(f'{name}: no reachable refinement')
            extra[name] = add
            stats[name].update(
                refined=len(m['poses']),
                refined_free=m['collision_free'].sum(),
                refined_ik=valid,
                refined_tested=len(add['q']),
            )
    if extra:
        simulate(cfg, {k: objects[k] for k in extra}, list(extra.values()), 320, TRAIN_TRIALS, device)
        for name, add in extra.items():
            r = rows[name]
            stats[name]['refined_pass3'] = add['success'].all(1).sum()
            rows[name] = {k: np.concatenate((v, add[k])) for k, v in r.items()}
    selected = {}
    for name, r in rows.items():
        chosen = select(name, r)
        stats[name].update(edge=0, edge_free=0, edge_ik=0, edge_tested=0, edge_pass3=0)
        # A side handle can give hundreds of passing poses from the same
        # direction. Revisit protruding upper edges if <20/24 layouts work.
        if chosen['reachable'].any(0).sum() < 20:
            m = upper_edge(name, objects[name], seed + 3)
            if m is not None and m['collision_free'].any():
                add, valid = shortlist(m, objects[name], 960, screen_lift(name))
                if valid:
                    simulate(cfg, {name: objects[name]}, [add], min(960, len(add['q'])), TRAIN_TRIALS, device)
                    stats[name].update(
                        edge=len(m['poses']),
                        edge_free=m['collision_free'].sum(),
                        edge_ik=valid,
                        edge_tested=len(add['q']),
                        edge_pass3=add['success'].all(1).sum(),
                    )
                    chosen = select(name, {k: np.concatenate((v, add[k])) for k, v in r.items()})
        selected[name] = chosen
    return selected, stats


def package(selected):
    bank = {}
    with np.load(V1, allow_pickle=False) as old:
        for name, r in selected.items():
            bank['feature/' + name] = old['feature/' + name]
            bank['grasp/' + name] = r['poses']
            # Actual aperture averaged over the nominal hold, not wall thickness.
            bank['width/' + name] = r['hold_width'][:, 0].copy()
            for key in ('success', 'hold', 'contact', 'pushed', 'initial', 'flip', 'coverage', 'tilt_deg'):
                bank[f'screen/{key}/{name}'] = r[key]
    return bank


# Different yaw grid (22.5 deg shift) and lateral errors, never used by select().
TEST_TRIALS = [(0, 0, 0), (0, 0.006, -4), (0, -0.006, 4)]


def compare(cfg, objects, bank, stats, device, fixed=False, lift=0.12, *, reference=V1, tags=('v1', 'v2')):
    """Same layout search for both banks. An unsolved path counts as a miss."""
    rows = []
    with np.load(reference, allow_pickle=False) as old:
        for name, entry in objects.items():
            raw = np.concatenate([b['grasp/' + name] for b in (old, bank)])
            row = layouts(raw, entry, offset=np.pi / (16 if fixed else 8), fixed=fixed, lift=lift)
            # Pad infeasible lanes with a safe trajectory, and mask their results.
            if not row['valid'].any():
                raise ValueError(f'{name}: no feasible paths for either bank in the comparison')
            for key in ('q', 'initial', 'goal'):
                row[key][~row['valid']] = row[key][np.flatnonzero(row['valid'])[0]]
            rows.append(row)
    simulate(
        cfg, objects, rows, (4 if fixed else 2) * COUNT, TEST_TRIALS[:1] if fixed else TEST_TRIALS, device
    )
    for name, r in zip(objects, rows):
        st = stats[name]
        for tag, s in zip(tags, (slice(None, COUNT), slice(COUNT, None))):
            if fixed:
                ok = r['success'].reshape(8, 2 * COUNT)[:, s]
                st[tag + '_fixed_ik'] = r['valid'].reshape(8, 2 * COUNT)[:, s].sum()
                st[tag + '_fixed_pass'] = ok.sum()
                st[tag + '_yaw_with_pass'] = ok.any(1).sum()
                bank[f'fixed/{tag}/' + name] = ok
                continue
            ok = r['success'][s]
            st[tag + '_layouts'] = r['reachable'][s].any(0).sum()
            st[tag + '_ik'] = r['valid'][s].sum()
            st[tag + '_nominal'] = ok[:, 0].sum()
            st[tag + '_perturbed'] = ok[:, 1:].sum()
            st[tag + '_pass3'] = ok.all(1).sum()
            if tag == tags[1]:
                bank['test/success/' + name] = ok
                bank['test/valid/' + name] = r['valid'][s]
        if fixed:
            print(name, 'fixed passes / 240:', *[st[k + '_fixed_pass'] for k in tags], flush=True)
            continue
        print(
            name,
            'held-out passes / 90:',
            *[st[k + '_nominal'] + st[k + '_perturbed'] for k in tags],
            flush=True,
        )


def save(bank, stats, output):
    from utils.grasp_candidates import load_shape_inputs

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.npz') as tmp:
        np.savez_compressed(tmp, **bank)
        tmp.flush()
        load_shape_inputs(tmp.name, list(stats), len(stats))
        digest = hashlib.sha256(Path(tmp.name).read_bytes()).hexdigest()
        # Exclusive creation protects existing checkpoints' input files.
        with output.open('xb') as dest:
            dest.write(Path(tmp.name).read_bytes())
    with output.with_suffix('.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(stats.values()))), lineterminator='\n')
        writer.writeheader()
        writer.writerows(stats.values())
    print(output, digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shapes45', action='store_true',
                        help='Keep inputs_v2.npz intact and generate only the 19 additional objects.')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, default=44)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    out = args.output or (BANK / 'inputs_v2_45.npz' if args.shapes45 else V2)
    if (
        out.suffix != '.npz'
        or out.exists()
        or out.with_suffix('.csv').exists()
        or out.resolve() == V1.resolve()
    ):
        parser.error('Choose a new --output path (.npz). Both the NPZ and CSV must be new.')
    cfg = load_cfg(str(CONFIG45 if args.shapes45 else CONFIG))
    objects = conveyor_objects(cfg['env']['asset']['asset_multi'])
    if args.shapes45:
        keep = conveyor_objects(load_cfg(str(CONFIG))['env']['asset']['asset_multi'])
        with V2.with_suffix('.csv').open() as f:
            previous = {row['object']: row for row in csv.DictReader(f)}
        if list(previous) != list(keep) or list(objects)[:26] != list(keep) or len(objects) != 45:
            raise ValueError('Expected the 26 existing objects followed by 19 additions')
        with np.load(V2, allow_pickle=False) as base, np.load(V1, allow_pickle=False) as old:
            retained = dict(base)
            for name in keep:
                np.testing.assert_array_equal(retained['feature/' + name], old['feature/' + name])
                if not retained['screen/success/' + name].all():
                    raise ValueError(f'{name}: incomplete base-bank screening')
        objects = {k: v for k, v in objects.items() if k not in keep}
    selected, stats = build(cfg, objects, args.seed, args.device)
    bank = package(selected)
    friction = np.mean(cfg['env']['robotFrictionRange'])
    if args.shapes45:
        if not np.isclose(retained['metadata/robot_friction'], friction):
            raise ValueError('Existing bank was screened with different robot friction')
        bank.update(retained)
        bank['metadata/add_seed'] = args.seed
        bank['metadata/base_sha256'] = hashlib.sha256(V2.read_bytes()).hexdigest()
    else:
        bank['metadata/seed'] = args.seed
        bank['metadata/robot_friction'] = friction
    # Keep the standard 12 cm benchmark unchanged, even for plates.
    compare(cfg, objects, bank, stats, args.device)
    compare(cfg, objects, bank, stats, args.device, fixed=True)
    if args.shapes45:
        # Report a second, matched fixed-layout test for the longer plate lift.
        plates = {k: objects[k] for k in PLATES}
        extra = {k: {} for k in plates}
        extended = {'grasp/' + k: bank['grasp/' + k] for k in plates}
        compare(cfg, plates, extended, extra, args.device, fixed=True, lift=PLATE_LIFT)
        for key, value in extended.items():
            if key.startswith('fixed/'):
                bank['extended/' + key] = value
        stats = {**previous, **stats}
        for name, row in stats.items():
            row['screen_lift_m'] = screen_lift(name)
            for key in extra[PLATES[0]]:
                row['extended_' + key] = extra.get(name, {}).get(key, '')
    save(bank, stats, out)


if __name__ == '__main__':
    main()
