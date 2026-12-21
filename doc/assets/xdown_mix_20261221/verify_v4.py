"""Check the exported V4 bank against the fixed 15+15 prescreen in comparison.csv.

Run with dqwbc Python. All objects share the same 72 held-out grid layouts
and 256 random layouts. The CPU IK test uses 6 cm pregrasp, 12 cm lift and
the stored TCP axes. It measures reachability, not physical grasp success.
"""
import argparse
import csv
from inspect import signature
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from compare import evaluate, objects, poses, screen, solve_paths
from audit import bank, v2
from utils.grasp_candidates import load_shape_inputs

HERE = Path(__file__).resolve().parent
METRICS = ('paths', 'no_path', 'valid5', 'none5', 'few5',
           'random_valid5', 'random_none5', 'random_few5', 'random_no_path')


def sources(data, name, pool, fixed):
    """Check provenance in the X-down Piper TCP frame, with zero-based source IDs."""
    version, index = (data[f'source/{key}/{name}'] for key in ('bank', 'index'))
    if any(a.shape != (30,) or a.dtype.kind not in 'iu' for a in (version, index)):
        raise ValueError(f'{name}: expected 30 integer source versions and indices')
    if not np.isin(version, [2, 3, 4]).all() or (index < 0).any():
        raise ValueError(f'{name}: invalid source version or index')
    np.testing.assert_array_equal(data['feature/' + name], v2['feature/' + name], err_msg=name)
    result = {}
    for number in (2, 3):
        mask = version == number
        ids = index[mask]
        if (ids >= 30).any() or len(np.unique(ids)) != len(ids):
            raise ValueError(f'{name}: invalid or repeated V{number} index')
        np.testing.assert_array_equal(pool[mask], poses[name][number - 2][ids],
                                      err_msg=f'{name}: V{number} source mismatch')
        key = f'v{number}_indices'
        selected = set(map(int, fixed[key].split()))
        if len(selected) != 15 or not selected.issubset(range(30)):
            raise ValueError(f'{name}: expected 15 fixed V{number} IDs')
        result[f'from_v{number}'] = len(ids)
        result[f'kept_v{number}'] = len(selected.intersection(ids))
        result[key] = ' '.join(map(str, sorted(ids)))
    result['from_mesh'] = int((version == 4).sum())
    result['kept_fixed'] = result['kept_v2'] + result['kept_v3']
    return result


def verify(path):
    defaults = signature(solve_paths).parameters
    if (defaults['approach'].default, defaults['lift'].default) != (.06, .12):
        raise ValueError('IK defaults differ from the 6 cm / 12 cm prescreen')
    with (HERE / 'comparison.csv').open(newline='') as src:
        fixed = {r['object']: r for r in csv.DictReader(src) if r['mode'] == 'fixed'}
    if len(fixed) != 45 or fixed.keys() != objects.keys():
        raise ValueError('Expected the same 45 objects as comparison.csv')
    _, tensors, frame, down = load_shape_inputs(
        path, list(objects), len(objects), return_frame=True, return_tcp_x_down=True)
    if frame != 'piper_tcp' or not down:
        raise ValueError('Expected a Piper TCP X-down bank')

    rng = np.random.default_rng(20261221)
    probe = [rng.uniform(a, b, 256) for a, b in ((.35, .56), (.30, .60), (0, 360), (-.10, .10))]
    rows = []
    with np.load(path, allow_pickle=False) as data:
        for (name, entry), pool in zip(objects.items(), tensors.numpy()):
            old = fixed[name]
            origin = sources(data, name, pool, old)
            world = Rotation.from_quat(entry['orientation']).as_matrix() @ pool[:, :3, :3]
            if (world[:, 2, 0] > 1e-6).any():
                raise ValueError(f'{name}: upward TCP X axis')
            top = (world[:, 2, 2] <= -np.cos(np.pi / 6)).sum()
            ok, good = screen(entry, pool, [.38, .46, .54], [.36, .50, .55], 22.5)
            ok_rand, good_rand = evaluate(entry, pool, *probe)
            f, c, rand = ok.sum(1), good.sum(1), good_rand.sum(1)
            if (len(c), len(rand)) != (int(old['layouts']), int(old['random_n'])):
                raise ValueError(f'{name}: layout counts differ from comparison.csv')
            row = dict(object=name, mode='v4', layouts=len(c), top=top,
                       paths=f.sum(), no_path=(f == 0).sum(), valid5=c.sum(),
                       none5=(c == 0).sum(), few5=(c < 5).sum(), random_n=len(rand),
                       random_valid5=rand.sum(), random_none5=(rand == 0).sum(),
                       random_few5=(rand < 5).sum(), random_no_path=(~ok_rand.any(1)).sum(),
                       **origin)
            row.update({'delta_' + k: int(row[k]) - int(old[k]) for k in METRICS})
            rows.append(row)

    for label, group in (('fixed', fixed.values()), ('v4', rows)):
        keys = ('layouts', 'random_n', 'top', *METRICS)
        print(label, {k: sum(int(r[k]) for r in group) for k in keys})
    print('V4 - fixed', {k: sum(r['delta_' + k] for r in rows) for k in METRICS})
    keys = ('from_v2', 'from_v3', 'from_mesh', 'kept_v2', 'kept_v3', 'kept_fixed')
    print('V4 sources', {k: sum(r[k] for r in rows) for k in keys})
    return rows


def fresh(path):
    """Independent layout draw after the bank is frozen. Pair all three variants."""
    rng = np.random.default_rng(2026)
    rows = []
    with np.load(path, allow_pickle=False) as data:
        for name, entry in objects.items():
            probe = [rng.uniform(a, b, 256) for a, b in ((.35, .56), (.30, .60), (0, 360), (-.10, .10))]
            pool = np.concatenate([*poses[name][:2], data['grasp/' + name]])
            _, good = evaluate(entry, pool, *probe)
            for tag, mask in zip(('v2_xdown', 'v3_xdown', 'v4'), np.split(good, 3, axis=1)):
                n = mask.sum(1)
                rows.append(dict(object=name, bank=tag, layouts=len(n), valid5=n.sum(),
                                 none5=(n == 0).sum(), few5=(n < 5).sum()))
    for tag in ('v2_xdown', 'v3_xdown', 'v4'):
        print(tag, {k: sum(r[k] for r in rows if r['bank'] == tag) for k in list(rows[0])[2:]})
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, default=bank / 'inputs_v4_45.npz')
    parser.add_argument('--fresh', action='store_true', help='New random layouts, seed 2026.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = HERE / ('fresh_v4.csv' if args.fresh else 'verified_v4.csv')
    result = fresh(args.bank) if args.fresh else verify(args.bank)
    with args.output.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(result[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
    print(args.output)
