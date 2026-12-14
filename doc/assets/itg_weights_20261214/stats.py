"""Compare two full-wave replays. Python 3.8+, NumPy. No simulator required.

python -B stats.py /tmp/new_replay/5000 /tmp/new_replay/best -o summary.txt
Weights rescore the SAME transitions. Positive fractions use approaching + F
only, with unit ITG scale. All kinematics use the original policy actions.
The two original archives predate scales metadata and use [.5, .01, 1, .01].
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

WEIGHTS = [.5, .25, .1, .075, .05]
NAMES = ['approaching', 'base_approaching', 'margin_shaping', 'ee_orn']


def norm(a):
    return np.linalg.norm(a, axis=-1)


def dot(a, b):
    return (a * b).sum(-1)


def rotate(q, v, inverse=False):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2 * np.cross(u, np.cross(u, v) + (-w if inverse else w) * v)


def describe(a):
    """Columns are arm relative to body, rigid body motion, negative object motion."""
    if not len(a):
        return {'n': 0}
    return dict(n=len(a), mean_mm=1000*a.mean(0), median_mm=1000*np.median(a, axis=0),
                net_mean_mm=1000*a.sum(1).mean(), positive_arm=(a[:, 0] > 0).mean(),
                positive_net=(a.sum(1) > 0).mean())


def analyze(path):
    info = json.loads((path/'summary.json').read_text())
    with (path/'episodes.csv').open() as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r['env_id']))
    with np.load(path/'trace_0.npz', allow_pickle=False) as z:
        assert z['names'].tolist() == NAMES
        x, dt = z['x'].astype(float), z['dt']
        live, lift, close = z['flags'].transpose(2, 0, 1)
        app, base, margin, orn = z['terms'].astype(float).transpose(2, 0, 1)
        scales = z['scales'].tolist() if 'scales' in z else [.5, .01, 1., .01]
    keys = [(int(r['wave']), int(r['env_id']), r['object']) for r in rows]
    assert keys == [(0, i, info['objects'][i % len(info['objects'])]) for i in range(len(rows))]
    assert x.shape == (len(dt)+1, len(rows), 26)
    assert np.array_equal(live.sum(0), [int(r['steps']) for r in rows])
    assert np.array_equal(close.sum(0), [r['closure_found'] == 'True' for r in rows])
    assert np.array_equal(lift.any(0), [r['ever_lifted'] == 'True' for r in rows])
    success = np.array([r['success'] == 'True' for r in rows])
    assert success.sum() == info['overall']['successes']
    # Skip reset-to-first action, terminal transitions and the first closing/lifting action onward.
    mask = live & np.vstack((live[1:], np.zeros_like(live[:1]))) & ~np.maximum.accumulate(lift | close, axis=0)
    mask[0] = False
    ee, root, quat, obj = x[..., :3], x[..., 3:6], x[..., 6:10], x[..., 10:13]
    los = obj - ee
    d, tau, phi = x[..., 18], x[..., 17], x[..., 19]
    # If tracking is disabled, reconstruct record distances from the geometry.
    best = np.minimum.accumulate(d, axis=0)[:-1]
    raw_app = np.tanh(10 * np.maximum(0., best-d[1:]))
    raw_base = 1 - np.tanh(10*abs(norm((x[..., 20:23]-obj)[1:, :, :2])-.35))
    F = .99*(1-tau[1:]/8) - (1-tau[:-1]/8)
    errors = {'distance': d[1:]-norm(los[1:]), 'base': base-scales[1]*raw_base,
              'approach': app-scales[0]*raw_app, 'PBRS': margin-scales[2]*F}
    if scales[2]:
        errors['phi'] = phi[1:]-(1-tau[1:]/8)
    max_error = {k: abs(v[mask]).max() for k, v in errors.items()}
    if not all(e < 2e-5 for e in max_error.values()):
        raise ValueError(f'Check reward formulas, scales and trace layout: {max_error}')
    record = mask & (.5*raw_app > 1e-6)
    conflict = record & (np.diff(tau, axis=0) > .15)
    episode = conflict.any(0)
    # Freeze the arm in the original body frame, then move the base before the arm.
    rel = rotate(quat, ee-root, inverse=True)

    def components(n):
        moved = root[n:] + rotate(quat[n:], rel[:-n])
        return ee[n:]-moved, moved-ee[:-n], obj[:-n]-obj[n:]

    axis = (los[1:] + los[:-1]) / np.maximum(1e-7, d[1:]+d[:-1])[..., None]
    radial = np.stack([dot(v, axis) for v in components(1)], axis=-1)
    assert abs((radial.sum(-1)+np.diff(d, axis=0))[mask]).max() < 2e-6
    groups = {}
    for name, take in [('preclose', mask), ('record', record), ('conflict', conflict),
                       ('conflict_far', conflict & (d[:-1] > .5)), ('conflict_near', conflict & (d[:-1] <= .5))]:
        groups[name] = describe(radial[take])
        if take.any():
            groups[name].update(episodes=take.any(0).sum(), mean_terms=[v[take].mean() for v in (app,base,margin,orn)],
                                median_app=np.median(app[take]), median_abs_F=np.median(abs(F[take])),
                                base_gt_001=(base[take] > .001).mean())
    # First qualifying state per episode. Do not replace an incomplete window with a later one.
    xy = los[:-2, :, :2]
    perp = xy[..., [1, 0]]*[-1, 1] / np.maximum(1e-9, norm(xy))[..., None]
    speed = dot(x[:-2, :, 13:15], perp)
    perp *= np.sign(speed)[..., None]
    cand = mask[:-1] & (d[:-2] > .25) & (d[:-2] <= .60) & (norm(xy) > .15) & (abs(speed) > .15)
    first = cand & (cand.cumsum(0) == 1)
    keep = first & mask[1:]
    lateral = np.stack([dot(v[..., :2], perp) for v in components(2)], axis=-1)
    per_case = np.full((len(rows), 3), np.nan)
    per_case[np.where(keep)[1]] = lateral[keep]
    crossing = describe(lateral[keep])
    crossing['first_candidates'] = first.sum()
    def positives(selected):
        out = {}
        for w in WEIGHTS:
            signs = (w*raw_app[selected]+F[selected]) > 0
            out[str(w)] = dict(count=signs.sum(), fraction=signs.mean() if signs.size else None)
        return out
    severe = record & (np.diff(tau, axis=0) > .30)
    result = dict(run=Path(info['run_dir']).name, checkpoint=Path(info['checkpoint']).name,
                  checkpoint_step=info['checkpoint_step'], seed=info['settings']['seed'],
                  scales=scales, episodes=len(rows), successes=success.sum(), success_in_conflict_episodes=success[episode].sum(),
                  max_errors=max_error, radial=groups, two_step_crossing=crossing, positive_on_conflict=positives(conflict),
                  sensitivity_030=dict(n=severe.sum(), positive=positives(severe)),
                  critical_weight_q25_50_75=np.quantile(-F[conflict]/raw_app[conflict],[.25,.5,.75]) if conflict.any() else None)
    return result, keys, x[:2], dt, keep.any(0), per_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs=2, type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    args = parser.parse_args()
    a, b = map(analyze, args.runs)
    if a[1] != b[1] or a[0]['seed'] != b[0]['seed']:
        raise ValueError('Use the same seed and case indices')
    delta = norm(a[2][..., 10:13]-b[2][..., 10:13])
    common = min(len(a[3]), len(b[3]))
    matched = a[4] & b[4] & (delta[0] <= .001)
    pairing = dict(same_case_keys=len(a[1]), same_dt_prefix=np.array_equal(a[3][:common], b[3][:common]),
                   same_ee_and_root_reset=np.array_equal(a[2][0,:,:10], b[2][0,:,:10]),
                   exact_object_xyz=(delta[0]==0).sum(), object_over_1mm=(delta[0]>.001).sum(),
                   object_over_1cm=(delta[0]>.01).sum(), max_reset_mm=1000*delta[0].max(),
                   max_after_first_step_mm=1000*delta[1].max(), shared_crossing_episodes=(a[4]&b[4]).sum(),
                   shared_crossing_reset_within_1mm=[describe(v[5][matched]) for v in (a, b)])
    out = dict(components=['arm_in_body','rigid_base','negative_object'], term_order=NAMES,
               delta_tau_threshold_s=.15, crossing_distance_m=[.25,.6], pairing=pairing, runs=[a[0], b[0]])
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False, default=lambda x:x.tolist())+'\n')


if __name__ == '__main__':
    main()
