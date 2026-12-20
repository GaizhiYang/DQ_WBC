"""Compare V2 training snapshots. Run this file with the dqwbc interpreter."""
import csv
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / 'DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf'
RUNS = {'wide': 'hybrid_wide_v2', 'aligned': 'esra_aligned_v2', 'wide_v1': 'hybrid_wide'}
HARD = set('sugar_box lipton_tea phillips_screwdriver plastic_banana power_drill pitcher'.split())
EXTRA = {
    'episode_steps': 'Episode / Total timesteps (mean)',
    'episode_reward': 'Reward / Total reward (mean)',
    'approaching': 'Reward components / approaching (mean)',
    'shaping': 'Reward components / margin_shaping (mean)',
    'pick_up': 'Reward components / pick_up (mean)',
    'physx_failures': 'PhysX / failed environments per step',
    'translation_mm': 'Hybrid grasp / translation mm',
    'rotation_deg': 'Hybrid grasp / rotation deg',
    'standoff_mm': 'Hybrid grasp / standoff mm',
    'horizon_s': 'Hybrid grasp / chosen horizon s',
    'locked_fraction': 'Hybrid grasp / locked fraction',
    'post_fraction': 'Hybrid grasp / post close fraction',
}


def save(filename, records):
    with (HERE / filename).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def extract(label, end):
    run = DATA / (RUNS[label] + '_current_time_level02_shapes26_s44')
    tb = EventAccumulator(str(run), size_guidance={'scalars': 0}).Reload()
    tags = tb.Tags()['scalars']
    names = sorted(t.split(' / ')[1] for t in tags if t.startswith('SuccessRate / ') and t != 'SuccessRate / total')
    assert len(names) == 26 and HARD <= set(names)
    steps = np.arange(240, end + 1, 240)

    def values(key):
        data = [x for x in tb.Scalars(key) if x.step <= end]
        np.testing.assert_array_equal([x.step for x in data], steps)
        return np.array([x.value for x in data])

    wins, counts = [np.column_stack([values(f'SuccessWindow / {o} / {k}') for o in names])
                    for k in ('successes', 'completed')]
    rate = 100. * wins / counts
    assert np.all(counts.sum(1) == 2600)
    np.testing.assert_array_equal(counts.sum(1), values('SuccessWindow / completed'))
    np.testing.assert_array_equal(wins.sum(1), values('SuccessWindow / successes'))
    np.testing.assert_allclose(rate, np.column_stack([100 * values('SuccessRate / '+o) for o in names]))
    total = 100 * wins.sum(1) / counts.sum(1)
    np.testing.assert_allclose(total, 100 * values('SuccessRate / total'))
    hard = np.array([n in HARD for n in names])
    extra = {k: values(v) if v in tags else [''] * len(steps) for k, v in EXTRA.items()}
    rows = [dict(model=label, step=step, macro=r.mean(), total=total[i], hard6=r[hard].mean(),
                 other20=r[~hard].mean(), **{k: v[i] for k, v in extra.items()}, **dict(zip(names, r)))
            for i, (step, r) in enumerate(zip(steps, rate))]
    return names, rate, rows


def main():
    # Pin the archived comparison. A later Wide log must not change the 15k cut.
    names, w, wr = extract('wide', 15600)
    names_a, a, ar = extract('aligned', 30000)
    names_old, old, _ = extract('wide_v1', 14880)
    assert names == names_a == names_old
    save('train_curves.csv', wr + ar)
    cutoff = 15000 // 240
    tail = slice(cutoff - 10, cutoff)
    diff = w - a[:len(w)]
    rows = []
    for j in np.argsort(-diff[tail].mean(0)):
        rows.append(dict(
            object=names[j], wide15=w[tail, j].mean(), aligned15=a[tail, j].mean(),
            diff15=diff[tail, j].mean(), aligned30=a[-10:, j].mean(),
            diff15_last5=diff[cutoff-5:cutoff, j].mean(), diff15_last20=diff[cutoff-20:cutoff, j].mean(),
            wide15_sd=w[tail, j].std(ddof=1), aligned15_sd=a[tail, j].std(ddof=1),
            wide_higher_snapshots=int((diff[tail, j] > 0).sum()),
            wide15600=w[-10:, j].mean(), aligned15600=a[len(w)-10:len(w), j].mean(),
            diff15600=diff[-10:, j].mean(),
            wide_v1_15=old[tail, j].mean(), bank_diff15=(w[tail, j] - old[tail, j]).mean()))
    save('train_objects.csv', rows)
    for label, curve, data in [('wide', w, wr), ('aligned', a, ar)]:
        print(label, 'step, macro%, total%, hard6%, other20%, episode steps, macro sd (pp)')
        for i in sorted({10, 20, 30, 40, 50, 60, cutoff, len(w), len(data)}):
            print(i*240, *[round(float(np.mean([r[k] for r in data[i-10:i]])), 3)
                          for k in ('macro', 'total', 'hard6', 'other20', 'episode_steps')],
                  round(float(curve[i-10:i].mean(1).std(ddof=1)), 3))
        y = curve[:cutoff].mean(1)
        print('AUC / interval (240..14880, trapezoidal, %)', np.trapz(y) / (len(y)-1))
    for length in [5, 10, 20]:
        print('15k diff (pp), last', length, 'snapshots', diff[cutoff-length:cutoff].mean())
    print('Last ten deltas, pp', diff[tail].mean(1))
    print('15k Wide V1, Wide V2, change (pp)', old[tail].mean(), w[tail].mean(),
          (w[tail]-old[tail]).mean())


if __name__ == '__main__':
    main()
