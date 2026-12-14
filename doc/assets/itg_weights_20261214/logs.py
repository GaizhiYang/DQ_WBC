"""Read the saved Compact training snapshots and interval averages from TensorBoard."""
import argparse
from pathlib import Path
from statistics import mean

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

DEFAULT = (Path(__file__).resolve().parents[3] / 'DQ_high-level/DQ_teacher/d1-piper-pick-multi-ekf'
           / 'esra_pos_nosup_compact_multi30_s44')
HARD = ('pitcher power_drill book_holder_3 lipton_tea sugar_box plate_holder '
        'phillips_screwdriver plastic_banana').split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, nargs='?', default=DEFAULT)
    args = parser.parse_args()
    ev = EventAccumulator(str(args.run), size_guidance={'scalars': 0}).Reload()

    def values(name):
        return {e.step: e.value for e in ev.Scalars(name)}

    success = values('SuccessRate / total')
    objects = [values('SuccessRate / ' + obj) for obj in HARD]
    hard = {step: mean(obj[step] for obj in objects) for step in success}
    terms = [values('Reward components / ' + k + ' (mean)')
             for k in ('approaching', 'base_approaching', 'margin_shaping', 'pick_up')]
    print('snapshots', len(success), 'last', max(success))
    print('first crossings', {t: next((i for i in sorted(success) if success[i] >= t), None)
                              for t in [.5, .75, .8, .9, .95]})
    print('first last   hold    hard8  approaching   base   margin   pick_up')
    for lo, hi in [(240, 1200), (2880, 4800), (5040, 7200), (7440, 9600),
                   (9840, 12000), (12240, 14400), (14640, 16800), (19200, 20160),
                   (9600, 9600), (15360, 15360), (20160, 20160)]:
        steps = range(lo, hi+1, 240)
        if all(i in success for i in steps):
            print(lo, hi, *(f'{mean(m[i] for i in steps):.6f}' for m in (success, hard, *terms)))
    print('step / learned MAE / learned MAE for labels >= 3s')
    slow = values('Reach / validation learned_mae_label_3_infs')
    for i, mae in values('Reach / validation learned_mae').items():
        print(i, round(mae, 4), round(slow[i], 4) if i in slow else '-')


if __name__ == '__main__':
    main()
