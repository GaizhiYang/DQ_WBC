"""Compare fixed-finger V3 XDown and V4 with new fixture placements and lateral errors.

Run in dqwbc with its lib directory on LD_LIBRARY_PATH. No training or bank writes.
Choose the best IK layout separately per grasp. Evaluate identical grasps only once.
"""
import argparse
import csv
import multiprocessing
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'DQ_high-level'))
from tools.build_mixed_bank import CONFIG45, OUTPUT, SOURCES, conveyor_objects, load_cfg, plan, simulate, take
from tools.build_piper_bank import TEST_TRIALS
import numpy as np


def group(start, stop, dest, device):
    cfg = load_cfg(str(CONFIG45))
    items = conveyor_objects(cfg['env']['asset']['asset_multi'])
    objects = dict(list(items.items())[start:stop])
    rows, masks, index = {}, {}, {}
    with np.load(SOURCES[1]) as a, np.load(OUTPUT) as b:
        for name, entry in objects.items():
            v3, v4 = a['grasp/' + name], b['grasp/' + name]
            shared = b['source/bank/' + name] == 3
            same = b['source/index/' + name][shared]
            np.testing.assert_array_equal(v3[same], v4[shared])
            ids = np.empty(30, int)
            ids[shared] = same
            ids[~shared] = 30 + np.arange((~shared).sum())
            index[name] = ids
            poses = np.concatenate((v3, v4[~shared]))
            row = plan(name, entry, poses, offset=np.pi/16, distances=(.37, .44, .50, .56))
            masks[name] = row['valid']
            rows[name] = take(row, row['valid'])
    slots = max(len(r['q']) for r in rows.values())
    simulate(cfg, objects, list(rows.values()), slots, TEST_TRIALS, device)
    out = []
    for name in objects:
        valid = masks[name]
        passed = np.zeros((len(valid), 3), bool)
        passed[valid] = rows[name]['success']
        for key, ids in (('v3_xdown', np.arange(30)), ('v4', index[name])):
            s = passed[ids]
            out.append(dict(object=name, bank=key, ik=valid[ids].sum(),
                            nominal=s[:, 0].sum(), lateral_a=s[:, 1].sum(), lateral_b=s[:, 2].sum(),
                            pass3=s.all(1).sum(), total=s.sum()))
    write(dest, out)


def write(dest, rows):
    with dest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    ctx = multiprocessing.get_context('spawn')
    rows = []
    with tempfile.TemporaryDirectory() as work:
        for start, stop in ((0, 13), (13, 26), (26, 36), (36, 45)):
            dest = Path(work) / f'{start}.csv'
            proc = ctx.Process(target=group, args=(start, stop, dest, args.device))
            proc.start()
            proc.join()
            if proc.exitcode:
                raise RuntimeError(f'Physics group {start}:{stop} failed')
            with dest.open() as f:
                rows.extend(csv.DictReader(f))
    if len(rows) != 90:
        raise RuntimeError('Expected 45 objects and two banks.')
    write(HERE / 'physics_v4.csv', rows)
    for bank in ('v3_xdown', 'v4'):
        subset = [r for r in rows if r['bank'] == bank]
        print(bank, {key: sum(int(r[key]) for r in subset) for key in list(rows[0])[2:]})
