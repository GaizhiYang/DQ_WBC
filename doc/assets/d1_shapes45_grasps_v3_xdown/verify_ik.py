"""Check Level02 directed IK using the installed arm, without starting a simulation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'DQ_high-level'))
from tools.build_piper_bank import BANK, BASE_Z, CONFIG45, TABLE_Z, conveyor_objects, load_cfg
from tools.piper_bank_ik import solve_paths
from utils.d1_piper_ik import PiperIK
import numpy as np
from scipy.spatial.transform import Rotation
import torch


def check(bank):
    objects = conveyor_objects(load_cfg(str(CONFIG45))['env']['asset']['asset_multi'])
    yaw = np.tile(np.arange(8) * np.pi / 4, 3)
    batches = []
    for name, entry in objects.items():
        obj = np.tile(np.eye(4), (len(yaw), 1, 1))
        obj[:, :3, :3] = (Rotation.from_euler('z', yaw) * Rotation.from_quat(entry['orientation'])).as_matrix()
        obj[:, 0, 3] = np.repeat([0.42, 0.35, 0.51], 8)
        obj[:, 2, 3] = TABLE_Z - BASE_Z + entry['height'] + 0.002
        batches.append(obj[None] @ bank['grasp/' + name][:, None])
    poses = torch.tensor(np.stack(batches).reshape(-1, 4, 4), dtype=torch.float32)
    assert (poses[:, 2, 0] < 0).all()
    arm = PiperIK()
    results = {}
    for direction in ('down', 'up'):
        q, valid = arm.branches(poses[:, :3, 3], poses[:, :3, :3], poses.new_zeros(len(poses), 6))
        grasp = valid.any(-1)
        sol = solve_paths(poses.numpy(), allow_flip=False)
        path = sol['valid'] & (np.abs(np.diff(sol['q'], axis=1)).max(2) < [0.59, 0.83]).all(1)
        expected = np.stack([bank[f'ik/{direction}/{name}'] for name in objects])
        np.testing.assert_array_equal(path, expected.ravel())
        assert not (path & ~grasp.numpy()).any()
        print(direction, 'of', len(path), 'grasp', int(grasp.sum()), 'path', path.sum(),
              'layouts', expected.any(axis=1).sum())
        results[direction] = (q, valid, grasp, path)
        poses[:, :3, :2] *= -1
    for key, opposite in (('up', 'down'), ('down', 'up')):
        q, valid, grasp, path = results[key]
        other, _, alt, alt_path = results[opposite]
        same_first_five = (q[:, :, :5] - other[:, :, :5]).abs().amax(2) < 1e-4
        outside = (other[:, :, 5] < arm.lower[5]) | (other[:, :, 5] > arm.upper[5])
        lost = grasp & ~alt
        print(key, 'only', int(lost.sum()), 'same branch J6 outside limits after swap',
              int((lost & (valid & same_first_five & outside).any(1)).sum()), 'path only', (path & ~alt_path).sum())


if __name__ == '__main__':
    with np.load(BANK / 'inputs_v3_45_xdown.npz', allow_pickle=False) as data:
        check(data)
