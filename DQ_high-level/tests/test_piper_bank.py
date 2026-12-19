"""CPU contract of the shipped 26-object bank, independent of the GPU builder."""
import csv
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.piper_bank_ik import solve_paths
from utils.config import load_cfg
from utils.conveyor import conveyor_objects
from utils.d1_piper_robot import load_d1_piper_spec
from utils.grasp_candidates import load_shape_inputs


ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / 'data/cfg/DQ_teacher_d1_piper_shapes26.yaml'
V2 = ROOT / 'data/asset/d1_shapes/inputs_v2.npz'


class BankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        asset = load_cfg(CFG)['env']['asset']
        cls.v1 = ROOT / asset['shapeBank']
        cls.entries = conveyor_objects(asset['asset_multi'])

    def test_only_grasps_change(self):
        self.assertEqual(self.v1.name, 'inputs_v1.npz')
        self.assertEqual(len(self.entries), 26)
        x, poses = load_shape_inputs(V2, list(self.entries), 52)
        old, _ = load_shape_inputs(self.v1, list(self.entries), 52)
        np.testing.assert_array_equal(old, x)
        np.testing.assert_array_equal(poses[:26].numpy(), poses[26:].numpy())
        for name, pose in zip(self.entries, poses[:26].numpy()):
            self.assertEqual(len(np.unique(pose, axis=0)), 30, name)

    def test_physics_evidence_and_ik(self):
        c = np.asarray(load_d1_piper_spec().grasp_rotation_correction)
        with np.load(V2) as bank:
            for name, entry in self.entries.items():
                raw = bank['grasp/' + name]
                stable = bank['screen/success/' + name]
                self.assertEqual(stable.shape, (30, 3))
                self.assertTrue(stable.all(), name)
                self.assertTrue((bank['screen/hold/' + name] > 0.075).all(), name)
                self.assertTrue((bank['screen/contact/' + name] > 0.60).all(), name)
                self.assertTrue((bank['screen/pushed/' + name] < 0.04).all(), name)
                self.assertTrue((bank['width/' + name] > 0.0015).all(), name)
                start = bank['screen/initial/' + name]
                obj = Rotation.from_quat(start[:, 3:]).as_matrix()
                pose = raw.copy()
                pose[:, :3, :3] = obj @ raw[:, :3, :3] @ c
                pose[:, :3, 3] = np.einsum('nij,nj->ni', obj, raw[:, :3, 3]) + start[:, :3]
                self.assertTrue(solve_paths(pose)['valid'].all(), name)
                self.assertTrue((pose[:, 2, 2] < 0).all(), name)
                rest = Rotation.from_quat(entry['orientation']).as_matrix()
                np.testing.assert_allclose(obj[:, 2], np.tile(rest[2], (30, 1)), atol=1e-6)

    def test_held_out_report(self):
        with V2.with_suffix('.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['object'] for r in rows], list(self.entries))
        with np.load(V2) as bank:
            self.assertEqual(float(bank['metadata/robot_friction']), 0.8)
            for row in rows:
                n = row['object']
                for tag in ('v1', 'v2'):
                    fixed = bank[f'fixed/{tag}/{n}']
                    self.assertEqual(fixed.shape, (8, 30))
                    self.assertEqual(int(row[tag + '_fixed_pass']), fixed.sum())
                    self.assertEqual(int(row[tag + '_yaw_with_pass']), fixed.any(1).sum())
                    self.assertLessEqual(fixed.sum(), int(row[tag + '_fixed_ik']))
                ok = bank['test/success/' + n]
                valid = bank['test/valid/' + n]
                self.assertEqual(ok.shape, (30, 3))
                self.assertFalse(ok[~valid].any())
                self.assertEqual(int(row['v2_ik']), valid.sum())
                self.assertEqual(int(row['v2_nominal']), ok[:, 0].sum())
                self.assertEqual(int(row['v2_perturbed']), ok[:, 1:].sum())
                self.assertEqual(int(row['v2_pass3']), ok.all(1).sum())
                self.assertGreaterEqual(int(row['pass3']) + int(row['refined_pass3']), 30)
