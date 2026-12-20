"""CPU contracts of the shipped Level02 Piper banks, independent of the GPU builder."""
import csv
import hashlib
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
    bank = V2
    config = CFG
    count = 26

    @classmethod
    def setUpClass(cls):
        asset = load_cfg(cls.config)['env']['asset']
        cls.v1 = ROOT / asset['shapeBank']
        cls.entries = conveyor_objects(asset['asset_multi'])

    def test_only_grasps_change(self):
        self.assertEqual(self.v1.name, 'inputs_v1.npz')
        self.assertEqual(len(self.entries), self.count)
        x, poses = load_shape_inputs(self.bank, list(self.entries), 8192)
        old, _ = load_shape_inputs(self.v1, list(self.entries), self.count)
        np.testing.assert_array_equal(old, x)
        np.testing.assert_array_equal(poses[:-self.count].numpy(), poses[self.count:].numpy())
        for name, pose in zip(self.entries, poses[:self.count].numpy()):
            self.assertEqual(len(np.unique(pose, axis=0)), 30, name)

    def test_physics_evidence_and_ik(self):
        c = np.asarray(load_d1_piper_spec().grasp_rotation_correction)
        with np.load(self.bank) as bank:
            with self.bank.with_suffix('.csv').open() as f:
                lifts = {row['object']: float(row.get('screen_lift_m', 0.12)) for row in csv.DictReader(f)}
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
                self.assertTrue(solve_paths(pose, lift=lifts[name])['valid'].all(), name)
                self.assertTrue((pose[:, 2, 2] < 0).all(), name)
                rest = Rotation.from_quat(entry['orientation']).as_matrix()
                np.testing.assert_allclose(obj[:, 2], np.tile(rest[2], (30, 1)), atol=1e-6)

    def test_held_out_report(self):
        with self.bank.with_suffix('.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['object'] for r in rows], list(self.entries))
        with np.load(self.bank) as bank:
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


class ExtendedBankTests(BankTests):
    bank = V2.with_name('inputs_v2_45.npz')
    config = CFG.with_name('DQ_teacher_d1_piper_shapes.yaml')
    count = 45

    def test_only_additional_objects_regenerated(self):
        with np.load(V2) as base, np.load(self.bank) as bank, np.load(self.v1) as old:
            self.assertEqual(bank['metadata/base_sha256'].item(), hashlib.sha256(V2.read_bytes()).hexdigest())
            for key in base.files:
                np.testing.assert_array_equal(base[key], bank[key], err_msg=key)
            names = [key[6:] for key in bank.files if key.startswith('grasp/')]
            self.assertCountEqual(names, self.entries)
            added = [n for n in names if 'grasp/' + n not in base.files]
            self.assertEqual(len(added), 19)
            for name in added:
                key = 'grasp/' + name
                self.assertFalse((bank[key][:, None] == old[key][None]).all(axis=(2, 3)).any(), name)

    def test_plates_report_both_lift_distances(self):
        with self.bank.with_suffix('.csv').open() as f, np.load(self.bank) as bank:
            for row in csv.DictReader(f):
                name = row['object']
                if name not in ('grey_plate', 'square_plate_1'):
                    self.assertEqual(float(row['screen_lift_m']), 0.12)
                    continue
                self.assertEqual(float(row['screen_lift_m']), 0.20)
                for tag in ('v1', 'v2'):
                    fixed = bank[f'extended/fixed/{tag}/{name}']
                    self.assertEqual(fixed.shape, (8, 30))
                    self.assertEqual(int(row[f'extended_{tag}_fixed_pass']), fixed.sum())
                    self.assertEqual(int(row[f'extended_{tag}_yaw_with_pass']), fixed.any(1).sum())


class ObliqueBankTests(BankTests):
    bank = V2.with_name('inputs_v3_45.npz')
    config = CFG.with_name('DQ_teacher_d1_piper_shapes.yaml')
    count = 45

    def test_oblique_tcp_at_level02_reset(self):
        correction = np.asarray(load_d1_piper_spec().grasp_rotation_correction)
        with np.load(self.bank) as bank:
            np.testing.assert_array_equal(bank['metadata/tilt_bounds_deg'], [31, 75])
            self.assertCountEqual([k[6:] for k in bank.files if k.startswith('grasp/')], self.entries)
            for name, entry in self.entries.items():
                # Level02 randomizes yaw only, so the angle to world down is invariant.
                rest = Rotation.from_quat(entry['orientation']).as_matrix()
                tcp = rest @ bank['grasp/' + name][:, :3, :3] @ correction
                tilt = np.degrees(np.arccos(np.clip(-tcp[:, 2, 2], -1, 1)))
                self.assertTrue(((tilt >= 31 - 1e-4) & (tilt <= 75 + 1e-4)).all(), name)
                np.testing.assert_allclose(tilt, bank['screen/tilt_deg/' + name], atol=1e-4, err_msg=name)

    def test_held_out_report(self):
        with self.bank.with_suffix('.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['object'] for r in rows], list(self.entries))
        with np.load(self.bank) as bank:
            for row in rows:
                name = row['object']
                self.assertGreater(float(row['screen_lift_m']), 0, name)
                for tag in ('v2', 'v3'):
                    fixed = bank[f'fixed/{tag}/{name}']
                    self.assertEqual(fixed.shape, (8, 30), name)
                    self.assertEqual(int(row[tag + '_fixed_pass']), fixed.sum(), name)


class DirectedTCPTests(unittest.TestCase):
    bank = V2.with_name('inputs_v3_45_xdown.npz')
    source = V2.with_name('inputs_v3_45_tcp.npz')

    @classmethod
    def setUpClass(cls):
        asset = load_cfg(ObliqueBankTests.config)['env']['asset']
        cls.entries = conveyor_objects(asset['asset_multi'])

    def test_preserve_contacts_and_point_tcp_x_below_belt_horizon(self):
        from tools.piper_mesh import orient_tcp_x_down

        _, _, frame, fixed = load_shape_inputs(self.bank, list(self.entries), 45,
                                               return_frame=True, return_tcp_x_down=True)
        self.assertEqual((frame, fixed), ('piper_tcp', True))
        with np.load(self.source) as old, np.load(self.bank) as new:
            self.assertEqual(new['metadata/source_sha256'].item(), hashlib.sha256(self.source.read_bytes()).hexdigest())
            self.assertFalse(any(k.startswith(('screen/', 'fixed/')) for k in new))
            for name, entry in self.entries.items():
                for prefix in ('width/', 'feature/'):
                    np.testing.assert_array_equal(old[prefix + name], new[prefix + name])
                before, after = old['grasp/' + name], new['grasp/' + name]
                predicted, changed = orient_tcp_x_down(before, entry)
                np.testing.assert_array_equal(predicted, after)
                np.testing.assert_array_equal(after[:, :, 2:], before[:, :, 2:])
                np.testing.assert_array_equal(after[~changed], before[~changed])
                np.testing.assert_array_equal(after[changed, :3, :2], -before[changed, :3, :2])
                self.assertFalse(orient_tcp_x_down(after, entry)[1].any())
                yaw = Rotation.from_euler('z', [0., 1.13, -2.38])
                rot = (yaw * Rotation.from_quat(entry['orientation'])).as_matrix()
                placed = rot[:, None] @ after[:, :3, :3]
                self.assertTrue((placed[..., 2, 0] <= 0).all(), name)

    def test_each_grasp_has_a_three_point_solution_without_finger_swap(self):
        with self.bank.with_suffix('.csv').open() as f, np.load(self.bank) as bank:
            rows = list(csv.DictReader(f))
            self.assertEqual([r['object'] for r in rows], list(self.entries))
            for row in rows:
                name = row['object']
                initial = bank['ik/initial/' + name]
                obj = Rotation.from_quat(initial[:, 3:]).as_matrix()
                world = bank['grasp/' + name].copy()
                world[:, :3] = obj @ world[:, :3]
                world[:, :3, 3] += initial[:, :3]
                self.assertTrue((world[:, 2, 0] <= 0).all(), name)
                sol = solve_paths(world, lift=float(row['lift_m']), allow_flip=False)
                self.assertFalse(sol['flip'].any(), name)
                self.assertTrue(sol['valid'].all(), name)
                step = np.abs(np.diff(sol['q'], axis=1)).max(2)
                self.assertTrue((step < [0.59, 0.83]).all(), name)
                for direction in ('down', 'up'):
                    mask = bank[f'ik/{direction}/{name}']
                    self.assertEqual(mask.shape, (30, 24))
                    self.assertEqual(int(row[direction + '_ik']), mask.sum())
                    self.assertEqual(int(row[direction + '_layouts']), mask.any(0).sum())
