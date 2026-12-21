"""CPU checks of the shipped V4 bank, using its saved trials and URDF kinematics."""
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from tools.piper_mixed import _recover_layouts, preselect, spread
from utils.config import load_cfg
from utils.conveyor import conveyor_objects
from utils.d1_piper_ik import PiperIK
from utils.d1_piper_robot import load_d1_piper_spec
from utils.grasp_candidates import load_shape_inputs


DATA = Path(__file__).resolve().parents[1] / 'data'
BANK = DATA / 'asset/d1_shapes'
V4 = BANK / 'inputs_v4_45.npz'


def entries(suffix):
    cfg = load_cfg(DATA / f'cfg/DQ_teacher_d1_piper_shapes{suffix}.yaml')
    return conveyor_objects(cfg['env']['asset']['asset_multi'])


class MixedBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.objects = entries('')
        cls.bank = np.load(V4, allow_pickle=False)
        cls.addClassCleanup(cls.bank.close)

    def screen(self, name, key, shape=(30,)):
        value = self.bank[f'screen/{key}/{name}']
        self.assertEqual(value.shape, shape, key)
        self.assertTrue(np.isfinite(value).all(), key)
        return value

    def test_teacher_loads_both_object_sets_with_fixed_tcp(self):
        self.assertEqual(self.bank['metadata/version'].item(), 'v4_mixed')
        self.assertCountEqual([k[6:] for k in self.bank.files if k.startswith('grasp/')], self.objects)
        with np.load(BANK / 'inputs_v2_45.npz', allow_pickle=False) as v2:
            for count, objects in ((45, self.objects), (26, entries('26'))):
                self.assertEqual(len(objects), count)
                features, poses, frame, fixed = load_shape_inputs(
                    V4, list(objects), 2 * count, return_frame=True, return_tcp_x_down=True)
                self.assertEqual((frame, fixed), ('piper_tcp', True))
                np.testing.assert_array_equal(features, np.concatenate([v2['feature/' + n] for n in objects]))
                expected = np.stack([self.bank['grasp/' + n] for n in objects])
                np.testing.assert_array_equal(poses.numpy(), np.concatenate([expected, expected]))

    def test_zero_based_provenance_and_finger_order(self):
        correction = np.asarray(load_d1_piper_spec().grasp_rotation_correction)
        with np.load(BANK / 'inputs_v2_45.npz', allow_pickle=False) as v2, \
                np.load(BANK / 'inputs_v3_45_xdown.npz', allow_pickle=False) as v3:
            for name, entry in self.objects.items():
                with self.subTest(name=name):
                    key = 'grasp/' + name
                    poses = self.bank[key]
                    self.assertEqual(len(np.unique(poses, axis=0)), 30)
                    self.assertTrue((spread(poses)[np.triu_indices(30, 1)] >= 1).all())
                    version, index = (self.bank[f'source/{k}/{name}'] for k in ('bank', 'index'))
                    for a in (version, index):
                        self.assertEqual(a.shape, (30,))
                        self.assertIn(a.dtype.kind, 'iu')
                    self.assertTrue(np.isin(version, (2, 3, 4)).all())
                    self.assertTrue((index >= 0).all())
                    self.assertEqual(len(set(zip(version, index))), 30)
                    # V2 stored the sampler axes. V3 XDown already uses the fixed Piper axes.
                    rest = Rotation.from_quat(entry['orientation']).as_matrix()
                    converted = v2[key]
                    converted[:, :3, :3] = converted[:, :3, :3] @ correction
                    up = (rest @ converted[:, :3, :3])[:, 2, 0] > 0
                    converted[up, :3, :2] *= -1
                    for number, source in ((2, converted), (3, v3[key])):
                        mask = version == number
                        self.assertTrue((index[mask] < 30).all())
                        np.testing.assert_array_equal(poses[mask], source[index[mask]])
                    # Level02 varies yaw, preserving the vertical component of each axis.
                    world = rest @ poses[:, :3, :3]
                    self.assertTrue((world[:, 2, 0] <= 1e-6).all())
                    self.assertFalse(self.screen(name, 'flip').any())
                    tilt = np.degrees(np.arccos(np.clip(-world[:, 2, 2], -1., 1.)))
                    np.testing.assert_allclose(self.screen(name, 'tilt_deg'), tilt, atol=0.03)

    def test_each_trial_passes_the_physics_thresholds(self):
        # Recompute the simulator's pass criteria on all three archived trials.
        for name in self.objects:
            with self.subTest(name=name):
                self.assertTrue(self.screen(name, 'success', (30, 3)).all())
                self.assertFalse(self.screen(name, 'bad', (30, 3)).any())
                for key, low in (('hold', .075), ('contact', .60), ('hold_width', .0015)):
                    self.assertTrue((self.screen(name, key, (30, 3)) > low).all(), key)
                for key, high in (('drift', .018), ('pushed', .04), ('error', .03)):
                    values = self.screen(name, key, (30, 3))
                    self.assertTrue(((values >= 0) & (values < high)).all(), key)
                coverage = self.screen(name, 'coverage')
                self.assertTrue(((coverage > 0) & (coverage <= 1)).all())

    def test_saved_joints_reach_all_three_targets_with_five_degrees_clearance(self):
        arm = PiperIK(device='cpu', dtype=torch.float64)
        for name, entry in self.objects.items():
            with self.subTest(name=name):
                initial = self.screen(name, 'initial', (30, 7))
                obj = Rotation.from_quat(initial[:, 3:]).as_matrix()
                rest = Rotation.from_quat(entry['orientation']).as_matrix()
                np.testing.assert_allclose(obj[:, 2], np.tile(rest[2], (30, 1)), atol=1e-6)
                tcp = obj @ self.bank['grasp/' + name][:, :3]
                center = tcp[:, :, 3] + initial[:, :3]
                lift = self.screen(name, 'lift_m', ()).item()
                self.assertGreater(lift, 0.)
                targets = np.stack([center - .06 * tcp[:, :, 2], center, center + [0., 0., lift]], axis=1)

                q = self.screen(name, 'q', (30, 3, 6)).astype(np.float64)
                delta = np.abs(np.diff(q, axis=1)).max(axis=2)
                self.assertTrue((delta < [.59, .83]).all())
                gap = np.minimum(q - arm.lower.numpy(), arm.upper.numpy() - q)
                margin = np.degrees(gap.min(axis=(1, 2)))
                self.assertTrue((margin >= 5.).all())
                np.testing.assert_allclose(self.screen(name, 'margin_deg'), margin, atol=1e-5)
                xyz, rot = arm.forward(torch.from_numpy(q))
                self.assertLessEqual(np.linalg.norm(xyz.numpy() - targets, axis=-1).max(), .001)
                delta_r = rot.numpy() @ tcp[:, None, :, :3].swapaxes(-1, -2)
                error = Rotation.from_matrix(delta_r.reshape(-1, 3, 3)).magnitude()
                self.assertLessEqual(error.max(), .01)


class MixedSelectionTests(unittest.TestCase):
    def test_prescreen_prioritizes_single_source_layout(self):
        # Only V2 pose zero covers layout zero. Every other grasp covers layout one.
        good = np.ones((2, 60), bool)
        good[0, 1:] = False
        good[1, 0] = False
        selected = preselect(good, np.ones((60, 60)))
        self.assertEqual(len(set(selected)), 30)
        self.assertEqual((selected < 30).sum(), 15)
        self.assertIn(0, selected)

    def test_new_grasp_can_only_replace_redundant_coverage(self):
        kept = list(range(30))
        good = np.zeros((3, 61), bool)
        good[0, 0] = True
        good[1, 1:30] = True
        good[2, 60] = True
        gap = np.ones((61, 61))
        gap[60, 0] = gap[0, 60] = .5
        _recover_layouts(kept, list(range(30)), good, gap)
        self.assertEqual(kept, list(range(30)))  # Replacing slot zero would lose a layout.
        gap[60, 0] = gap[0, 60] = 1.5
        _recover_layouts(kept, list(range(30)), good, gap)
        self.assertIn(60, kept)
        self.assertTrue(good[:, kept].any(1).all())


if __name__ == '__main__':
    unittest.main()
