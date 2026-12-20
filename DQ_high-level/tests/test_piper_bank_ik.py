"""CPU checks for the offline Piper grasp-bank path filter."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from tools.piper_bank_ik import solve_paths
from utils.d1_piper_robot import arm_forward_kinematics, load_d1_piper_spec


def downward(x=0.40, y=0.0, z=-0.09):
    t = np.diag([-1.0, 1.0, -1.0, 1.0])
    t[:3, 3] = [x, y, z]
    return t


class BankIKTests(unittest.TestCase):
    def test_approach_and_lift_fk_for_both_finger_assignments(self):
        t = downward()
        swap = np.diag([-1.0, -1.0, 1.0])
        other = t.copy()
        other[:3, :3] = t[:3, :3] @ swap
        tilted = downward(0.43, 0.03)
        tilted[:3, :3] = Rotation.from_euler('x', 0.3).as_matrix() @ t[:3, :3]
        poses = np.stack((t, other, tilted))
        result = solve_paths(poses, approach=0.045, lift=0.1)
        self.assertTrue(result['valid'].all())
        self.assertEqual(result['flip'][:2].tolist(), [False, True])
        directed = solve_paths(poses, approach=0.045, lift=0.1, allow_flip=False)
        self.assertFalse(directed['flip'].any())
        self.assertEqual(directed['valid'][:2].tolist(), [True, False])
        spec = load_d1_piper_spec()
        self.assertEqual(result['q'].dtype, np.float32)
        self.assertEqual(result['q'].shape, (3, 3, 6))
        self.assertTrue((result['q'] >= np.array(spec.lower[16:22]) - 1e-6).all())
        self.assertTrue((result['q'] <= np.array(spec.upper[16:22]) + 1e-6).all())
        for pose, q, flip in zip(poses, result['q'], result['flip']):
            expected_r = pose[:3, :3] @ swap if flip else pose[:3, :3]
            xyz = pose[:3, 3]
            targets = [xyz - 0.045 * expected_r[:, 2], xyz, xyz + [0.0, 0.0, 0.1]]
            for joints, target in zip(q, targets):
                p, rpy = arm_forward_kinematics(joints)
                np.testing.assert_allclose(p, target, atol=2e-6, rtol=0)
                np.testing.assert_allclose(
                    Rotation.from_euler('xyz', rpy).as_matrix(), expected_r, atol=2e-6, rtol=0
                )

    def test_entire_path_required_and_no_fallback(self):
        poses = np.stack([downward(), downward(x=1.3), downward(z=0.20)])
        result = solve_paths(poses)
        self.assertEqual(result['valid'].tolist(), [True, False, False])
        self.assertTrue(np.isfinite(result['q']).all())
        self.assertTrue((result['quality'][1:] == 0).all())
        self.assertTrue(0 < result['quality'][0] <= 1)
        self.assertTrue(solve_paths(poses[2:], approach=0, lift=0)['valid'][0])

    def test_invalid_and_empty_inputs(self):
        for bad in (
            np.zeros((1, 4, 4)),
            np.full((1, 4, 4), np.nan),
            np.diag([1.0, 1.0, -1.0, 1.0])[None],
            np.zeros((4, 4)),
        ):
            with self.assertRaises(ValueError):
                solve_paths(bad)
        self.assertEqual(solve_paths(np.empty((0, 4, 4)))['q'].shape, (0, 3, 6))
        with self.assertRaises(ValueError):
            solve_paths(downward()[None], approach=-0.04)


if __name__ == '__main__':
    unittest.main()
