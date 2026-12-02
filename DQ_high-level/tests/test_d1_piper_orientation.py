"""Regression tests for the Piper pitch=90-degree observation singularity."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.d1_piper_orientation import integrate_rotation_vector, rotation_6d


class PiperOrientationTests(unittest.TestCase):
    def test_features_are_continuous_across_euler_singularity_and_quaternion_sign(self):
        rotations = Rotation.from_euler('xyz', [[0., 89.99, 0.], [0., 90.01, 0.]], degrees=True)
        q = torch.tensor(rotations.as_quat(), dtype=torch.float64)
        features = rotation_6d(q)
        self.assertLess(float((features[1] - features[0]).norm()), .001)
        torch.testing.assert_close(features, rotation_6d(-q))
        expected = np.concatenate((rotations.as_matrix()[:, :, 0], rotations.as_matrix()[:, :, 1]), axis=-1)
        np.testing.assert_allclose(features.numpy(), expected, atol=1e-12)

    def test_local_frame_axis_angle_actions_match_independent_rotation_composition(self):
        initial = Rotation.from_euler('xyz', [[0., 90., 0.], [60., 89.9, -130.]], degrees=True)
        delta = np.array([[.1, -.08, .03], [-.06, .04, -.1]])
        q = torch.tensor(initial.as_quat(), dtype=torch.float64)
        step = torch.tensor(delta, dtype=torch.float64)
        for _ in range(100):
            q = integrate_rotation_vector(q, step)
            initial = Rotation.from_rotvec(delta) * initial
        actual = Rotation.from_quat(q.numpy())
        self.assertLess(np.max((actual * initial.inv()).magnitude()), 1e-12)
        torch.testing.assert_close(q.norm(dim=-1), torch.ones(2, dtype=torch.float64))

    def test_zero_and_tiny_actions_are_finite(self):
        q = torch.tensor([[0., 1., 0., 0.]], dtype=torch.float64)
        for delta in (torch.zeros(1, 3, dtype=torch.float64), torch.full((1, 3), 1e-10, dtype=torch.float64)):
            result = integrate_rotation_vector(q, delta)
            self.assertTrue(bool(torch.isfinite(result).all()))
            self.assertLess(float((result - q).norm()), 1e-8)


if __name__ == '__main__':
    unittest.main()
