"""Independent geometric and limit regressions for the Piper branch solver."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.d1_piper_ik import PiperIK, quat_to_matrix, rotation_vector
from utils.d1_piper_robot import arm_forward_kinematics, load_d1_piper_spec


class PiperIKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_d1_piper_spec()
        cls.ik = PiperIK(dtype=torch.float64)
        cls.home = torch.tensor(cls.spec.default_q[16:22], dtype=torch.float64)

    def assert_pose(self, q, xyz, quat, atol=2e-6):
        # Uses the separate standard-library URDF transform implementation.
        for row, position, rotation in zip(q.numpy(), xyz.numpy(), quat.numpy()):
            actual_xyz, actual_rpy = arm_forward_kinematics(row)
            np.testing.assert_allclose(actual_xyz, position, atol=atol, rtol=0)
            expected = Rotation.from_quat(rotation)
            actual = Rotation.from_euler('xyz', actual_rpy)
            self.assertLess((expected*actual.inv()).magnitude(), atol)
        self.assertTrue((q >= self.ik.lower).all())
        self.assertTrue((q <= self.ik.upper).all())

    def test_side_pose_recovers_reachable_wrist_branch_from_old_stuck_limits(self):
        xyz = torch.tensor([[.35, .15, .10]], dtype=torch.float64)
        quat = torch.tensor(Rotation.from_euler('xyz', [[0, math.pi/2, 0]]).as_quat())
        reference = self.home[None].clone()
        reference[:, 3] = self.ik.lower[3]
        reference[:, 5] = self.ik.upper[5]
        q = self.ik.solve(xyz, quat, reference)
        self.assert_pose(q, xyz, quat)
        self.assertGreater(q[0, 3].item(), .7)
        self.assertLess(q[0, 5].abs().item(), .1)

    def test_j6_reaches_both_sides_beyond_120_degrees(self):
        self.assertAlmostEqual(self.ik.lower[5].item(), -math.radians(170))
        self.assertAlmostEqual(self.ik.upper[5].item(), math.radians(170))
        target = self.home.repeat(2, 1)
        target[:, 5] = target.new_tensor([-math.radians(160), math.radians(160)])
        poses = [arm_forward_kinematics(row) for row in target.numpy()]
        xyz = torch.tensor([p for p, _ in poses], dtype=torch.float64)
        quat = torch.tensor(Rotation.from_euler('xyz', [r for _, r in poses]).as_quat())
        reference = target.clone()
        reference[:, 5] *= 119 / 160
        actual = self.ik.solve(xyz, quat, reference)
        self.assert_pose(actual, xyz, quat)
        torch.testing.assert_close(actual[:, 5], target[:, 5], atol=2e-6, rtol=0)

    def test_reachable_random_poses_preserve_limits_and_solve_all_branches(self):
        rng = np.random.default_rng(20261201)
        source = rng.uniform(self.ik.lower.numpy()+.005, self.ik.upper.numpy()-.005, (160, 6))
        poses = [arm_forward_kinematics(q) for q in source]
        xyz = torch.tensor(np.array([v[0] for v in poses]))
        quat = torch.tensor(Rotation.from_euler('xyz', np.array([v[1] for v in poses])).as_quat())
        q = self.ik.solve(xyz, quat, self.home.expand(len(source), -1))
        self.assert_pose(q, xyz, quat)

    def test_straight_wrist_preserves_continuous_joint_split(self):
        q = self.home[None].clone()
        q[:, 3], q[:, 4], q[:, 5] = .7, 0., -.4
        position, rpy = arm_forward_kinematics(q[0].numpy())
        xyz = torch.tensor([position], dtype=torch.float64)
        quat = torch.tensor(Rotation.from_euler('xyz', [rpy]).as_quat())
        actual = self.ik.solve(xyz, quat, q)
        self.assert_pose(actual, xyz, quat)
        torch.testing.assert_close(actual, q, atol=2e-6, rtol=0)

    def test_quaternion_sign_does_not_change_branch(self):
        xyz = torch.tensor([[.35, 0., .05]], dtype=torch.float64)
        quat = torch.tensor(Rotation.from_euler('xyz', [[0, math.pi, 0]]).as_quat())
        first = self.ik.solve(xyz, quat, self.home[None])
        second = self.ik.solve(xyz, -quat, self.home[None])
        torch.testing.assert_close(first, second)
        self.assert_pose(first, xyz, quat)

    def test_unreachable_goal_has_finite_bounded_solution_and_improves_pose(self):
        xyz = torch.tensor([[2., 0., 0.], [.35, 0., .1], [-2., 1., -2.]], dtype=torch.float64)
        quat = torch.tensor(Rotation.from_euler('xyz', [[0, math.pi/2, 0]]*3).as_quat())
        reference = self.home.expand(3, -1)
        q = self.ik.solve(xyz, quat, reference)
        self.assertTrue(torch.isfinite(q).all())
        self.assertTrue((q >= self.ik.lower).all())
        self.assertTrue((q <= self.ik.upper).all())
        rotation = quat_to_matrix(quat)
        old = self.ik._error(reference, xyz, rotation).square().sum(-1)
        new = self.ik._error(q, xyz, rotation).square().sum(-1)
        self.assertTrue((new <= old+1e-10).all())

    def test_urdf_jacobian_matches_independent_position_finite_difference(self):
        q = self.home[None].clone()
        q[0] += q.new_tensor([.2, .1, -.15, .3, -.2, .1])
        position, rotation, jac = self.ik.forward(q, jacobian=True)
        epsilon = 1e-6
        expected = []
        for index in range(6):
            plus, minus = q[0].numpy().copy(), q[0].numpy().copy()
            plus[index] += epsilon
            minus[index] -= epsilon
            pp, rp = arm_forward_kinematics(plus)
            pm, rm = arm_forward_kinematics(minus)
            linear = (np.array(pp)-pm)/(2*epsilon)
            angular = (Rotation.from_euler('xyz', rp)*Rotation.from_euler('xyz', rm).inv()).as_rotvec()/(2*epsilon)
            expected.append(np.r_[linear, angular])
        np.testing.assert_allclose(jac[0].numpy(), np.array(expected).T, atol=1e-8, rtol=1e-8)

    def test_rotation_log_handles_zero_and_pi(self):
        angles = np.array([0., 1e-8, 1., math.pi-1e-8, math.pi])
        axes = np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.], [1., 2., 3.], [-1., 2., 1.]])
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        matrix = torch.tensor(Rotation.from_rotvec(angles[:, None]*axes).as_matrix())
        result = rotation_vector(matrix).numpy()
        reconstructed = Rotation.from_rotvec(result).as_matrix()
        np.testing.assert_allclose(reconstructed, matrix.numpy(), atol=1e-9)


if __name__ == '__main__':
    unittest.main()
