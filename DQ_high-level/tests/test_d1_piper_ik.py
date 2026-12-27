"""Independent geometric and limit regressions for the Piper branch solver."""
import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.d1_piper_ik import PiperIK, matrix_to_quat, quat_to_matrix, rotation_vector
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

    def test_step_anchor_is_the_pose_of_the_previous_target(self):
        joints = torch.stack([self.home, self.ik.lower, self.ik.upper])
        position, quaternion = self.ik.step_anchor(joints)
        self.assert_pose(joints, position, quaternion)
        axes = np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.], [1., -2., 3.]])
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        angles = np.array([math.pi, -math.pi, math.pi-1e-7, -math.pi+1e-7])
        for dtype in (torch.float32, torch.float64):
            rotation = torch.tensor(Rotation.from_rotvec(axes*angles[:, None]).as_matrix(), dtype=dtype)
            quaternion = matrix_to_quat(rotation)
            torch.testing.assert_close(quaternion.norm(dim=-1), torch.ones_like(quaternion[:, 0]))
            torch.testing.assert_close(quat_to_matrix(quaternion), rotation)

    def test_bounded_step_uses_local_solution_when_wrist_branch_would_flip(self):
        # Continuing the current wrist by three degrees would put J4 two
        # degrees outside its limit. The other exact branch is ~180 deg away.
        prev = self.home.repeat(2, 1)
        prev[:, 3:] = prev.new_tensor([[126., 74., -132.], [-126., 74., 132.]]).deg2rad()
        desired = prev.clone()
        desired[:, 3] *= 129 / 126
        position, quat = self.ik.step_anchor(desired)
        rot = quat_to_matrix(quat)
        budget = prev.new_tensor([.14, .16])
        limited, raw = self.ik.step_target(position, quat, prev, budget, 'rebase')
        projected, same_raw = self.ik.step_target(position, quat, prev, budget, 'bounded')
        torch.testing.assert_close(raw, self.ik.solve(position, quat, prev))
        torch.testing.assert_close(same_raw, raw)
        torch.testing.assert_close(limited, prev+(raw-prev).clamp(-budget[:, None], budget[:, None]))
        self.assertTrue(((raw-prev).abs().amax(-1) > math.radians(170)).all())
        self.assertTrue((projected[:, 4] > 0).all())
        self.assertTrue((self.ik._error(projected, position, rot).norm(dim=1)
                         < self.ik._error(limited, position, rot).norm(dim=1)).all())
        # Compare batched active sets with two single-row legacy bounded solves.
        for i in range(len(prev)):
            local = copy.copy(self.ik)
            local.lower = torch.maximum(self.ik.lower, prev[i]-budget[i])
            local.upper = torch.minimum(self.ik.upper, prev[i]+budget[i])
            local.fallback_iterations = 2
            ref = local._bounded_refine(prev[i:i+1], position[i:i+1], rot[i:i+1])
            torch.testing.assert_close(projected[i], ref[0])

    def test_step_budget_and_repeated_probe_ik_are_row_local(self):
        ik = PiperIK()
        generator = torch.Generator().manual_seed(44)
        prev = ik.lower + (ik.upper-ik.lower)*torch.rand((96, 6), generator=generator)
        prev[:2] = torch.stack([ik.lower, ik.upper])
        base = prev.clone()
        desired = (prev + torch.randn(prev.shape, generator=generator)*.18).clamp(ik.lower, ik.upper)
        desired[::4] = prev[::4]
        p, quat = ik.step_anchor(desired)
        raw = ik.solve(p, quat, prev)
        saved = raw.clone()
        targets = []
        for budget in (.14, torch.tensor(.16)):
            out, ordinary = ik.step_target(p, quat, prev, budget, 'bounded')
            torch.testing.assert_close(ordinary, raw)
            fits = (raw-prev).abs().amax(-1) <= budget
            self.assertTrue(fits.any() and (~fits).any())
            self.assertTrue(torch.equal(out[fits], raw[fits]))
            self.assertTrue(((out >= ik.lower) & (out <= ik.upper)).all())
            self.assertTrue(((out-prev).abs() <= budget+1.e-6).all())
            old = ik._error(prev, p, quat_to_matrix(quat)).norm(dim=-1)
            new = ik._error(out, p, quat_to_matrix(quat)).norm(dim=-1)
            self.assertTrue((new[~fits] <= old[~fits]+1.e-6).all())
            targets.append(out)
        budgets = prev.new_tensor([.14, .16]).repeat_interleave(len(prev))
        together = ik.step_from_ik(p.repeat(2, 1), quat.repeat(2, 1), prev.repeat(2, 1),
                                   budgets, 'bounded', raw.repeat(2, 1))
        torch.testing.assert_close(together, torch.cat(targets))
        torch.testing.assert_close(ik.step_from_ik(p, quat, prev, 0., 'bounded', raw), prev)
        self.assertTrue(torch.equal(prev, base) and torch.equal(raw, saved))

    def test_step_handles_empty_probes_and_rejects_invalid_mode_or_budget(self):
        prev = self.home[None]
        p, quat = self.ik.step_anchor(prev)
        out, raw = self.ik.step_target(p[:0], quat[:0], prev[:0], prev.new_empty(0), 'bounded')
        self.assertEqual(out.shape, (0, 6))
        self.assertEqual(raw.shape, (0, 6))
        with self.assertRaises(ValueError):
            self.ik.step_from_ik(p, quat, prev, .14, 'invalid', prev)
        for budget in (-.1, float('nan'), torch.ones(2), torch.ones((1, 1))):
            with self.assertRaises(ValueError):
                self.ik.step_from_ik(p, quat, prev, budget, 'bounded', prev)


if __name__ == '__main__':
    unittest.main()
