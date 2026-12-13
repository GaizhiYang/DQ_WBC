"""Single-motor force, observation, and native-constraint guard checks on CPU.

Contact dynamics and mechanical coupling are verified by the GPU fixture and
teacher smoke tests. These tests check the physical coordinate contract without
importing Isaac Gym or replacing its solver with a model of our own.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from utils.d1_piper_gripper import (TENDON_NAME, configure_gripper_tendon,
                                   gripper_control_settings, gripper_motor_effort)
from utils.d1_piper_robot import load_d1_piper_spec


class ApertureMotorTests(unittest.TestCase):
    def test_force_obeys_virtual_work_for_arbitrary_finger_displacements(self):
        q = torch.tensor([[.02, -.02]], dtype=torch.float64)
        force = gripper_motor_effort(q, torch.zeros_like(q), torch.tensor([.07]), 50., 1.5, 10.)
        # 30 mm of aperture error yields 1.5 N of generalized effort. Compare
        # its work with actual work at the two joints, including asymmetric
        # displacements; this detects an incorrect factor of 1/2 or 2.
        displacement = torch.tensor([[.002, -.004], [.005, .001], [.003, .003]], dtype=torch.float64)
        actual_work = (force * displacement).sum(-1)
        expected_work = 1.5 * (displacement[:, 0] - displacement[:, 1])
        torch.testing.assert_close(actual_work, expected_work)
        velocity = torch.tensor([[.03, -.01]], dtype=torch.float64)
        self.assertAlmostEqual(float((force * velocity).sum()), 1.5 * .04, places=7)

    def test_common_mode_error_and_motion_do_not_activate_the_motor(self):
        # The passive transmission, not the aperture motor, restores c=q1+q2.
        q = torch.tensor([[.03, -.01], [.02, -.02], [.01, -.03]], dtype=torch.float64)
        dq = torch.tensor([[.7, .7], [-.8, -.8], [0., 0.]], dtype=torch.float64)
        force = gripper_motor_effort(q, dq, torch.full((3,), .04, dtype=q.dtype), 50., 1.5, 10.)
        torch.testing.assert_close(force, torch.zeros_like(q), atol=1e-14, rtol=0.)

    def test_spring_and_damping_are_summed_before_one_motor_limit(self):
        # P=20 N and D=-15 N must give +5 N, not clamp(P)+clamp(D)=0.
        q = torch.zeros(3, 2, dtype=torch.float64)
        dq = torch.tensor([[5., -5.], [0., 0.], [0., 0.]], dtype=q.dtype)
        target = torch.tensor([.4, 1., -1.], dtype=q.dtype)
        force = gripper_motor_effort(q, dq, target, 50., 1.5, 10.)
        torch.testing.assert_close(force, torch.tensor([[5., -5.], [10., -10.], [-10., 10.]], dtype=q.dtype))

    def test_batched_controller_preserves_batch_shape_and_finger_antisymmetry(self):
        q = torch.zeros(2, 3, 2, dtype=torch.float64)
        q[..., 0], q[..., 1] = .02, -.02
        target = torch.tensor([[.01, .04, .07], [.1, .04, 0.]], dtype=q.dtype)
        force = gripper_motor_effort(q, torch.zeros_like(q), target, 50., 1.5, 10.)
        self.assertEqual(force.shape, q.shape)
        self.assertEqual(force.dtype, q.dtype)
        torch.testing.assert_close(force[..., 0], torch.tensor([[-1.5, 0., 1.5], [3., 0., -2.]], dtype=q.dtype))
        torch.testing.assert_close(force.sum(-1), torch.zeros_like(target))


class GripperConfigurationTests(unittest.TestCase):
    def test_overrides_are_resolved_without_mutating_inputs(self):
        spec = load_d1_piper_spec()
        overrides = {'kp': 75., 'effortLimit': 8.}
        result = gripper_control_settings(overrides, spec)
        self.assertEqual(result['kp'], 75.)
        self.assertEqual(result['effortLimit'], 8.)
        self.assertEqual(result['kd'], spec.gripper_kd)
        self.assertEqual(result['couplingStiffness'], spec.tendon_stiffness)
        self.assertEqual(overrides, {'kp': 75., 'effortLimit': 8.})

    def test_invalid_gain_force_and_coupling_values_fail_before_simulation(self):
        spec = load_d1_piper_spec()
        for name in ('kp', 'kd', 'effortLimit', 'couplingStiffness', 'couplingDamping'):
            for value in (True, False, 0., -1., float('nan'), float('inf'), '10', None):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    gripper_control_settings({name: value}, spec)
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            gripper_control_settings({'fingerKp': 100.}, spec)

    def test_missing_wrong_or_unwritable_native_constraint_is_rejected(self):
        class GymStub:
            count, name, writable = 1, TENDON_NAME, True
            num_joints, coefficients = 2, [1., 1.]

            def get_asset_tendon_count(self, asset):
                return self.count

            def get_asset_tendon_name(self, asset, index):
                return self.name

            def get_asset_tendon_properties(self, asset):
                return [SimpleNamespace(num_joints=self.num_joints)]

            def get_asset_fixed_tendon_joint_name(self, asset, tendon, index):
                return ('gripper_joint1', 'gripper_joint2')[index]

            def get_asset_fixed_tendon_joint_coefficients(self, asset, tendon):
                return self.coefficients

            def set_asset_tendon_properties(self, asset, properties):
                self.properties = properties
                return self.writable

        gym = GymStub()
        for count, name in ((0, TENDON_NAME), (2, TENDON_NAME), (1, 'unrelated')):
            gym.count, gym.name = count, name
            with self.subTest(count=count, name=name), self.assertRaises(ValueError):
                configure_gripper_tendon(gym, object(), 100000., 100.)
        gym.count, gym.name, gym.writable = 1, TENDON_NAME, False
        gym.num_joints = 3
        with self.assertRaises(ValueError):
            configure_gripper_tendon(gym, object(), 100000., 100.)
        gym.num_joints, gym.coefficients = 2, [1., -1.]
        with self.assertRaises(ValueError):
            configure_gripper_tendon(gym, object(), 100000., 100.)
        gym.coefficients = [1., 1.]
        with self.assertRaises(RuntimeError):
            configure_gripper_tendon(gym, object(), 100000., 100.)
        gym.writable = True
        configure_gripper_tendon(gym, object(), 100000., 100.)
        props = gym.properties[0]
        self.assertTrue(props.is_fixed_limited)
        self.assertEqual((props.fixed_lower_limit, props.fixed_upper_limit, props.fixed_spring_rest_length), (0., 0., 0.))


def observation_methods():
    from utils.d1_piper_orientation import rotation_6d
    path = Path(__file__).resolve().parents[1] / 'envs/d1_piper_pickmulti.py'
    cls = next(node for node in ast.parse(path.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == 'D1PiperPickMulti')
    names = {'_compute_robot_obs', 'set_gripper'}
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    # All fixture poses are identity. Stub only frame arithmetic, which is
    # independently exercised by the object-pose/arm suites; execute the actual
    # production observation concatenation, DOF indexing and action mapping.
    zeros_rpy = lambda q: tuple(torch.zeros_like(q[:, 0]) for _ in range(3))
    namespace = dict(torch=torch, rotation_6d=rotation_6d, quat_apply=lambda q, v: v,
                     quat_rotate_inverse=lambda q, v: v, quat_conjugate=lambda q: q,
                     quat_mul=lambda q, r: r, euler_from_quat=zeros_rpy,
                     object_pose_in_arm_frame=lambda p, q, anchor, root: torch.cat((p-anchor, q), -1),
                     pose_to_rpy_observation=lambda p: torch.cat((p[:, :3], torch.zeros_like(p[:, :3])), -1))
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


METHODS = observation_methods()


class TeacherGripperInterfaceTests(unittest.TestCase):
    def test_teacher_observes_measured_width_in_old_slot_with_reordered_dofs_and_partial_ids(self):
        count = 3
        spec = load_d1_piper_spec()
        order = torch.arange(24).roll(7)
        q = torch.arange(count * 24, dtype=torch.float64).reshape(count, 24) / 1000.
        q[:, 22:] = torch.tensor([[.023, -.017], [.04, -.04], [.01, -.02]])
        dq = torch.arange(count * 24, dtype=q.dtype).reshape(count, 24) / 10.
        actual_q, actual_dq = torch.empty_like(q), torch.empty_like(dq)
        actual_q[:, order], actual_dq[:, order] = q, dq
        root = torch.zeros(count, 13, dtype=q.dtype)
        root[:, 6] = 1.
        env = SimpleNamespace(num_envs=count, device='cpu', robot_spec=spec,
                              arm_orientation_representation='rpy', compact_teacher_obs=False,
                              robot_joint_order=order, _dof_pos=actual_q, _dof_vel=actual_dq,
                              _robot_root_states=root, _cube_root_states=root.clone(),
                              ee_pos=root[:, :3].clone(), ee_orn=root[:, 3:7].clone(),
                              commands=torch.zeros(count, 3, dtype=q.dtype),
                              curr_ee_goal_cart=torch.zeros(count, 3, dtype=q.dtype),
                              curr_ee_goal_orn_rpy=torch.zeros(count, 3, dtype=q.dtype),
                              num_velocity_obs=0,
                              gripper_dof_pos=torch.tensor([[.05, -.05]]).repeat(count, 1))
        ids = torch.tensor([2, 0])
        obs = METHODS['_compute_robot_obs'](env, ids)
        self.assertEqual(obs.shape, (2, 74))
        torch.testing.assert_close(obs[:, 12:34], q[ids, :22])
        torch.testing.assert_close(obs[:, 34], q[ids, 22] - q[ids, 23])
        torch.testing.assert_close(obs[:, 35:37], q[ids, 22:])
        torch.testing.assert_close(obs[:, 37:59], dq[ids, :22] * .05)
        # A new command must not move the observed gripper before physics does.
        env.gripper_dof_pos.zero_()
        torch.testing.assert_close(METHODS['_compute_robot_obs'](env, ids), obs)
        env.arm_orientation_representation = 'rotation6d'
        env.curr_ee_goal_orn_quat = root[:, 3:7].clone()
        new_obs = METHODS['_compute_robot_obs'](env, ids)
        self.assertEqual(new_obs.shape, (2, 80))
        torch.testing.assert_close(new_obs[:, 15:37], q[ids, :22])
        torch.testing.assert_close(new_obs[:, 37], q[ids, 22] - q[ids, 23])
        torch.testing.assert_close(new_obs[:, 38:40], q[ids, 22:])
        identity_6d = q.new_tensor([1., 0., 0., 0., 1., 0.]).expand(2, -1)
        torch.testing.assert_close(new_obs[:, 9:15], identity_6d)
        torch.testing.assert_close(new_obs[:, -12:-6], identity_6d)

        env.compact_teacher_obs = True
        env.commands[:] = q.new_tensor([.4, .7, -.2])
        compact = METHODS['_compute_robot_obs'](env, ids)
        self.assertEqual(compact.shape, (2, 67 + 6))
        legs = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
        torch.testing.assert_close(compact[:, 15:27], q[ids][:, legs])
        torch.testing.assert_close(compact[:, 27:33], q[ids, 16:22])
        torch.testing.assert_close(compact[:, 33], q[ids, 22] - q[ids, 23])
        torch.testing.assert_close(compact[:, 34:56], dq[ids, :22] * .05)
        torch.testing.assert_close(compact[:, 56:58], env.commands[ids][:, [0, 2]])
        torch.testing.assert_close(compact[:, 58:], new_obs[:, 65:])

    def test_only_one_teacher_action_selects_bounded_aperture(self):
        commands = torch.tensor([-2., -1., 0., .5, 1., 2.])
        env = SimpleNamespace(robot_spec=load_d1_piper_spec(),
                              actions=torch.full((6, 9), 99.),
                              gripper_dof_pos=torch.zeros(6, 2))
        env.actions[:, 6] = commands
        METHODS['set_gripper'](env)
        torch.testing.assert_close(env.gripper_dof_pos[:, 0], torch.tensor([0., 0., .025, .0375, .05, .05]))
        torch.testing.assert_close(env.gripper_dof_pos.sum(-1), torch.zeros(6))


if __name__ == '__main__':
    unittest.main()
