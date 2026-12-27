"""CPU physical/control checks of the D1 methods, without importing Isaac Gym.

Extract only the production control methods from their AST. The gravity oracle
uses independent URDF forward kinematics and a finite difference of potential
energy; it does not reuse the production torque or robot FK implementation.
"""
import ast
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.d1_piper_robot import ASSET_PATH, load_d1_piper_spec


def quat_mul(a, b):
    vector = (a[..., 3:] * b[..., :3] + b[..., 3:] * a[..., :3]
              + torch.cross(a[..., :3], b[..., :3], dim=-1))
    scalar = a[..., 3:] * b[..., 3:] - (a[..., :3] * b[..., :3]).sum(-1, keepdim=True)
    return torch.cat((vector, scalar), dim=-1)


def quat_conjugate(q):
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


def quat_apply(q, vector):
    # Rotate using the quaternion product, independent of Gym's optimized formula.
    pure = torch.cat((vector, torch.zeros_like(vector[..., :1])), dim=-1)
    return quat_mul(quat_mul(q, pure), quat_conjugate(q))[..., :3]


def quat_from_euler_xyz(roll, pitch, yaw):
    r = torch.stack((torch.sin(roll / 2), torch.zeros_like(roll),
                     torch.zeros_like(roll), torch.cos(roll / 2)), -1)
    p = torch.stack((torch.zeros_like(pitch), torch.sin(pitch / 2),
                     torch.zeros_like(pitch), torch.cos(pitch / 2)), -1)
    y = torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw),
                     torch.sin(yaw / 2), torch.cos(yaw / 2)), -1)
    return quat_mul(quat_mul(y, p), r)


def production_methods():
    path = Path(__file__).resolve().parents[1] / 'envs/d1_piper_pickmulti.py'
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == 'D1PiperPickMulti')
    names = {'control_ik', '_arm_gravity_compensation', 'get_all_pos_targets', '_reward_arm_limit',
             '_previous_arm_target', 'arm_step_anchor',
             '_configure_robot_dof_properties', 'grasp_feedback_state'}
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in methods} != names:
        raise AssertionError('D1 production control methods changed; update the CPU harness')
    namespace = dict(torch=torch, F=F, gymapi=SimpleNamespace(DOF_MODE_EFFORT=3),
                     quat_mul=quat_mul, quat_apply=quat_apply,
                     quat_conjugate=quat_conjugate, quat_from_euler_xyz=quat_from_euler_xyz)
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


METHODS = production_methods()


class D1ActuatorUnitsTests(unittest.TestCase):
    def test_sim5_static_effort_is_never_written_as_gym_load_scaled_friction(self):
        spec = load_d1_piper_spec()
        names = tuple(reversed(spec.dof_names))
        env = SimpleNamespace(robot_spec=spec, dof_names=names)
        properties = np.ones(len(spec.dof_names), dtype=[('driveMode', 'i4')] +
                             [(field, 'f4') for field in
                              ('stiffness', 'damping', 'effort', 'velocity', 'friction', 'armature')])
        METHODS['_configure_robot_dof_properties'](env, properties)
        # Measured Sim 5 properties: [static effort, dynamic effort, viscous]
        # = [.589, 0, 0] on legs, [.01, 0, 0] on the arm/fingers. The legacy
        # Gym coefficient is NOT either of these nonzero efforts in Nm/N.
        self.assertAlmostEqual(spec.source_static_friction_effort[0], .589)
        self.assertAlmostEqual(spec.source_static_friction_effort[-1], .01)
        np.testing.assert_array_equal(properties['friction'], np.zeros(len(spec.dof_names)))
        np.testing.assert_array_equal(properties['stiffness'], np.zeros(len(spec.dof_names)))
        np.testing.assert_array_equal(properties['damping'], np.zeros(len(spec.dof_names)))
        self.assertEqual(properties['velocity'][names.index('FL_foot_joint')], 30.)
        self.assertEqual(properties['effort'][names.index('joint3')], 15.)


class UrdfPotentialEnergy:
    """Independent double-precision rigid transform/potential energy oracle."""
    def __init__(self):
        self.root = ET.parse(ASSET_PATH).getroot()
        self.links = {link.get('name'): link for link in self.root.findall('link')}
        self.by_child = {joint.find('child').get('link'): joint for joint in self.root.findall('joint')}
        self.bodies = list(self.links)
        self.arm_bodies = ['link%d' % i for i in range(1, 7)] + [
            'flange_link', 'end_effector', 'gripper_base', 'gripper_link', 'gripper_link1', 'gripper_link2']
        self.masses, self.com = [], []
        for name in self.arm_bodies:
            inertial = self.links[name].find('inertial')
            self.masses.append(float(inertial.find('mass').get('value')))
            origin = inertial.find('origin')
            self.com.append(self.vector(origin.get('xyz', '0 0 0')))

    @staticmethod
    def vector(value):
        return np.array([float(item) for item in value.split()])

    def transforms(self, joint_values, base_rpy):
        transforms, axes = {}, {}

        def visit(name):
            if name in transforms:
                return transforms[name]
            if name not in self.by_child:
                transform = np.eye(4)
                transform[:3, :3] = Rotation.from_euler('xyz', base_rpy).as_matrix()
            else:
                joint = self.by_child[name]
                origin = joint.find('origin')
                offset = np.eye(4)
                if origin is not None:
                    offset[:3, 3] = self.vector(origin.get('xyz', '0 0 0'))
                    offset[:3, :3] = Rotation.from_euler('xyz', self.vector(origin.get('rpy', '0 0 0'))).as_matrix()
                transform = visit(joint.find('parent').get('link')) @ offset
                if joint.get('type') != 'fixed':
                    axis = self.vector(joint.find('axis').get('xyz', '1 0 0'))
                    axes[joint.get('name')] = transform[:3, :3] @ axis
                    motion = np.eye(4)
                    value = joint_values.get(joint.get('name'), 0.)
                    if joint.get('type') == 'revolute':
                        motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
                    else:
                        motion[:3, 3] = axis * value
                    transform = transform @ motion
            transforms[name] = transform
            return transform

        for name in self.bodies:
            visit(name)
        return transforms, axes

    def potential(self, values, base_rpy):
        transforms, _ = self.transforms(values, base_rpy)
        return sum(mass * 9.81 * (transforms[name][:3, :3] @ com + transforms[name][:3, 3])[2]
                   for name, mass, com in zip(self.arm_bodies, self.masses, self.com))

    def environment(self, values, base_rpy):
        transforms, axes = self.transforms(values, base_rpy)
        env = SimpleNamespace(num_envs=1)
        # Deliberately permute actual simulator DOFs to test name-based selection.
        env.arm_ids = torch.tensor([17, 20, 16, 21, 18, 19])
        ids = [self.bodies.index(name) for name in self.arm_bodies]
        env._arm_gravity_body_ids = torch.tensor(ids)
        env._arm_joint_body_ids = torch.tensor([self.bodies.index('link%d' % i) for i in range(1, 7)])
        env._arm_body_masses = torch.tensor(self.masses, dtype=torch.float64)
        env._arm_body_com = torch.tensor(np.array(self.com), dtype=torch.float64)
        env._arm_gravity_acceleration = torch.tensor([0., 0., -9.81], dtype=torch.float64)
        env._rigid_body_pos = torch.tensor(np.array([transforms[n][:3, 3] for n in self.bodies])[None], dtype=torch.float64)
        env._rigid_body_rot = torch.tensor(np.array([
            Rotation.from_matrix(transforms[n][:3, :3]).as_quat() for n in self.bodies])[None], dtype=torch.float64)
        env.jacobian_whole = torch.zeros(1, len(self.bodies), 6, 31, dtype=torch.float64)
        for body, name in enumerate(self.bodies):
            ancestors = set()
            while name in self.by_child:
                joint = self.by_child[name]
                ancestors.add(joint.get('name'))
                name = joint.find('parent').get('link')
            for index in range(6):
                joint_name = 'joint%d' % (index + 1)
                if joint_name in ancestors:
                    env.jacobian_whole[0, body, 3:, env.arm_ids[index] + 6] = torch.tensor(axes[joint_name])
        return env


class D1ArmGravityTests(unittest.TestCase):
    def test_gravity_torque_matches_potential_gradient_for_real_urdf(self):
        oracle = UrdfPotentialEnergy()
        cases = [
            ((0., 1., -1.5, 0., .5, 0.), (0., 0., 0.)),
            ((.2, 1., -1.5, .1, .5, -.3), (.12, -.21, .3)),
            ((-.7, .6, -.9, .4, -.2, .8), (-.25, .18, -.4)),
        ]
        for pose, base_rpy in cases:
            with self.subTest(pose=pose, base_rpy=base_rpy):
                values = {'joint%d' % (i + 1): value for i, value in enumerate(pose)}
                actual = METHODS['_arm_gravity_compensation'](oracle.environment(values, base_rpy))[0].numpy()
                expected = []
                for index in range(6):
                    name = 'joint%d' % (index + 1)
                    plus, minus = dict(values), dict(values)
                    plus[name] += 1e-5
                    minus[name] -= 1e-5
                    expected.append((oracle.potential(plus, base_rpy) - oracle.potential(minus, base_rpy)) / 2e-5)
                np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)


class D1ArmTargetTests(unittest.TestCase):
    def environment(self, count=1):
        env = SimpleNamespace(num_envs=count, device='cpu', cfg={'env': {}}, sim_params=SimpleNamespace(dt=.005))
        env.arm_ids = torch.tensor([5, 1, 9, 4, 7, 0])
        env.finger_ids = torch.tensor([2, 3])
        env._dof_pos = torch.zeros(count, 12)
        env.dof_limits_lower = torch.full((12,), -10.)
        env.dof_limits_upper = torch.full((12,), 10.)
        env._arm_position_target = torch.zeros(count, 6)
        env.episode_counter = torch.zeros(count, dtype=torch.long)
        env._arm_target_episode = env.episode_counter.clone()
        env._robot_root_states = torch.zeros(count, 13)
        env._robot_root_states[:, 6] = 1.
        env.curr_ee_goal_cart = torch.zeros(count, 3)
        env.curr_ee_goal_orn_rpy = torch.zeros(count, 3)
        env.ee_pos = torch.zeros(count, 3)
        env.ee_orn = torch.tensor([[0., 0., 0., 1.]]).repeat(count, 1)
        env.gripper_dof_pos = torch.tensor([[.05, -.05]]).repeat(count, 1)
        env.update_roboinfo = lambda: setattr(env, 'arm_base', env._robot_root_states[:, :3].clone())
        env.control_ik = lambda error: torch.zeros(count, 6)
        env._piper_ik = SimpleNamespace(solve=lambda position, quaternion, reference: torch.zeros(count, 6))
        env._arm_ik_cache_step = None
        env.arm_step_control = 'legacy'
        env._previous_arm_target = lambda: METHODS['_previous_arm_target'](env)
        return env

    def call_target(self, env):
        # Deliberately stale world goals must be replaced by the current body-frame goal.
        return METHODS['get_all_pos_targets'](env, torch.full((env.num_envs, 3), -999.),
                                              torch.zeros(env.num_envs, 4))

    def test_feedback_measures_each_side_of_j5_only(self):
        env = self.environment(5)
        env.arm_limit_start_rad = math.radians(10.)
        j = env.arm_ids[4]
        env.dof_limits_lower[j], env.dof_limits_upper[j] = -1., 1.
        env._dof_pos.fill_(10.)  # Other joints at their limits must have no effect.
        env._dof_pos[:, j] = torch.tensor([-1.1, -1. + math.radians(5), 0., 1. - math.radians(2.5), 1.1])
        env._robot_root_states[:, 3:7] = torch.randn(5, 4)
        env.ee_orn = torch.randn(5, 4)
        base, tcp, proximity = METHODS['grasp_feedback_state'](env)
        torch.testing.assert_close(base, env._robot_root_states[:, 3:7])
        torch.testing.assert_close(tcp, env.ee_orn)
        torch.testing.assert_close(proximity, torch.tensor([[1., 0.], [.5, 0.], [0., 0.], [0., .75], [0., 1.]]))

    def test_arm_limit_uses_measured_six_joints_both_stops_and_sums(self):
        env = self.environment(7)
        env.arm_limit_start_rad = math.radians(10.)
        spec = load_d1_piper_spec()
        ids = env.arm_ids  # Deliberately interleaved with non-arm DOFs.
        lo, hi = torch.tensor(spec.lower[16:22]), torch.tensor(spec.upper[16:22])
        env.dof_limits_lower[ids], env.dof_limits_upper[ids] = lo, hi
        env._dof_pos.fill_(10.)  # Legs, wheels and gripper at their stops.
        env._dof_pos[:, ids] = (lo + hi) / 2
        env._arm_position_target[:] = hi
        for i in range(6):
            env._dof_pos[i + 1, ids[i]] = (lo[i] + math.radians(5.) if i % 2
                                            else hi[i] - math.radians(5.))
        cost, active = METHODS['_reward_arm_limit'](env)
        torch.testing.assert_close(-.1 * cost, torch.tensor([0.] + [-.025] * 6))
        torch.testing.assert_close(active, torch.tensor([0.] + [1.] * 6))
        env._dof_pos[0, ids] = lo
        env._dof_pos[1, ids] = hi + .001
        env._dof_pos[2, ids] = lo + math.radians(10.)
        cost, _ = METHODS['_reward_arm_limit'](env)
        torch.testing.assert_close(cost[:3], torch.tensor([6., 6., 0.]))

    def test_arm_limit_reward_allows_ik_targets_at_the_physical_stops(self):
        env = self.environment(2)
        env.arm_limit_start_rad = math.radians(10.)
        env.cfg['env']['hybridGrasp'] = {'enabled': True}
        env.cfg['reward'] = {'scales': {'arm_limit': -.1}}
        env._arm_position_target[0] = env.dof_limits_lower[env.arm_ids]
        env._arm_position_target[1] = env.dof_limits_upper[env.arm_ids]
        solutions = env._arm_position_target.clone()
        env._piper_ik.solve = lambda *args: solutions.clone()
        target = self.call_target(env)
        torch.testing.assert_close(target[:, env.arm_ids], solutions, rtol=0, atol=0)
        torch.testing.assert_close(target[:, env.finger_ids], env.gripper_dof_pos)

    def test_quaternion_goal_overrides_legacy_rpy_without_euler_roundtrip(self):
        env = self.environment()
        captured = []
        env._piper_ik.solve = lambda pos, quat, ref: (captured.append(quat.clone()) or torch.zeros(1, 6))
        for degrees in (0., 1e-5, 179., 180., 181., 359.):
            env.curr_ee_goal_orn_rpy[:, 0] = 1.234  # Stale compatibility value.
            angle = math.radians(degrees)/2
            env.curr_ee_goal_orn_quat = torch.tensor([[0., math.sin(angle), 0., math.cos(angle)]])
            self.call_target(env)
            torch.testing.assert_close(captured[-1], env.curr_ee_goal_orn_quat)
            torch.testing.assert_close(env.ee_goal_global_orn_quat, env.curr_ee_goal_orn_quat)

    def test_branch_solution_is_cached_only_within_one_teacher_step(self):
        env = self.environment()
        env.global_step_counter = 0
        captured = []
        env._piper_ik.solve = lambda pos, quat, ref: (captured.append(pos.clone()) or torch.ones(1, 6))
        self.call_target(env)
        self.call_target(env)
        self.assertEqual(len(captured), 1)
        torch.testing.assert_close(env._arm_position_target, torch.full((1, 6), .01))
        env.global_step_counter += 1
        self.call_target(env)
        self.assertEqual(len(captured), 2)
        env._arm_ik_cache_step = None  # Explicit reset / new diagnostic goal.
        self.call_target(env)
        self.assertEqual(len(captured), 3)

    def test_reset_anchor_and_each_substep_match_supervision_budget(self):
        from utils.d1_piper_ik import PiperIK
        from utils.d1_piper_orientation import integrate_rotation_vector
        for mode in ('rebase', 'bounded'):
            env = self.environment(2)
            env.arm_step_control = mode
            env.global_step_counter, env.dt = 1, .02
            env.cfg['env']['armMaxJointTargetVelocity'] = .75
            ik = env._piper_ik = PiperIK()
            env.dof_limits_lower[env.arm_ids], env.dof_limits_upper[env.arm_ids] = ik.lower, ik.upper
            mid = (ik.lower + ik.upper) / 2.
            env._arm_position_target[:] = mid
            env._dof_pos[:, env.arm_ids] = mid + .1
            env.episode_counter[0] += 1
            expect = torch.stack((mid + .1, mid))
            for period in (7, 8):
                env.control_freq_low = period
                start, pos, quat = METHODS['arm_step_anchor'](env)
                torch.testing.assert_close(start, expect)
                env.curr_ee_goal_cart = pos + torch.tensor([-.02, .02, .02])
                env.curr_ee_goal_orn_quat = integrate_rotation_vector(quat, torch.full_like(pos, .06))
                request = env.curr_ee_goal_cart.clone()
                goal, raw = ik.step_target(request, env.curr_ee_goal_orn_quat, start,
                                           period * .02 * .75, mode)
                last = start
                for i in range(4 * period):
                    self.call_target(env)
                    if i == 0:
                        cached = env._arm_step_solution
                    self.assertIs(cached, env._arm_step_solution)
                    current = env._arm_position_target.clone()
                    self.assertLessEqual(float((current - last).abs().max()), .005 * .75 + 1.e-6)
                    last = current
                torch.testing.assert_close(last, goal, atol=5.e-6, rtol=0.)
                torch.testing.assert_close(env._arm_step_start, start)
                torch.testing.assert_close(env._arm_ik_solution, raw)
                torch.testing.assert_close(env.curr_ee_goal_cart, request)
                expect = goal
                env.global_step_counter += 1

    def test_target_slews_from_previous_command_and_reset_only_reseeds_its_row(self):
        env = self.environment(2)
        env._piper_ik.solve = lambda pos, quat, ref: env._dof_pos[:, env.arm_ids]+1.
        self.call_target(env)
        torch.testing.assert_close(env._arm_position_target, torch.full((2, 6), .005))
        env._dof_pos[:, env.arm_ids] = .5
        target = self.call_target(env)
        torch.testing.assert_close(env._arm_position_target, torch.full((2, 6), .010))
        env.episode_counter[0] += 1
        target = self.call_target(env)
        torch.testing.assert_close(env._arm_position_target[0], torch.full((6,), .505))
        torch.testing.assert_close(env._arm_position_target[1], torch.full((6,), .015))
        torch.testing.assert_close(target[:, env.finger_ids], env.gripper_dof_pos)
        self.assertIs(target, env._d1_position_targets)

    def test_body_relative_goal_is_reconstructed_after_base_translation_and_yaw(self):
        env = self.environment()
        env.curr_ee_goal_cart[:, 0] = 1.
        captured = []
        env._piper_ik.solve = lambda pos, quat, ref: (captured.append(pos.clone()) or torch.zeros(1, 6))
        self.call_target(env)
        torch.testing.assert_close(env.ee_goal_global_cart, torch.tensor([[1., 0., 0.]]))
        env._robot_root_states[:, :3] = torch.tensor([2., 3., .4])
        env._robot_root_states[:, 3:7] = torch.tensor([0., 0., math.sqrt(.5), math.sqrt(.5)])
        self.call_target(env)
        torch.testing.assert_close(env.ee_goal_global_cart, torch.tensor([[2., 4., .4]]))
        torch.testing.assert_close(captured[-1], env.curr_ee_goal_cart)

    def test_damped_ik_selects_named_arm_columns_with_floating_base_offset(self):
        env = self.environment()
        env.gripper_idx = 1
        env.jacobian_whole = torch.zeros(1, 2, 6, 18)
        env.jacobian_whole[0, 1, :, env.arm_ids + 6] = torch.eye(6)
        delta = torch.arange(1., 7.).reshape(1, 6, 1)
        actual = METHODS['control_ik'](env, delta)
        torch.testing.assert_close(actual, delta[..., 0] / (1. + .02 ** 2))


if __name__ == '__main__':
    unittest.main()
