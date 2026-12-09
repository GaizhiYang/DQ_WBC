"""CPU numerical parity for the D1 reference teacher's observation/action boundary.

No simulator is imported. Execute the production methods with real vendored
quaternion kernels and compare frames against independent SciPy rotations.
When the reference checkout is available, also execute its observation kernel.
"""
import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path(os.environ.get('DQ_REFERENCE_REPO', '/root/gpufree-data/DQ_WBC'))


def functions(path, names, namespace):
    selected = [node for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in selected:
        node.decorator_list = []
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), namespace)


def load_interface():
    ns = {'torch': torch, 'Tensor': torch.Tensor}
    from utils.d1_piper_robot import resolve_arm_target_frame
    ns['resolve_arm_target_frame'] = resolve_arm_target_frame
    functions(ROOT.parent / 'third_party/isaacgym/python/isaacgym/torch_utils.py',
              {'quat_apply', 'quat_rotate_inverse', 'quat_mul', 'quat_conjugate',
               'euler_from_quat', 'quat_from_euler_xyz', 'quat_to_euler_zyx'}, ns)
    functions(ROOT / 'utils/object_pose.py',
              {'object_pose_in_arm_frame', 'pose_to_rpy_observation'}, ns)
    class ResetBase:
        def _init_tensors(self):
            self.curr_ee_goal_cart.zero_()
            self.curr_ee_goal_orn_rpy.zero_()

        def _setup_obs_and_action_info(self):
            self.cfg['env']['numObservations'] = 100
            self.cfg['env']['img_numObservations'] = 100

        def _reset_envs(self, ids):
            self._compute_observations(ids)
            # The shared implementation restores its B1 orientation afterward.
            self.curr_ee_goal_orn_rpy[ids] = self.curr_ee_goal_orn_rpy.new_tensor([np.pi / 2, 0., 0.])
            if hasattr(self, 'episode_counter'):
                self.episode_counter[ids] += 1

        def pre_physics_step(self, actions):
            self.curr_ee_goal_cart += actions[:, :3]
            self.update_roboinfo()
            root_q = self._robot_root_states[:, 3:7]
            goal = ns['quat_apply'](root_q, self.curr_ee_goal_cart) + self.arm_base
            local_quat = ns['quat_from_euler_xyz'](*self.curr_ee_goal_orn_rpy.unbind(-1))
            return goal, ns['quat_mul'](root_q, local_quat)

    ns['ResetBase'] = ResetBase
    path = ROOT / 'envs/d1_piper_pickmulti.py'
    cls = next(n for n in ast.parse(path.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'D1PiperPickMulti')
    cls.bases = [ast.Name(id='ResetBase', ctx=ast.Load())]
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in
                {'_compute_robot_obs', 'set_gripper', '_grasp_observation_rpy', '_reset_envs',
                 '_setup_obs_and_action_info', 'get_all_pos_targets', 'update_roboinfo', '_init_tensors',
                 'pre_physics_step'}]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), 'exec'), ns)
    return ns


NS = load_interface()


def fixture(reference=True):
    env = NS['D1PiperPickMulti']()
    env.cfg = {'env': {'referenceBaseline': reference}}
    env.num_envs, env.device = 3, 'cpu'
    env.arm_orientation_representation = 'rpy'
    env.robot_spec = SimpleNamespace(arm_base_position=(.2, .04, .1),
                                    gripper_open=(.05, -.05),
                                    initial_ee_position=(.4, 0., .2),
                                    initial_ee_rpy=(0., np.pi / 2, 0.))
    root = torch.zeros(3, 13, dtype=torch.float64)
    root[:, :3] = torch.tensor([[1., 2., .45], [-2., .3, .45], [.4, -1., .45]])
    angles = np.array([[.25, -.35, .8], [-.3, .1, -1.2], [.1, .3, 2.]])
    root[:, 3:7] = torch.from_numpy(Rotation.from_euler('xyz', angles).as_quat())
    env._robot_root_states = root
    env.base_yaw_quat = torch.from_numpy(Rotation.from_euler('z', angles[:, 2]).as_quat())
    env._cube_root_states = root.clone()
    env._cube_root_states[:, :3] += torch.tensor([.9, -.4, .3])
    env._cube_root_states[:, 3:7] = torch.from_numpy(Rotation.from_euler('xyz', angles + .15).as_quat())
    env.ee_pos = root[:, :3] + torch.tensor([.3, .2, .4])
    env.ee_orn = root[:, 3:7].clone()
    env.robot_joint_order = torch.arange(24)
    env._dof_pos = torch.arange(72, dtype=torch.float64).reshape(3, 24) / 100
    env._dof_vel = env._dof_pos / 10
    env.commands = torch.arange(9, dtype=torch.float64).reshape(3, 3) / 10
    env.curr_ee_goal_cart = torch.full((3, 3), .3, dtype=torch.float64)
    env.curr_ee_goal_orn_rpy = torch.full((3, 3), -.2, dtype=torch.float64)
    env.num_velocity_obs = 0
    return env


def control_fixture(reference=True):
    env = fixture(reference)
    env.arm_ids, env.finger_ids = torch.arange(16, 22), torch.arange(22, 24)
    env.dof_limits_lower = torch.full((24,), -5., dtype=torch.float64)
    env.dof_limits_upper = -env.dof_limits_lower
    env.episode_counter = torch.zeros(3, dtype=torch.long)
    env._arm_target_episode = env.episode_counter.clone()
    env._arm_position_target = env._dof_pos[:, env.arm_ids].clone()
    env.gripper_dof_pos = env._dof_pos[:, env.finger_ids].clone()
    env.sim_params = SimpleNamespace(dt=.005)
    env.global_step_counter = 8
    env._arm_ik_cache_step = None
    calls = []

    def solve(position, quaternion, previous):
        calls.append((position.clone(), quaternion.clone()))
        return previous + 1.

    env._piper_ik = SimpleNamespace(solve=solve)
    env.update_roboinfo()
    root_q = env._robot_root_states[:, 3:7]
    goal = NS['quat_apply'](root_q, env.curr_ee_goal_cart) + env.arm_base
    local_quat = NS['quat_from_euler_xyz'](*env.curr_ee_goal_orn_rpy.unbind(-1))
    orientation = NS['quat_mul'](root_q, local_quat)
    return env, calls, goal, orientation


class ReferenceD1InterfaceTests(unittest.TestCase):
    def test_reference_proprioception_contains_only_physical_joint_positions(self):
        env = fixture()
        env.use_roboinfo = True
        env._setup_obs_and_action_info()
        self.assertEqual(env.cfg['env']['numObservations'], 109)
        obs = env._compute_robot_obs()
        torch.testing.assert_close(obs[:, 12:36], env._dof_pos)
        torch.testing.assert_close(obs[:, 36:58], env._dof_vel[:, :22] * .05)
        torch.testing.assert_close(obs[:, 58:61], env.commands)
        torch.testing.assert_close(obs[:, 61:64], env.curr_ee_goal_cart)
        torch.testing.assert_close(obs[:, 64:67], env.curr_ee_goal_orn_rpy)
        self.assertEqual(obs.shape, (3, 73))
        env.cfg['env']['referenceBaseline'] = False
        env._setup_obs_and_action_info()
        self.assertEqual(env.cfg['env']['numObservations'], 110)
        ordinary = env._compute_robot_obs()
        self.assertEqual(ordinary.shape, (3, 74))
        torch.testing.assert_close(ordinary[:, 34], env._dof_pos[:, 22] - env._dof_pos[:, 23])
        torch.testing.assert_close(ordinary[:, 35:37], env._dof_pos[:, 22:])

    def test_object_pose_uses_reference_yaw_axes_and_world_height(self):
        env = fixture()
        ids = torch.tensor([2, 0])
        obs = env._compute_robot_obs(ids)
        robot = Rotation.from_quat(env._robot_root_states[ids, 3:7].numpy())
        yaw = Rotation.from_quat(env.base_yaw_quat[ids].numpy())
        anchor = robot.apply(env.robot_spec.arm_base_position) + env._robot_root_states[ids, :3].numpy()
        expected_position = yaw.inv().apply(env._cube_root_states[ids, :3].numpy() - anchor)
        expected_position[:, 2] = env._cube_root_states[ids, 2].numpy()
        expected_angles = (yaw.inv() * Rotation.from_quat(env._cube_root_states[ids, 3:7])).as_euler('xyz')
        np.testing.assert_allclose(obs[:, :6].numpy(), np.concatenate((expected_position, expected_angles), -1), atol=1e-12)
        self.assertEqual(obs.shape, (2, 73))  # five velocity channels remain absent
        env.cfg['env']['referenceBaseline'] = False
        local_obs = env._compute_robot_obs(ids)
        local_position = robot.inv().apply(env._cube_root_states[ids, :3].numpy() - anchor)
        np.testing.assert_allclose(local_obs[:, :3].numpy(), local_position, atol=1e-12)
        self.assertGreater(float((local_obs[:, :6] - obs[:, :6]).abs().max()), .1)

    def test_gripper_sign_matches_reference_open_boundary(self):
        env = fixture()
        commands = torch.tensor([-3., -.01, 0., .01, 3.])
        env.actions = torch.zeros(5, 9)
        env.actions[:, 6] = commands
        env.gripper_dof_pos = torch.zeros(5, 2)
        env.set_gripper()
        torch.testing.assert_close(env.gripper_dof_pos[:, 0], torch.tensor([0., 0., .05, .05, .05]))
        torch.testing.assert_close(env.gripper_dof_pos.sum(-1), torch.zeros(5))
        env.cfg['env']['referenceBaseline'] = False
        env.set_gripper()
        self.assertAlmostEqual(float(env.gripper_dof_pos[2, 0]), .025)

    def test_candidate_angle_order_and_singularity_convention(self):
        env = fixture()
        angles = np.array([[.2, -.3, 1.1], [-.7, .25, -.4]])
        q = torch.from_numpy(Rotation.from_euler('xyz', angles).as_quat()).reshape(1, 2, 4)
        np.testing.assert_allclose(env._grasp_observation_rpy(q).numpy(), angles[:, ::-1][None], atol=1e-12)
        singular = torch.from_numpy(Rotation.from_euler('xyz', [[.2, np.pi / 2, .4]]).as_quat())
        self.assertEqual(float(env._grasp_observation_rpy(singular)[0, 0]), 0.)
        env.cfg['env']['referenceBaseline'] = False
        np.testing.assert_allclose(env._grasp_observation_rpy(q).numpy(), angles[None], atol=1e-12)

    def test_reset_preserves_reference_observe_then_goal_reset_order(self):
        env = fixture()
        env.update_roboinfo = lambda: None
        captured = []
        env._compute_observations = lambda ids: captured.append(env.curr_ee_goal_orn_rpy[ids].clone())
        env._reset_envs(torch.tensor([1]))
        self.assertEqual(len(captured), 1)
        torch.testing.assert_close(captured[0], torch.full((1, 3), -.2, dtype=torch.float64))
        torch.testing.assert_close(env.curr_ee_goal_orn_rpy[1], torch.tensor(env.robot_spec.initial_ee_rpy, dtype=torch.float64))
        env.cfg['env']['referenceBaseline'] = False
        captured.clear()
        env._reset_envs(torch.tensor([1]))
        self.assertEqual(len(captured), 2)

    def test_first_reference_reset_observes_zero_goals_before_restoring_piper_pose(self):
        env = fixture()
        env.gripper_idx, env.wrist_idx, env.flange_idx = 0, 1, 2
        env.finger_ids = torch.arange(22, 24)
        env.gripper_dof_pos = torch.zeros(3, 2, dtype=torch.float64)
        env.torque_limits = torch.zeros(24, dtype=torch.float64)
        env.dof_names = list(range(24))
        env.robot_spec.ordered = lambda kind, order: [40.] * 24
        env.reference_baseline = True
        env.gripper_control = {'kp': 50.}
        env._reference_gripper_kp_scales = [.6, 1., 1.4]
        env._init_arm_control = lambda: None
        env._init_tensors()
        torch.testing.assert_close(env._gripper_kp, torch.tensor([30., 50., 70.], dtype=torch.float64))
        captured = []
        env._compute_observations = lambda ids: captured.append(
            (env.curr_ee_goal_cart[ids].clone(), env.curr_ee_goal_orn_rpy[ids].clone()))
        env._reset_envs(torch.arange(3))
        self.assertEqual(len(captured), 1)
        torch.testing.assert_close(captured[0][0], torch.zeros(3, 3, dtype=torch.float64))
        torch.testing.assert_close(captured[0][1], torch.zeros(3, 3, dtype=torch.float64))
        expected_position = torch.tensor(env.robot_spec.initial_ee_position, dtype=torch.float64).expand(3, -1)
        expected_rpy = torch.tensor(env.robot_spec.initial_ee_rpy, dtype=torch.float64).expand(3, -1)
        torch.testing.assert_close(env.curr_ee_goal_cart, expected_position)
        torch.testing.assert_close(env.init_ee_goal_cart, expected_position)
        torch.testing.assert_close(env.curr_ee_goal_orn_rpy, expected_rpy)

    def test_reference_world_goal_tracks_chassis_motion_inside_teacher_step(self):
        env = fixture()
        env.arm_ids, env.finger_ids = torch.arange(16, 22), torch.arange(22, 24)
        env.dof_limits_lower = torch.full((24,), -5., dtype=torch.float64)
        env.dof_limits_upper = -env.dof_limits_lower
        env.episode_counter = torch.zeros(3, dtype=torch.long)
        env._arm_target_episode = env.episode_counter.clone()
        env._arm_position_target = env._dof_pos[:, env.arm_ids].clone()
        env.gripper_dof_pos = env._dof_pos[:, env.finger_ids].clone()
        env.sim_params = SimpleNamespace(dt=.005)
        env.global_step_counter = 8
        env._arm_ik_cache_step = None
        calls = []

        def solve(position, quaternion, previous):
            calls.append((position.clone(), quaternion.clone()))
            return previous + 1.

        env._piper_ik = SimpleNamespace(solve=solve)
        env.update_roboinfo()
        root_q = env._robot_root_states[:, 3:7]
        goal = NS['quat_apply'](root_q, env.curr_ee_goal_cart) + env.arm_base
        local_quat = NS['quat_from_euler_xyz'](*env.curr_ee_goal_orn_rpy.unbind(-1))
        orientation = NS['quat_mul'](root_q, local_quat)
        first = env.get_all_pos_targets(goal, orientation).clone()
        torch.testing.assert_close(calls[0][0], env.curr_ee_goal_cart)
        torch.testing.assert_close(calls[0][1], local_quat)
        # Same teacher step, but both the mount position and orientation move.
        env._robot_root_states[:, :3] += torch.tensor([.17, -.04, .02])
        env._robot_root_states[:, 3:7] = torch.from_numpy(
            Rotation.from_euler('xyz', [[.1, -.1, .3], [.2, .15, -.4], [-.1, .2, .5]]).as_quat())
        second = env.get_all_pos_targets(goal, orientation)
        self.assertEqual(len(calls), 2)
        body = Rotation.from_quat(env._robot_root_states[:, 3:7].numpy())
        anchor = body.apply(env.robot_spec.arm_base_position) + env._robot_root_states[:, :3].numpy()
        np.testing.assert_allclose(calls[1][0].numpy(), body.inv().apply(goal.numpy() - anchor), atol=1e-12)
        expected_rotation = (body.inv() * Rotation.from_quat(orientation.numpy())).as_matrix()
        np.testing.assert_allclose(Rotation.from_quat(calls[1][1].numpy()).as_matrix(), expected_rotation, atol=1e-12)
        torch.testing.assert_close(env.ee_goal_global_cart, goal)
        torch.testing.assert_close(env.ee_goal_global_orn_quat, orientation)
        torch.testing.assert_close(second[:, env.arm_ids] - first[:, env.arm_ids],
                                   torch.full((3, 6), .005, dtype=torch.float64))
        # The regular D1 controller still caches its body-attached target.
        env.cfg['env']['referenceBaseline'] = False
        env._arm_ik_cache_step = None
        env.get_all_pos_targets(goal, orientation)
        env._robot_root_states[:, :3] += .1
        env.get_all_pos_targets(goal, orientation)
        self.assertEqual(len(calls), 3)
        torch.testing.assert_close(calls[-1][0], env.curr_ee_goal_cart)

    def test_reference_body_goal_follows_chassis_with_one_ik_solve_per_teacher_step(self):
        env, calls, goal, orientation = control_fixture()
        env.cfg['env']['armTargetFrame'] = 'body'
        initial_q = env._arm_position_target.clone()
        for tick in range(32):
            # The root translates and rotates within one high-level action.
            env._robot_root_states[:, :3] += torch.tensor([.001, -.0005, .0002])
            angles = np.array([[.1, -.1, .3], [.2, .15, -.4], [-.1, .2, .5]])
            angles[:, 2] += tick * .002
            env._robot_root_states[:, 3:7] = torch.from_numpy(Rotation.from_euler('xyz', angles).as_quat())
            previous = env._arm_position_target.clone()
            target = env.get_all_pos_targets(goal, orientation)
            self.assertEqual(len(calls), 1)
            torch.testing.assert_close(target[:, env.arm_ids] - previous,
                                       torch.full((3, 6), .005, dtype=torch.float64))
            torch.testing.assert_close(target[:, env.finger_ids], env.gripper_dof_pos)
            body = Rotation.from_quat(env._robot_root_states[:, 3:7].numpy())
            anchor = body.apply(env.robot_spec.arm_base_position) + env._robot_root_states[:, :3].numpy()
            np.testing.assert_allclose(env.ee_goal_global_cart.numpy(),
                                       body.apply(env.curr_ee_goal_cart.numpy()) + anchor, atol=1e-12)
            expected_rotation = (body * Rotation.from_euler('xyz', env.curr_ee_goal_orn_rpy.numpy())).as_matrix()
            np.testing.assert_allclose(Rotation.from_quat(env.ee_goal_global_orn_quat.numpy()).as_matrix(),
                                       expected_rotation, atol=1e-12)
        torch.testing.assert_close(env._arm_position_target - initial_q,
                                   torch.full((3, 6), .16, dtype=torch.float64))
        self.assertGreater(float((env.ee_goal_global_cart - goal).abs().max()), .01)
        torch.testing.assert_close(calls[0][0], env.curr_ee_goal_cart)
        # Advancing the teacher step must solve again, even before another
        # pre_physics_step call (e.g. direct control tools that set their goals).
        env.global_step_counter += 1
        env.curr_ee_goal_cart[:, 0] += .02
        env.get_all_pos_targets(goal, orientation)
        self.assertEqual(len(calls), 2)
        torch.testing.assert_close(calls[-1][0], env.curr_ee_goal_cart)

    def test_body_cache_invalidates_on_new_action_and_partial_reset(self):
        env, calls, goal, orientation = control_fixture()
        env.cfg['env']['armTargetFrame'] = 'body'
        env.get_all_pos_targets(goal, orientation)
        self.assertEqual(len(calls), 1)
        # A fresh action invalidates the cache even if a scripted caller has
        # not advanced the global step counter.
        action = torch.zeros(3, 9, dtype=torch.float64)
        action[:, 0] = .02
        goal, orientation = env.pre_physics_step(action)
        self.assertIsNone(env._arm_ik_cache_step)
        env.get_all_pos_targets(goal, orientation)
        self.assertEqual(len(calls), 2)
        torch.testing.assert_close(calls[-1][0], env.curr_ee_goal_cart)

        env._compute_observations = lambda ids: None
        # Simulate the physical reset of one arm before the subclass reset
        # restores Piper's goals and invalidates the shared batch solution.
        env._dof_pos[1, env.arm_ids] = 0.
        previous = env._arm_position_target.clone()
        env._reset_envs(torch.tensor([1]))
        self.assertIsNone(env._arm_ik_cache_step)
        target = env.get_all_pos_targets(goal, orientation)
        self.assertEqual(len(calls), 3)
        torch.testing.assert_close(target[1, env.arm_ids], torch.full((6,), .005, dtype=torch.float64))
        torch.testing.assert_close(target[[0, 2]][:, env.arm_ids] - previous[[0, 2]],
                                   torch.full((2, 6), .005, dtype=torch.float64))
        torch.testing.assert_close(calls[-1][0][1],
                                   torch.tensor(env.robot_spec.initial_ee_position, dtype=torch.float64))

    def test_body_cached_solution_still_obeys_joint_stops_and_finger_targets(self):
        env, _, goal, orientation = control_fixture()
        env.cfg['env']['armTargetFrame'] = 'body'
        env.dof_limits_lower[env.arm_ids] = -.012
        env.dof_limits_upper[env.arm_ids] = .012
        env._dof_pos[:, env.arm_ids] = 0.
        env._arm_position_target.zero_()
        direction = torch.tensor([-1., 1., -1., 1., -1., 1.], dtype=torch.float64).expand(3, -1)
        env._piper_ik = SimpleNamespace(solve=lambda *args: direction)
        for tick in range(5):
            previous = env._arm_position_target.clone()
            target = env.get_all_pos_targets(goal, orientation)
            self.assertLessEqual(float((target[:, env.arm_ids] - previous).abs().max()), .005 + 1e-12)
            self.assertTrue((target[:, env.arm_ids] >= -.012).all())
            self.assertTrue((target[:, env.arm_ids] <= .012).all())
            torch.testing.assert_close(target[:, env.finger_ids], env.gripper_dof_pos)
        torch.testing.assert_close(env._arm_position_target, direction * .012)

    @unittest.skipUnless((REFERENCE / 'DQ_high-level/envs/b1z1_pickmulti.py').exists(),
                         'external reference checkout is not available')
    def test_shared_observation_channels_match_executed_reference_kernel(self):
        env = fixture()
        # Use the reference mount here to compare the actual numerical kernels;
        # the preceding SciPy test covers the physical Piper mount offset.
        env.robot_spec.arm_base_position = (.3, 0., .09)
        # The reference kernel creates its mount tensor in float32.
        for name, value in vars(env).copy().items():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                setattr(env, name, value.float())
        ref_ns = dict(NS)
        functions(REFERENCE / 'DQ_high-level/envs/b1z1_pickmulti.py', {'compute_robot_observations'}, ref_ns)
        body_pos, body_rot = env.ee_pos[:, None], env.ee_orn[:, None]
        dummy3 = torch.zeros(3, 3)
        reference = ref_ns['compute_robot_observations'](
            env._robot_root_states, env._cube_root_states, env._cube_root_states,
            body_pos, body_rot, body_pos * 0, body_pos * 0,
            env._dof_pos, env._dof_vel, env.base_yaw_quat, dummy3,
            env.commands, 0, dummy3, env.curr_ee_goal_cart,
            env.curr_ee_goal_orn_rpy, dummy3, env.ee_orn, True, True)
        actual = env._compute_robot_obs()
        # Execute the source kernel with the same physical joints. Its B1
        # gripper has one joint, while Piper has two: remove the extra finger
        # velocity plus the five intentionally excluded body/object velocities.
        expected = torch.cat((reference[:, :58], reference[:, 59:68], reference[:, -6:]), -1)
        torch.testing.assert_close(actual, expected, atol=0., rtol=0.)


if __name__ == '__main__':
    unittest.main()
