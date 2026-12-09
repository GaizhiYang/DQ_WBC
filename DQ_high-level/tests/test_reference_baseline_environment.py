"""CPU behavior checks for the opt-in reference DQ-Net environment contract."""

import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from test_level03_reset import environment as reset_environment
from test_sgs_env import euler_from_quat, source_method
from test_teacher_rewards import make_environment
from utils.reference_baseline import update_hold_statistics


REFERENCE = Path('/root/gpufree-data/DQ_WBC/DQ_high-level/envs')


def reference_method(filename, class_name, method_name):
    tree = ast.parse((REFERENCE / filename).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(REFERENCE / filename), 'exec'), namespace)
    return namespace[method_name]


def pick_environment(count=1):
    env = make_environment([.4] * count)
    env.reference_baseline = True
    env.sgs_enabled = False
    env.eval = False
    env.hold_steps = 25
    env.lifted_success_threshold = .35
    env.actions[:, 6] = 1.  # Reference rewards do not require a close command.
    env._metric_pick_counter = torch.zeros_like(env.pick_counter)
    env._metric_best_pick_counter = torch.zeros_like(env.pick_counter)
    env._metric_pick_failure = torch.zeros_like(env.pick_success_recorded)
    return env


class ReferenceBaselineEnvironmentTests(unittest.TestCase):
    def test_closed_gripper_hold_records_once_on_last_step_without_changing_reference_dynamics(self):
        env = pick_environment()
        env.actions[:, 6] = -1.
        for step in range(1, 26):
            env.progress_buf.fill_(step)
            env.check_termination()
            reward, _ = env._reward_pick_up()
            before = [env.pick_counter.clone(), env.reset_buf.clone(), reward.clone()]
            update_hold_statistics(env)
            for actual, expected in zip((env.pick_counter, env.reset_buf, reward), before):
                torch.testing.assert_close(actual, expected)
            self.assertEqual(env.pick_success_recorded.item(), step == 25)
            env._record_episode_outcomes()
        metrics = env.extras['success_rate']
        self.assertEqual(metrics['SuccessWindow / completed'], 1)
        self.assertEqual(metrics['SuccessWindow / successes'], 1)
        self.assertFalse(any('ReferenceSuccessRate' in key for key in metrics))
        env._record_episode_outcomes()
        self.assertEqual(env.extras['success_rate']['SuccessWindow / completed'], 1)
        env._reset_pick_state(torch.tensor([0]))
        self.assertEqual(env._metric_pick_counter.item(), 0)
        self.assertFalse(env.pick_success_recorded.item())

    def test_open_gripper_resets_strict_hold_count_but_reference_reward_counter_continues(self):
        env = pick_environment()
        for step in range(1, 26):
            env.actions[:, 6] = 1. if step == 13 else -1.
            env.progress_buf.fill_(step)
            env.check_termination()
            env._reward_pick_up()
            update_hold_statistics(env)
        self.assertEqual(env.pick_counter.item(), 25)
        self.assertEqual(env._metric_pick_counter.item(), 12)
        self.assertFalse(env.pick_success_recorded.item())
        env._record_episode_outcomes()
        self.assertEqual(env.extras['success_rate']['SuccessWindow / completed'], 1)
        self.assertEqual(env.extras['success_rate']['SuccessWindow / successes'], 0)

    def test_final_step_reference_yaw_failure_prevents_a_logged_success(self):
        env = pick_environment()
        env.actions[:, 6] = -1.
        env.pick_counter.fill_(24)
        env._metric_pick_counter.fill_(24)
        env.progress_buf.fill_(25)
        env.check_termination()
        env._reward_pick_up()
        env.initial_yaw_z = torch.tensor(-torch.pi / 2)
        env._reward_limit_yaw_rotation_penalty()
        update_hold_statistics(env)
        self.assertEqual(env.reset_buf.item(), 1)
        self.assertFalse(env.pick_success_recorded.item())

    def test_hold_completing_on_time_limit_still_counts_success(self):
        env = pick_environment()
        env.actions[:, 6] = -1.
        env.max_episode_length = 25
        env.progress_buf.fill_(25)
        env.pick_counter.fill_(24)
        env._metric_pick_counter.fill_(24)
        env.check_termination()
        env._reward_pick_up()
        update_hold_statistics(env)
        self.assertTrue(env.timeout_buf.item())
        self.assertTrue(env.pick_success_recorded.item())

    def test_reference_drop_wins_over_strict_hold_for_a_thin_object(self):
        env = pick_environment()
        env.actions[:, 6] = -1.
        env.init_height[:] = .002
        env._cube_root_states[:, 2] = env.table_heights + .36
        env.ee_pos[:, 2] = env._cube_root_states[:, 2]
        env.lifted_object[:] = True
        env.progress_buf.fill_(25)
        env.pick_counter.fill_(24)
        env._metric_pick_counter.fill_(24)
        env.check_termination()
        env._reward_pick_up()
        update_hold_statistics(env)
        self.assertTrue(env.reset_buf.item())
        self.assertTrue(env._metric_pick_failure.item())
        self.assertFalse(env.pick_success_recorded.item())

    def test_first_lift_counts_success_but_reward_waits_until_fifteen_then_pays_to_twenty_five(self):
        env = pick_environment()
        rewards = []
        for step in range(1, 26):
            env.progress_buf.fill_(step)
            env.check_termination()
            reward, _ = env._reward_pick_up()
            rewards.append(reward.item())
            self.assertEqual(env.success_counter.item(), 1)
            update_hold_statistics(env)
            self.assertFalse(env.pick_success_recorded.item())
            self.assertEqual(env.reset_buf.item(), int(step == 25))
        self.assertEqual(rewards, [0.] * 14 + [1.] * 11)
        self.assertEqual(sum(rewards) * 3.5, 38.5)

    def test_evaluation_terminates_and_rewards_on_first_lift(self):
        env = pick_environment()
        env.eval = True
        env.check_termination()
        reward, _ = env._reward_pick_up()
        self.assertEqual(reward.item(), 1.)
        self.assertEqual(env.reset_buf.item(), 1)
        self.assertEqual(env.success_onetime_counter.item(), 1)

    def test_drop_uses_reference_fixed_fifteen_mm_threshold_and_ignores_chassis_contact(self):
        env = pick_environment(2)
        env.table_chassis_collision[:] = True
        env.check_termination()
        env._reward_pick_up()
        self.assertFalse(env.reset_buf.bool().any().item())
        env._cube_root_states[:, 2] = env.table_heights + torch.tensor([.36, .37])
        env.ee_pos[:, 2] = env._cube_root_states[:, 2]
        env.check_termination()
        self.assertEqual(env.reset_buf.tolist(), [1, 0])
        self.assertEqual(env.lifted_now.tolist(), [False, True])
        self.assertEqual(env.lifted_object.tolist(), [False, False])

    def test_hold_stance_reward_repeats_and_yaw_above_seventy_terminates(self):
        env = pick_environment()
        env.check_termination()
        env.pick_hold_progress[:] = False
        self.assertEqual(env._reward_grasp_base_height()[0].item(), 1.)
        env.initial_yaw_z = torch.tensor(-torch.pi / 2)
        reward, _ = env._reward_limit_yaw_rotation_penalty()
        self.assertLess(reward.item(), 0.)
        self.assertEqual(env.reset_buf.item(), 1)

    def test_reference_reset_has_fixed_xy_object_pose_and_wide_table_height_distribution(self):
        env = reset_environment(count=2048)
        env.reference_baseline = True
        env._initial_robot_root_states[:, :2] = torch.tensor([-2., 2.])
        torch.manual_seed(44)
        env._reset_actors(torch.arange(env.num_envs))
        torch.testing.assert_close(env._robot_root_states[:, :2], torch.tensor([-2., 2.]).expand(env.num_envs, -1))
        torch.testing.assert_close(env._cube_root_states[:, :2], torch.tensor([0., 2.]).expand(env.num_envs, -1))
        torch.testing.assert_close(env._cube_root_states[:, 3:7], env.init_quat)
        self.assertGreaterEqual(env.table_heights.min().item(), .2)
        self.assertLessEqual(env.table_heights.max().item(), .7)
        self.assertLess(env.table_heights.min().item(), .21)
        self.assertGreater(env.table_heights.max().item(), .69)
        yaw = euler_from_quat(env._robot_root_states[:, 3:7])[2]
        self.assertLessEqual(yaw.abs().max().item(), .16)
        self.assertLess(yaw.min().item(), -.15)
        self.assertGreater(yaw.max().item(), .15)

    @unittest.skipUnless(REFERENCE.exists(), 'reference checkout required for differential audit')
    def test_motion_matches_reference_for_two_thousand_physics_steps_and_rng_state(self):
        original = reference_method('b1z1_base.py', 'B1Z1Base', 'compute_table_command_level_03')
        production = source_method('b1z1_base.py', 'B1Z1Base', 'compute_table_command_level_03')
        env = SimpleNamespace(reference_baseline=True, device='cpu',
                              num_steps_to_change_mode=torch.zeros(8),
                              rand_change_step=torch.arange(40, 48),
                              increase_to_change_step=torch.ones(8),
                              table_commands=torch.zeros(8, 6),
                              vel_line_forward_y_level03=torch.linspace(-.2, .2, 8),
                              vel_line_forward_x=torch.linspace(.2, -.2, 8),
                              vel_angular_yaw=torch.linspace(-.3, .3, 8),
                              vel_line_z=torch.zeros(8))
        expected = deepcopy(env)
        torch.manual_seed(44)
        for _ in range(2000):
            before = torch.get_rng_state()
            original(expected)
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            production(env)
            self.assertTrue(torch.equal(torch.get_rng_state(), after))
            for name, tensor in vars(expected).items():
                if isinstance(tensor, torch.Tensor):
                    torch.testing.assert_close(getattr(env, name), tensor, rtol=0, atol=0)

    @unittest.skipUnless(REFERENCE.exists(), 'reference checkout required for differential audit')
    def test_reward_counter_and_done_match_reference_for_lifts_interruptions_and_eval(self):
        original = reference_method('reward_vec_task.py', 'RewardVecTask', '_reward_pick_up')
        for evaluate in (False, True):
            env = pick_environment(4)
            env.eval = evaluate
            expected = SimpleNamespace(**{
                name: (getattr(env, name).clone() if isinstance(getattr(env, name), torch.Tensor)
                       else getattr(env, name))
                for name in ('global_step_counter', 'eval', 'lifted_object', 'success_counter',
                             'success_onetime_counter', 'surpass_dist_flag', 'reset_buf',
                             'pick_counter', 'hold_steps')})
            for step in range(30):
                lifted = torch.tensor([True, step % 7 < 4, False, step > 4])
                env.lifted_object[:] = lifted
                expected.lifted_object[:] = lifted
                wanted, _ = original(expected)
                actual, _ = env._reward_pick_up()
                torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
                for name in ('reset_buf', 'pick_counter', 'success_counter', 'success_onetime_counter'):
                    torch.testing.assert_close(getattr(env, name), getattr(expected, name), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
