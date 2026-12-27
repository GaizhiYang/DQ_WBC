"""Exercise actual task termination/rewards on CPU without constructing a simulator.

Run this module in the Isaac Gym environment as its own process: Isaac Gym must
be imported before torch. No task constructor, model, or physics scene is used.
"""

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from isaacgym import gymapi  # Must precede importing torch.
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.b1z1_pickmulti import B1Z1PickMulti
from envs.d1_piper_pickmulti import D1PiperPickMulti
from utils.pick_success import RollingEpisodeSuccess
from utils.stable_grip import StableGrip
from utils.pose_metrics import GraspPoseMetrics
from utils.pose_prior import JointApproach, PosePrior
from utils.pose_ray import RayApproach
from utils.config import STABLE_GRIP_DEFAULTS, STABLE_GRIP_SCALES, pose_prior_config


def make_task(eval_mode=False, reward_scales=None, num_envs=1, wandb_enabled=False,
              task_type=B1Z1PickMulti):
    """Supply only state used by the real termination and reward methods."""
    task = object.__new__(task_type)
    task.device = "cpu"
    task.num_environments = num_envs
    task.global_step_counter = 0  # Multi-object success-rate logging.
    task.eval = eval_mode
    task.pred_success = False
    task.enable_camera = False
    task.table_level = "Level02"
    task.cfg = {"env": {"wandb": wandb_enabled}, "reward": {
        "only_positive_rewards": False, "base_height_target": .55,
    }}
    task.hold_steps = 10
    task.max_episode_length = 100
    task.lifted_success_threshold = .20
    task.table_heights = torch.full((num_envs,), .5)
    task.init_height = torch.full((num_envs,), .045)
    task._robot_root_states = torch.zeros((num_envs, 13))
    task._robot_root_states[:, 2] = .55
    task._robot_root_states[:, 6] = 1.
    task.initial_yaw_z = torch.zeros(num_envs)
    task._cube_root_states = torch.zeros((num_envs, 13))
    task._cube_root_states[:, 2] = .755  # Sugar box lifted by 21 cm.
    task._cube_root_states[:, 6] = 1.
    task.arm_base = task._robot_root_states[:, :3].clone()
    task.ee_pos = task._cube_root_states[:, :3].clone()
    task.ee_pos[:, 0] += .05
    task.curr_ee_goal_cart = task.ee_pos - task.arm_base
    task.actions = torch.zeros((num_envs, 9))
    task.actions[:, 6] = -1.
    for name in ("progress_buf", "reset_buf", "_terminate_buf", "pick_counter",
                 "best_pick_counter", "success_counter", "success_onetime_counter"):
        setattr(task, name, torch.zeros(num_envs, dtype=torch.long))
    for name in ("timeout_buf", "lifted_now", "lifted_object", "pick_success",
                 "pick_success_recorded", "pick_hold_progress", "episode_outcome_recorded",
                 "table_chassis_collision"):
        setattr(task, name, torch.zeros(num_envs, dtype=torch.bool))
    task.obj_list = ["sugar_box"]
    task.extras = {}
    task.success_window = RollingEpisodeSuccess(1000)
    task.surpass_dist_flag = torch.ones(num_envs, dtype=torch.bool)
    task.rew_buf = torch.zeros(num_envs)
    task.reward_scales = dict({"pick_up": 3.5} if reward_scales is None else reward_scales)
    task._prepare_reward_function()
    return task


def step_task(task):
    """Use the same check-before-reward order as post_physics_step."""
    task.progress_buf += 1
    task.check_termination()
    task.compute_reward()
    return task.rew_buf.clone()


def enable_sgs(task, config_ids, family_ids=(0, 1, 2),
               family_names=("full_task", "pregrasp", "near_goal")):
    """Attach the actual bank lookup interface without loading physics states."""
    task.sgs_enabled = True
    task.active_config_id = torch.tensor(config_ids, dtype=torch.long)
    task.sgs_family_names = list(family_names)
    task.sgs_bank = SimpleNamespace(
        num_configs=len(family_ids), family_names=list(family_names),
        tensors={"family_id": torch.tensor(family_ids, dtype=torch.long)})


class PickTaskTests(unittest.TestCase):
    def test_d1_rebase_precedes_both_goal_increments_without_hiding_height_failure(self):
        from utils.d1_piper_orientation import integrate_rotation_vector
        for mode in ('legacy', 'rebase', 'bounded'):
            env = make_task(task_type=D1PiperPickMulti)
            env.arm_orientation_representation = 'rotation6d'
            env.arm_step_control = mode
            env.cfg['env'].update(useTanh=False, actionScaling='normalized', baseCommandVelocityLimit=.8)
            env.stu_distill = env.arm_delay = env.pitch_control = env.floating_base = False
            env.commands_curriculum = env.stop_pick = env.rand_depth_clip = False
            env.commands = torch.zeros(1, 3)
            env.action_history_buf = env.command_history_buf = torch.zeros(1, 2, 9)
            env.total_timesteps = 120000
            env.clipped_actions = torch.zeros_like(env.actions)
            env.robot_spec = SimpleNamespace(gripper_open=(.05, -.05))
            env.gripper_dof_pos = torch.zeros(1, 2)
            env.curr_ee_goal_orn_rpy = torch.zeros(1, 3)
            env.curr_ee_goal_orn_quat = torch.tensor([[0., 0., 0., 1.]])
            origin = torch.tensor([[.69, .1, .40]])
            quat = torch.tensor([[0., .5**.5, 0., .5**.5]])
            env.arm_step_anchor = lambda: (None, origin, quat)
            stale, stale_rot = env.curr_ee_goal_cart.clone(), env.curr_ee_goal_orn_quat.clone()
            cmd = torch.tensor([[1.5, -.5, 1., .5, 1., -.5, 0., 1., -1.]])
            env.pre_physics_step(cmd)
            expected = (stale if mode == 'legacy' else origin) + torch.tensor([[.02, -.01, .02]])
            expected[:, 0].clamp_max_(.7)
            torch.testing.assert_close(env.curr_ee_goal_cart, expected)
            torch.testing.assert_close(env.curr_ee_goal_orn_quat, integrate_rotation_vector(
                stale_rot if mode == 'legacy' else quat, .06 * cmd[:, 3:6]))
            torch.testing.assert_close(env.gripper_dof_pos, torch.tensor([[.025, -.025]]))
            torch.testing.assert_close(env.commands, torch.tensor([[.8, 0., -.6]]))
            # Measured z is .205. Rebased request is .42, over 20 cm away.
            env.check_termination()
            self.assertEqual(bool(env._terminate_buf[0]), mode != 'legacy')

    def test_ray_v2_actual_payout_and_logging(self):
        task = make_task(reward_scales={'approaching': .5}, task_type=D1PiperPickMulti)
        task._grip = SimpleNamespace(pinched=torch.zeros(1, dtype=torch.bool))
        obj = task._cube_root_states
        task.ee_orn = obj[:, 3:7].clone()
        task.ee_pos[:] = obj[:, :3]
        task.ee_pos[:, 2] -= .60
        settings = pose_prior_config({}, dict(jointApproach=True, rayApproach=True, rayVersion='v2'))
        task.joint_approach = RayApproach(
            torch.eye(4).view(1, 1, 4, 4), .02, .06, settings=settings,
            names=task.obj_list, support=torch.ones(21, 1, 1, dtype=torch.bool))
        task.joint_approach.reset(slice(None), obj, task.ee_pos, task.ee_orn, table_heights=task.table_heights)
        task.ee_pos[:, 2] += .02
        task.compute_reward()
        expected = 4. / .98 - 4.
        self.assertAlmostEqual(task.rew_buf.item(), expected, places=5)
        self.assertAlmostEqual(task.episode_sums['approaching'].item(), expected, places=5)
        self.assertAlmostEqual(task.extras['reward_components']['approaching'].item(), expected, places=5)

    def test_stepwise_settlement_uses_grip_result_after_rollout_excluding_physics_errors(self):
        task = make_task(reward_scales={'approaching': .5, 'pose_prior': 1.},
                         num_envs=3, task_type=D1PiperPickMulti)
        task.stable_grip_enabled = True
        task._grip = StableGrip(3, 'cpu', STABLE_GRIP_DEFAULTS, .02)
        task.grip_hold_seconds = task._grip.hold_seconds
        task._grip_fingers = torch.tensor([0, 1])
        task._grip_hulls = torch.tensor([[[0.], [0.], [-.045]]])
        task._contact_forces = torch.zeros(3, 2, 3)
        task.physics_failed = torch.zeros(3, dtype=torch.bool)
        task.dt = .02
        task.ee_orn = torch.tensor([[0., 0., 0., 1.]]).repeat(3, 1)
        bank = torch.eye(4).repeat(3, 30, 1, 1)
        settings = pose_prior_config({}, dict(mode='full', rewardMode='stepwise',
                                               useBackoff=False, jointApproach=True))
        task.pose_prior = PosePrior(settings, torch.zeros(1, 1024), bank)
        task.pose_metrics = GraspPoseMetrics(bank, task.obj_list, 100, track_stepwise=True)
        task.joint_approach = JointApproach(bank, .02, .06)
        task.joint_approach.reset(slice(None), task._cube_root_states, task.ee_pos, task.ee_orn)
        task.ee_pos[:, 0] -= .02
        task.progress_buf.fill_(88)
        task.control_freq_low = 8
        torch.testing.assert_close(step_task(task), torch.full((3,), .5 * math.tanh(.2)))
        # The next PPO boundary precedes the result of this attempt.
        self.assertEqual(task.pose_prior.update()['eligible groups'], 0)
        task._contact_forces[0, :, 1] = torch.tensor([-1., 1.])
        task.ee_pos[0, 0] = 0.  # No more progress reward on or after contact.
        for i in range(11):
            task.control_freq_low = 7 if i % 2 else 8
            task.physics_failed[2] = i == 10
            self.assertFalse(step_task(task).any())
        self.assertEqual(task.pick_success_recorded.tolist(), [True, False, False])
        stats = task.pose_prior.update()
        self.assertEqual(stats['finished pose samples'], 2)
        self.assertEqual(stats['successful pose samples'], 1)
        self.assertEqual(task.pose_prior.updates, 4)
        self.assertAlmostEqual(task.pose_metrics.metrics()['Grasp pose / total / success after 5cm'], 1/3)

    def test_rotation_delta_actual_task_rewards_and_terminal_statistics(self):
        task = make_task(reward_scales={'pose_prior': 1.}, task_type=D1PiperPickMulti)
        task.stable_grip_enabled = True
        task._grip = StableGrip(1, 'cpu', STABLE_GRIP_DEFAULTS, .02)
        task.grip_hold_seconds = task._grip.hold_seconds
        task._grip_fingers = torch.tensor([0, 1])
        task._grip_hulls = torch.tensor([[[0.], [0.], [-.045]]])
        task._contact_forces = torch.zeros(1, 2, 3)
        task.control_freq_low = 7
        task.dt = .02
        bank = torch.eye(4).repeat(1, 30, 1, 1)
        settings = pose_prior_config({}, dict(mode='full', rewardMode='rotation_delta'))
        task.pose_metrics = GraspPoseMetrics(bank, task.obj_list, 10, track_delta=True)
        task.pose_prior = PosePrior(settings, torch.zeros(1, 1024), bank)
        task.pose_prior.discriminator = lambda features, ids, pose: .1 * pose[:, 4]
        task.pose_prior.updates = 1
        task.ee_orn = torch.tensor([[0., 0., 0., 1.]])
        task.progress_buf.fill_(96)
        # Last turn counts towards motion, but a terminal frame earns no prior.
        for yaw, expected in [(0., 0.), (90., .3), (0., -.3), (90., 0.)]:
            task.pose_metrics.begin_step(task.ee_orn)
            half = math.radians(yaw) / 2
            task.ee_orn[0, 2:] = torch.tensor([math.sin(half), math.cos(half)])
            self.assertAlmostEqual(step_task(task).item(), expected)
        self.assertTrue(task.timeout_buf.item())
        data = task.pose_metrics.metrics()
        prefix = 'Grasp pose / sugar_box / '
        self.assertAlmostEqual(data[prefix + 'positive rotation reward per episode'], .3)
        self.assertAlmostEqual(data[prefix + 'negative rotation reward per episode'], -.3)
        self.assertAlmostEqual(data[prefix + 'TCP rotation per episode (deg)'], 270., places=3)
        task.curr_height = task.highest_object = torch.zeros(1)
        task._reset_pick_state(torch.tensor([0]))
        self.assertFalse(task.pose_prior.paid.any() or task.pose_metrics.totals.any())

    def test_level01_start_matches_sampled_speed_only_for_reset_rows(self):
        task = object.__new__(D1PiperPickMulti)
        task.table_level = "Level01"
        task.vel_line_forward_y = torch.tensor([-.32, .44, .49])
        task.table_commands = torch.ones(3, 6)
        task.table_commands[:, 4] = .48
        task._table_root_states = torch.ones(3, 13)
        task._cube_root_states = torch.zeros(3, 13)
        task._cube_root_states[1, 8] = -.1
        task._initial_dof_pos = torch.zeros(3, 2)
        task._dof_pos = torch.zeros(3, 2)
        task.finger_ids = torch.tensor([0, 1])
        task.gripper_dof_pos = torch.zeros(3, 2)
        task.d1_history = SimpleNamespace(reset=lambda ids: None)
        ids = torch.tensor([0, 2])
        # The parent has already sampled the speed and reset the object at rest.
        with patch.object(B1Z1PickMulti, "_reset_actors"):
            task._reset_actors(ids)
        torch.testing.assert_close(task._table_root_states[:, 8], torch.tensor([-.32, 1., .49]))
        torch.testing.assert_close(task._cube_root_states[:, 8], torch.tensor([-.32, -.1, .49]))
        torch.testing.assert_close(task.table_commands[:, 1], torch.tensor([-.32, 1., .49]))
        torch.testing.assert_close(task.table_commands[:, 4], torch.full((3,), .48))
        self.assertFalse(task._table_root_states[ids][:, [7, 9, 10, 11, 12]].any())

    def test_stable_grip_uses_tool_axis_and_elapsed_time_even_at_timeout(self):
        for eval_mode in (False, True):
            task = make_task(eval_mode, STABLE_GRIP_SCALES, 4, task_type=D1PiperPickMulti)
            task.stable_grip_enabled = True
            task._grip = StableGrip(4, "cpu", STABLE_GRIP_DEFAULTS, .02)
            task.pose_metrics = GraspPoseMetrics(torch.eye(4).repeat(4, 30, 1, 1), task.obj_list, 1000)
            task.grip_hold_seconds = task._grip.hold_seconds
            task.grip_best_seconds = task._grip.best_seconds
            task._grip_fingers = torch.tensor([2, 0])
            task._grip_hulls = torch.tensor([[[0.], [0.], [-.045]]])
            # Rotate TCP by +90 degrees about world Z, so TCP +Y is world -X.
            task.ee_orn = torch.tensor([[0., 0., .5**.5, .5**.5]]).repeat(4, 1)
            task._contact_forces = torch.zeros(4, 3, 3)
            task._contact_forces[:, 2, 0] = 1.
            task._contact_forces[:, 0, 0] = -1.
            task._contact_forces[2] *= -1.
            task._cube_root_states[:2, 2] = .575  # Clear by 3 cm, legacy lift false.
            task._cube_root_states[3, 2] = .555   # Pinched, but only 1 cm clear.
            task.ee_pos[:] = task._cube_root_states[:, :3]
            task.ee_pos[:, 0] += .04
            task.actions[:, 6] = 1.
            task.progress_buf.fill_(89)
            task.dt = .02
            total = torch.zeros(4)
            for i in range(11):  # First sample + 5 x 0.14 + 5 x 0.16 s.
                task.control_freq_low = 7 if i % 2 else 8
                if i == 10:
                    task.table_chassis_collision[1] = True
                total += step_task(task)
                if i < 10:
                    self.assertFalse(task.pick_success.any())
            self.assertEqual(task.pick_success.tolist(), [True, False, False, False])
            self.assertEqual(task.timeout_buf.tolist(), [False, False, True, True])
            self.assertFalse(task.lifted_object.any())
            self.assertTrue(torch.allclose(total, torch.tensor([57., 2.+5.*1.34/1.5, 0., 6.])))
            self.assertFalse(step_task(task).any())
            self.assertEqual(task.success_counter.tolist(), [1, 0, 0, 0])
            metrics = task.pose_metrics.metrics()
            self.assertEqual(task.pose_metrics.size, 4)
            self.assertEqual(metrics["Grasp pose / total / pinched episodes"], 3)
            self.assertEqual(metrics["Grasp pose / total / success after pinch"], 1/3)
            self.assertAlmostEqual(metrics["Grasp pose / total / jaw error 5cm (deg)"], 90., places=4)
            task.curr_height = task.highest_object = torch.zeros(4)
            task._reset_pick_state(torch.tensor([0]))
            self.assertTrue(task.pose_metrics.angles[0].isnan().all())
            self.assertTrue(task.pose_metrics.ever_pinched[1])
            self.assertEqual(task.grip_best_seconds[0], 0.)
            self.assertGreater(task.grip_best_seconds[1], 1.3)
            self.assertEqual(task._grip.best_lift[0], 0.)

    def test_train_and_eval_require_ten_steps_and_award_success_only_once(self):
        traces = []
        for eval_mode in (False, True):
            task = make_task(eval_mode=eval_mode)
            trace = []
            for step in range(1, 11):
                reward = step_task(task).item()
                trace.append((reward, task.reset_buf.item(), task.success_counter.item()))
                self.assertEqual(task.pick_counter.item(), step)
                self.assertEqual(reward, 3.5 if step == 10 else 0.)
                self.assertEqual(bool(task.reset_buf.item()), step == 10)
                self.assertEqual(task.success_counter.item(), int(step == 10))
                self.assertFalse(task.timeout_buf.item())
            self.assertEqual(task.success_onetime_counter.item(), 1)
            self.assertEqual(step_task(task).item(), 0.)
            self.assertTrue(task.reset_buf.item())
            self.assertFalse(task.pick_success.item())
            self.assertFalse(task.timeout_buf.item())
            self.assertEqual(task.success_counter.item(), 1)
            self.assertEqual(task.episode_sums["pick_up"].item(), 3.5)
            self.assertEqual(task.extras["success_rate"]["SuccessWindow / completed"], 1)
            self.assertEqual(task.extras["success_rate"]["SuccessWindow / successes"], 1)
            traces.append(trace)
        self.assertEqual(traces[0], traces[1])

    def test_large_signed_yaw_does_not_terminate_or_prevent_hold_success(self):
        for yaw in (-179., -100., -71., 71., 100., 179.):
            with self.subTest(yaw=yaw):
                task = make_task()
                half_yaw = math.radians(yaw) / 2
                task._robot_root_states[0, 3:7] = torch.tensor(
                    [0., 0., math.sin(half_yaw), math.cos(half_yaw)])
                for _ in range(task.hold_steps - 1):
                    self.assertEqual(step_task(task).item(), 0.)
                    self.assertFalse(task.reset_buf.item())
                    self.assertFalse(task._terminate_buf.item())
                self.assertEqual(step_task(task).item(), 3.5)
                self.assertTrue(task.pick_success.item())
                self.assertFalse(task._terminate_buf.item())
                self.assertFalse(task.timeout_buf.item())

    def test_collision_prevents_success_on_the_tenth_hold_step(self):
        task = make_task()
        for _ in range(9):
            step_task(task)
        task.table_chassis_collision[0] = True
        self.assertEqual(step_task(task).item(), 0.)
        self.assertTrue(task._terminate_buf.item())
        self.assertTrue(task.reset_buf.item())
        self.assertFalse(task.pick_success.item())
        self.assertFalse(task.timeout_buf.item())
        self.assertEqual(task.success_counter.item(), 0)
        self.assertEqual(task.pick_counter.item(), 0)

    def test_success_on_steps_99_and_100_is_not_a_timeout(self):
        for completion_step in (99, 100):
            with self.subTest(completion_step=completion_step):
                task = make_task()
                task.progress_buf[:] = completion_step - 10
                for _ in range(9):
                    self.assertEqual(step_task(task).item(), 0.)
                    self.assertFalse(task.reset_buf.item())
                self.assertEqual(step_task(task).item(), 3.5)
                self.assertEqual(task.progress_buf.item(), completion_step)
                self.assertTrue(task.pick_success.item())
                self.assertTrue(task.reset_buf.item())
                self.assertFalse(task.timeout_buf.item())

    def test_incomplete_hold_at_step_100_is_a_timeout(self):
        task = make_task()
        task.progress_buf[:] = 91
        for _ in range(9):
            self.assertEqual(step_task(task).item(), 0.)
        self.assertEqual(task.progress_buf.item(), 100)
        self.assertEqual(task.pick_counter.item(), 9)
        self.assertTrue(task.timeout_buf.item())
        self.assertTrue(task.reset_buf.item())
        self.assertFalse(task.pick_success.item())
        self.assertEqual(task.success_counter.item(), 0)

    def test_zero_success_reward_still_completes_and_counts(self):
        task = make_task(reward_scales={"pick_up": 0.})
        self.assertNotIn("pick_up", task.reward_names)
        for _ in range(10):
            self.assertEqual(step_task(task).item(), 0.)
        self.assertTrue(task.reset_buf.item())
        self.assertTrue(task.pick_success.item())
        self.assertEqual(task.success_counter.item(), 1)
        self.assertFalse(task.timeout_buf.item())
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / completed"], 1)
        self.assertEqual(task.extras["success_rate"]["SuccessRate / sugar_box"], 1.)

    def test_old_subthreshold_window_has_no_holding_reward(self):
        task = make_task(reward_scales={"pick_up": 3.5, "grasp_base_height": .5})
        for center_height in (.715, .725, .744):
            task._cube_root_states[:, 2] = center_height
            for _ in range(12):
                self.assertEqual(step_task(task).item(), 0.)
                self.assertFalse(task.lifted_now.item())
                self.assertFalse(task.lifted_object.item())
                self.assertEqual(task.pick_counter.item(), 0)
        self.assertEqual(task.episode_sums["grasp_base_height"].item(), 0.)
        self.assertEqual(task.success_counter.item(), 0)

    def test_interrupted_nine_step_hold_cannot_collect_same_holding_rewards_again(self):
        task = make_task(reward_scales={"pick_up": 3.5, "grasp_base_height": .5})
        for _ in range(9):
            self.assertEqual(step_task(task).item(), .5)
        task._cube_root_states[:, 2] = .725
        self.assertEqual(step_task(task).item(), 0.)
        self.assertEqual(task.pick_counter.item(), 0)
        self.assertFalse(task.reset_buf.item())
        task._cube_root_states[:, 2] = .755
        for _ in range(9):
            self.assertEqual(step_task(task).item(), 0.)
            self.assertFalse(task.reset_buf.item())
        self.assertEqual(step_task(task).item(), 4.)
        self.assertEqual(task.episode_sums["grasp_base_height"].item(), 5.)
        self.assertEqual(task.episode_sums["pick_up"].item(), 3.5)
        self.assertEqual(task.success_counter.item(), 1)

    def test_actual_tensor_reset_clears_only_the_selected_episode(self):
        task = make_task(num_envs=2)
        for _ in range(10):
            step_task(task)
        # The tensor-reset method forwards tensors to Gym; replace only those
        # external side effects, leaving the production reset logic untouched.
        task.gym = SimpleNamespace(
            set_dof_state_tensor_indexed=lambda *args: None,
            set_actor_root_state_tensor_indexed=lambda *args: None,
            simulate=lambda *args: None,
        )
        task.sim = None
        task._refresh_sim_tensors = lambda: None
        task.render = lambda: None
        task._robot_actor_ids = torch.tensor([0, 3])
        task._table_actor_ids = torch.tensor([1, 4])
        task._cube_actor_ids = torch.tensor([2, 5])
        task._dof_state = torch.zeros((2, 20, 2))
        task._root_states = torch.zeros((6, 13))
        task.rand_cmd_scale = False
        task.object_pose_predictor = None
        for name in ("num_steps_to_change_mode", "increase_to_change_step",
                     "curr_dist", "closest_dist", "reach_counter",
                     "curr_height", "highest_object"):
            setattr(task, name, torch.ones(2))
        for name in ("last_actions", "last_low_actions", "clipped_actions", "commands"):
            setattr(task, name, torch.ones((2, 9)))
        task.action_history_buf = torch.ones((2, 3, 9))
        task.command_history_buf = torch.ones((2, 3, 3))
        task.table_chassis_collision[:] = True
        task._reset_env_tensors(torch.tensor([0]))
        self.assertEqual(task.table_chassis_collision.tolist(), [False, True])
        for name in ("lifted_object", "lifted_now", "pick_success",
                     "pick_success_recorded", "pick_hold_progress", "episode_outcome_recorded"):
            self.assertEqual(getattr(task, name).tolist(), [False, True], name)
        self.assertEqual(task.pick_counter.tolist(), [0, 10])
        self.assertEqual(task.best_pick_counter.tolist(), [0, 10])
        self.assertEqual(task.progress_buf.tolist(), [0, 10])
        self.assertEqual(task.success_counter.tolist(), [1, 1])
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / completed"], 2)
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / successes"], 2)
        # Initialization/reset at progress zero never creates another outcome.
        task.reset_buf[0] = 1
        task._record_episode_outcomes()
        self.assertEqual(task.episode_outcome_recorded.tolist(), [False, True])
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / completed"], 2)
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / successes"], 2)
        task.progress_buf[0] = 1
        task._record_episode_outcomes()
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / completed"], 3)
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / successes"], 2)
        self.assertAlmostEqual(task.extras["success_rate"]["SuccessRate / sugar_box"], 2 / 3)

    def test_all_terminal_outcomes_reach_infos_on_same_step_in_every_mode(self):
        snapshots = []
        for eval_mode in (False, True):
            for wandb_enabled in (False, True):
                with self.subTest(eval_mode=eval_mode, wandb_enabled=wandb_enabled):
                    task = make_task(eval_mode=eval_mode, num_envs=3,
                                     wandb_enabled=wandb_enabled)
                    for _ in range(9):
                        step_task(task)
                    # Env 0 completes; env 1 times out one hold step short;
                    # env 2 collides with the table on its would-be success step.
                    task.progress_buf[1] = 99
                    task.pick_counter[1] = 8
                    task.table_chassis_collision[2] = True
                    task.progress_buf += 1
                    task.check_termination()
                    task.compute_reward()
                    rates = dict(task.extras["success_rate"])
                    self.assertEqual(rates["SuccessWindow / completed"], 3)
                    self.assertEqual(rates["SuccessWindow / successes"], 1)
                    self.assertAlmostEqual(rates["SuccessRate / sugar_box"], 1 / 3)
                    self.assertFalse(any(key.startswith("Onetime_") for key in rates))
                    self.assertEqual(task.episode_outcome_recorded.tolist(), [True] * 3)
                    self.assertEqual(task.timeout_buf.tolist(), [False, True, False])
                    self.assertEqual(task.pick_success.tolist(), [True, False, False])
                    self.assertEqual(task.rew_buf.tolist(), [3.5, 0., 0.])
                    # Recording outcomes again in the same episode must not
                    # append the same success, timeout, or hard failure twice.
                    task._record_episode_outcomes()
                    self.assertEqual(task.extras["success_rate"], rates)
                    snapshots.append(rates)
        self.assertTrue(all(snapshot == snapshots[0] for snapshot in snapshots))

    def test_unfinished_and_initial_resets_do_not_enter_the_window(self):
        task = make_task(num_envs=3)
        task.reset_buf[:] = 1  # Initialization reset, no step has occurred.
        task._record_episode_outcomes()
        self.assertFalse(any(key.startswith("SuccessRate /")
                             for key in task.extras.get("success_rate", {})))
        self.assertFalse(task.episode_outcome_recorded.any().item())
        task.progress_buf[:] = 1
        task.reset_buf[:] = torch.tensor([1, 0, 0])
        task.pick_success_recorded[:] = True
        task._record_episode_outcomes()
        rates = task.extras["success_rate"]
        self.assertEqual(rates["SuccessWindow / completed"], 1)
        self.assertEqual(rates["SuccessWindow / successes"], 1)
        self.assertEqual(rates["SuccessRate / sugar_box"], 1.)
        self.assertEqual(task.episode_outcome_recorded.tolist(), [True, False, False])

    def test_window_uses_available_completed_episodes_as_denominator(self):
        task = make_task(num_envs=3)
        task.progress_buf[:] = 1
        task.reset_buf[:] = 1
        task.pick_success_recorded[:] = torch.tensor([True, False, True])
        task._record_episode_outcomes()
        rates = task.extras["success_rate"]
        self.assertEqual(rates["SuccessWindow / completed"], 3)
        self.assertEqual(rates["SuccessWindow / successes"], 2)
        self.assertAlmostEqual(rates["SuccessRate / sugar_box"], 2 / 3)

    def test_reward_triggered_termination_is_recorded_after_rewards(self):
        task = make_task(reward_scales={"reach": 1., "pick_up": 3.5})
        task.progress_buf += 1
        task.check_termination()
        self.assertFalse(task.reset_buf.item())
        # Legacy optional reach shaping also sets done. It ends the episode,
        # but cannot count as completing the ten-step grasp-and-lift target.
        task.compute_reward()
        self.assertTrue(task.reset_buf.item())
        self.assertFalse(task.pick_success_recorded.item())
        rates = task.extras["success_rate"]
        self.assertEqual(rates["SuccessWindow / completed"], 1)
        self.assertEqual(rates["SuccessWindow / successes"], 0)
        self.assertEqual(rates["SuccessRate / sugar_box"], 0.)

    def test_global_window_keeps_last_thousand_and_groups_objects_within_it(self):
        task = make_task(num_envs=1002)
        task.obj_list = ["sugar_box", "mustard_bottle"]
        task.progress_buf[:] = 1
        task.reset_buf[:] = 1
        # Simultaneous completions append in env-id order: the two earliest
        # successes are evicted, leaving only env 1001 successful in the window.
        task.pick_success_recorded[[0, 1, 1001]] = True
        task._record_episode_outcomes()
        rates = task.extras["success_rate"]
        self.assertEqual(rates["SuccessWindow / completed"], 1000)
        self.assertEqual(rates["SuccessWindow / successes"], 1)
        self.assertEqual(rates["SuccessRate / sugar_box"], 0.)
        self.assertAlmostEqual(rates["SuccessRate / mustard_bottle"], 1 / 500)
        self.assertAlmostEqual(rates["SuccessRate / total"], 1 / 1000)

    def test_sgs_overall_rate_counts_full_task_failures_and_excludes_other_successes(self):
        for tsil_enabled in (False, True):
            with self.subTest(tsil_enabled=tsil_enabled):
                task = make_task(num_envs=6)
                enable_sgs(task, [1, 0, 2, 0, 1, 2])
                task.tsil_enabled = tsil_enabled
                task.progress_buf[:] = 1
                task.reset_buf[:] = 1
                task.pick_success_recorded[:] = torch.tensor(
                    [True, False, True, True, True, True])
                task._record_episode_outcomes()
                rates = dict(task.extras["success_rate"])
                self.assertEqual(rates["SuccessWindow / completed"], 2)
                self.assertEqual(rates["SuccessWindow / successes"], 1)
                self.assertEqual(rates["SuccessRate / sugar_box"], .5)
                self.assertTrue(task.episode_outcome_recorded.all().item())
                # An excluded terminal episode is still handled once. Neither
                # reward/log repetition nor changing its config can recount it.
                task.active_config_id[:] = 0
                task._record_episode_outcomes()
                self.assertEqual(task.extras["success_rate"], rates)

    def test_sgs_full_task_filter_uses_family_names_and_configuration_mapping(self):
        task = make_task(num_envs=4)
        enable_sgs(task, [0, 1, 2, 3], family_ids=[2, 1, 0, 1],
                   family_names=["pregrasp", "full_task", "near_goal"])
        task.progress_buf[:] = 1
        task.reset_buf[:] = 1
        task.pick_success_recorded[:] = torch.tensor([True, False, True, True])
        task._record_episode_outcomes()
        rates = task.extras["success_rate"]
        self.assertEqual(rates["SuccessWindow / completed"], 2)
        self.assertEqual(rates["SuccessWindow / successes"], 1)
        self.assertEqual(rates["SuccessRate / sugar_box"], .5)

    def test_sgs_without_completed_full_task_omits_undefined_overall_rate(self):
        task = make_task(num_envs=4)
        enable_sgs(task, [1, 2, -1, 3])
        task.progress_buf[:] = 1
        task.reset_buf[:] = 1
        task.pick_success_recorded[:] = True
        task._record_episode_outcomes()
        rates = task.extras["success_rate"]
        self.assertEqual(rates["SuccessWindow / completed"], 0)
        self.assertEqual(rates["SuccessWindow / successes"], 0)
        self.assertFalse(any(key.startswith("SuccessRate /") for key in rates))
        self.assertTrue(task.episode_outcome_recorded.all().item())
        task._record_episode_outcomes()
        self.assertEqual(task.extras["success_rate"], rates)

    def test_sgs_initial_reset_is_not_a_full_task_outcome(self):
        task = make_task(num_envs=3)
        enable_sgs(task, [0, 1, 2])
        task.reset_buf[:] = 1
        task.pick_success_recorded[:] = True
        task._record_episode_outcomes()
        self.assertEqual(task.success_window.metrics(task.obj_list)[
            "SuccessWindow / completed"], 0)
        self.assertFalse(task.episode_outcome_recorded.any().item())

    def test_sgs_window_contains_last_thousand_full_task_episodes(self):
        task = make_task(num_envs=2002)
        enable_sgs(task, [0] * 1001 + [1] * 1001)
        task.progress_buf[:] = 1
        task.reset_buf[0] = 1
        task.pick_success_recorded[0] = True
        task._record_episode_outcomes()
        # More than a global window of easier completions must not evict the
        # existing full-task success, nor change its rate or denominator.
        task.reset_buf.zero_()
        task.reset_buf[1001:] = 1
        task.pick_success_recorded[1001:] = True
        task._record_episode_outcomes()
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / completed"], 1)
        self.assertEqual(task.extras["success_rate"]["SuccessRate / sugar_box"], 1.)
        task.reset_buf.zero_()
        task.reset_buf[1:1000] = 1
        task._record_episode_outcomes()
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / completed"], 1000)
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / successes"], 1)
        self.assertEqual(task.extras["success_rate"]["SuccessRate / sugar_box"], .001)
        task.reset_buf.zero_()
        task.reset_buf[1000] = 1
        task._record_episode_outcomes()
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / completed"], 1000)
        self.assertEqual(task.extras["success_rate"]["SuccessWindow / successes"], 0)
        self.assertEqual(task.extras["success_rate"]["SuccessRate / sugar_box"], 0.)

    def test_disabled_sgs_keeps_all_completed_baseline_episodes(self):
        task = make_task(num_envs=3)
        enable_sgs(task, [0, 1, 2])
        task.sgs_enabled = False
        task.progress_buf[:] = 1
        task.reset_buf[:] = 1
        task.pick_success_recorded[:] = torch.tensor([False, True, True])
        task._record_episode_outcomes()
        rates = task.extras["success_rate"]
        self.assertEqual(rates["SuccessWindow / completed"], 3)
        self.assertEqual(rates["SuccessWindow / successes"], 2)
        self.assertAlmostEqual(rates["SuccessRate / sugar_box"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
