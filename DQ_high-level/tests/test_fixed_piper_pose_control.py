"""CPU tests of fixed Piper commands, IK targets and motor hold without a scene."""
from types import SimpleNamespace
import unittest

from test_pick_task import FixedPiperPickMulti, make_task  # Isaac Gym before torch
import torch


def controller():
    env = make_task(task_cls=FixedPiperPickMulti, num_envs=2)
    env.cfg["env"].update(actionScaling="normalized", useTanh=False,
                          eeDeltaPositionLimit=.0448, eeDeltaRotationLimit=.08,
                          eeLinearSpeedLimit=.28, eeAngularSpeedLimit=.50)
    env.robot_spec = SimpleNamespace(arm_base_position=(0., 0., 0.), gripper_open=(.05, -.05))
    env.stu_distill = env.arm_delay = False
    env.total_timesteps = 100
    env.dt, env.control_freq_low = .02, 7
    env.sim_params = SimpleNamespace(dt=.005)
    env.actions = torch.zeros(2, 7)
    env.clipped_actions = torch.zeros_like(env.actions)
    env.action_history_buf = torch.zeros(2, 2, 7)
    env.command_history_buf = torch.zeros_like(env.action_history_buf)
    env.arm_orientation_representation = "rotation6d"
    env.ee_orn = torch.tensor([[0., 0., .6, .8]]).repeat(2, 1)
    env.curr_ee_goal_orn_quat = torch.tensor([[0., 0., 0., 1.]]).repeat(2, 1)
    env.curr_ee_goal_orn_rpy = torch.zeros(2, 3)
    env.curr_ee_goal_cart[:] = torch.tensor([.4, 0., .3])
    env.arm_ids, env.finger_ids = torch.arange(6), torch.arange(6, 8)
    env.gripper_idx = 1
    env.jacobian_whole = torch.eye(6, 8).expand(2, 1, -1, -1)
    env._dof_pos = torch.tensor([[.1] * 6 + [.012, -.012]]).repeat(2, 1)
    env._dof_vel = torch.zeros_like(env._dof_pos)
    env._last_dof_vel = torch.zeros_like(env._dof_pos)
    env.dof_limits_lower, env.dof_limits_upper = -torch.ones(8), torch.ones(8)
    env.gripper_dof_pos = torch.zeros(2, 2)
    env._arm_position_target = torch.full((2, 6), .5)
    env.episode_counter = torch.zeros(2, dtype=torch.long)
    env._arm_target_episode = env.episode_counter.clone()
    env._piper_ik = SimpleNamespace(solve=lambda xyz, quat, q: torch.ones_like(q))
    env.perception = SimpleNamespace(measured=torch.tensor([False, True]))
    return env


class FixedPoseControlTests(unittest.TestCase):
    def test_physics_tick_limits_combined_tcp_motion(self):
        env = controller()
        goals = env.pre_physics_step(torch.ones_like(env.actions))
        for scale in (.1, 1., 5.):
            env.jacobian_whole = (torch.eye(6, 8) * scale).expand(2, 1, -1, -1)
            previous = env._arm_position_target.clone()
            step = env.get_all_pos_targets(*goals)[:, :6] - previous
            v = scale * step[1] / env.sim_params.dt
            self.assertLessEqual(v[:3].norm().item(), .28002)
            self.assertLessEqual(v[3:].norm().item(), .50002)
            self.assertLessEqual(step.abs().max().item(), .005001)

    def test_without_perception_fixed_arm_executes_both_rows(self):
        env = controller()
        env.perception = None
        targets = env.get_all_pos_targets(*env.pre_physics_step(torch.ones_like(env.actions)))
        torch.testing.assert_close(targets[0], targets[1])
        torch.testing.assert_close(targets[0, 6:], torch.tensor([.05, -.05]))

    def test_hold_replaces_pending_targets_and_stays_latched_until_detection(self):
        env = controller()
        raw = torch.ones_like(env.actions)
        measured = env._dof_pos.clone()
        goals = env.pre_physics_step(raw)
        for field in (env.actions, env.clipped_actions, env.action_history_buf[:, -1],
                      env.command_history_buf[:, -1]):
            torch.testing.assert_close(field[0], torch.zeros(7))
        torch.testing.assert_close(raw, torch.ones_like(raw))
        torch.testing.assert_close(goals[0][0], env.ee_pos[0])
        torch.testing.assert_close(goals[1][0], env.ee_orn[0])
        for _ in range(3):
            targets = env.get_all_pos_targets(*goals)
            torch.testing.assert_close(targets[0], measured[0])
        self.assertGreater(targets[1, 0], .5)
        torch.testing.assert_close(targets[1, 6:], torch.tensor([.05, -.05]))
        torch.testing.assert_close(env._dof_pos, measured)

        # A contact briefly displaces the arm and jaws. The PD controller
        # must restore the original hold rather than follow the displacement.
        env._dof_pos[0, 0] += .01
        env._dof_pos[0, 6] += .005
        env.ee_pos[0, 0] += .01
        goals = env.pre_physics_step(-raw)
        targets = env.get_all_pos_targets(*goals)
        torch.testing.assert_close(targets[0], measured[0])
        env.d1_arm_kp, env.d1_arm_kd, env.d1_arm_effort = 10., 1., torch.ones(6)
        env._arm_gravity_compensation = lambda: torch.zeros(2, 6)
        env.gripper_control = dict(kp=10., kd=1., effortLimit=1.)
        torque = env._compute_torques(None)
        self.assertLess(torque[0, 0], 0.)
        self.assertLess(torque[0, 6], 0.)
        env.perception.measured[0] = True
        raw.zero_()
        raw[0, 0] = .5
        goals = env.pre_physics_step(raw)
        torch.testing.assert_close(goals[0][0], env.ee_pos[0] + torch.tensor([.0224, 0., 0.]))
        torch.testing.assert_close(goals[1][0], env.ee_orn[0])
        self.assertGreater(env.get_all_pos_targets(*goals)[0, 0], measured[0, 0])

    def test_reset_during_dropout_latches_new_joints_and_keeps_reset_goal(self):
        env = controller()
        raw = torch.ones_like(env.actions)
        env.get_all_pos_targets(*env.pre_physics_step(raw))
        env.episode_counter[0] += 1
        env._dof_pos[0] = torch.tensor([.2] * 6 + [.05, -.05])
        env.curr_ee_goal_cart[0] = torch.tensor([.3, 0., .42])
        targets = env.get_all_pos_targets(*env.pre_physics_step(raw))
        torch.testing.assert_close(targets[0], env._dof_pos[0])
        torch.testing.assert_close(env.curr_ee_goal_cart[0], torch.tensor([.3, 0., .42]))

    def test_norm_limits_follow_randomized_period_and_missing_keys_keep_old_scaling(self):
        env = controller()
        raw = torch.ones_like(env.actions)
        for cycles in (7, 8):
            env.control_freq_low = cycles
            env.pre_physics_step(raw)
            duration = env.dt * cycles
            self.assertAlmostEqual(env.delta_goal_cart[1].norm().item(), duration * .28)
            self.assertAlmostEqual(env.delta_goal_orn[1].norm().item(), duration * .50)
        del env.cfg["env"]["eeLinearSpeedLimit"], env.cfg["env"]["eeAngularSpeedLimit"]
        env.pre_physics_step(raw)
        torch.testing.assert_close(env.delta_goal_cart[1], torch.full((3,), .0448))
        torch.testing.assert_close(env.delta_goal_orn[1], torch.full((3,), .08))

    def test_legacy_raw_and_tanh_respect_same_limits_and_do_not_change_ppo_samples(self):
        env = controller()
        raw = torch.full_like(env.actions, 2.)
        for mode, tanh in (("normalized", False), ("legacy", False), ("legacy", True)):
            env.cfg["env"].update(actionScaling=mode, useTanh=tanh)
            for cycles in (7, 10):
                with self.subTest(mode=mode, tanh=tanh, cycles=cycles):
                    env.control_freq_low = cycles
                    env.pre_physics_step(raw)
                    duration = env.dt * cycles
                    self.assertAlmostEqual(env.delta_goal_cart[1].norm().item(), min(.0448, duration * .28))
                    self.assertAlmostEqual(env.delta_goal_orn[1].norm().item(), min(.08, duration * .50))
                    torch.testing.assert_close(raw, torch.full_like(raw, 2.))


if __name__ == "__main__":
    unittest.main()
