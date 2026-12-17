"""CPU checks for the velocity samples used by the Piper acceleration penalty."""

import ast
import math
import unittest
from unittest.mock import Mock

import torch

import test_gripper_control as control


def load_penalty():
    path = control.SOURCE.with_name("d1_piper_pickmulti.py")
    method = next(node for node in ast.walk(ast.parse(path.read_text()))
                  if isinstance(node, ast.FunctionDef) and node.name == "_reward_acc_penalty")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[method.name]


refresh = control.source_method("_refresh_sim_tensors")
penalty = load_penalty()


class FixedArmVelocityTests(unittest.TestCase):
    def setUp(self):
        helper = control.GripperControlTests()
        env = helper.environment([0., 0.], lower=[-.05, -.05], upper=[.05, .05])
        helper.prepare_step(env)
        env.fixed_arm = True
        for name in ("actions", "clipped_actions", "action_history_buf", "command_history_buf"):
            setattr(env, name, getattr(env, name)[..., :7])
        env.dt = .02
        env.arm_ids = torch.arange(6)
        env._last_dof_vel = torch.zeros_like(env._dof_vel)
        env.gym, env.sim = Mock(), object()
        env._update_base_yaw_quat = Mock()
        env.sensor_indices = []
        self.env = env

    def test_action_interval_survives_refresh_and_resamples_after_reset(self):
        env = self.env
        for cycles in (7, 8):
            with self.subTest(cycles=cycles):
                env.control_freq_low = cycles
                if cycles == 8:
                    env._dof_vel[0].zero_()  # Only the first environment reset.
                env.pre_physics_step(env.actions.clone())
                # A 10 rad/s² acceleration on one arm. Finger movement in the
                # other environment should make no contribution.
                env._dof_vel[0, 3] += 10. * cycles * env.dt
                env._dof_vel[1, 6:] += 1.
                refresh(env)
                refresh(env)  # post_physics_step refreshes again without simulate.
                reward, _ = penalty(env)
                torch.testing.assert_close(reward, torch.tensor([1. - math.exp(-1.), 0.]))

    def test_mobile_uses_legacy_velocity_cache_and_low_level_period(self):
        env = self.env
        env.fixed_arm = False
        refresh(env)
        env._dof_vel[:, 0] += env.dt
        reward, _ = penalty(env)
        torch.testing.assert_close(reward, torch.full((2,), 1. - math.exp(-1.)))
        refresh(env)
        torch.testing.assert_close(penalty(env)[0], torch.zeros(2))


if __name__ == "__main__":
    unittest.main()
