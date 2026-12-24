"""Level02 wheel contacts and reward accounting, without Isaac Gym."""

from types import MethodType
import unittest

import torch

from test_d1_table_chassis_collision import ASSET, environment
from test_sgs_env import source_method
from utils.d1_piper_asset import read_wheel_cylinders
from utils.table_collision import conveyor_chassis_contact, conveyor_wheel_contact, conveyor_wheel_prediction


class WheelTableTests(unittest.TestCase):
    def setUp(self):
        names = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
        self.cylinders = torch.tensor(read_wheel_cylinders(ASSET, names), dtype=torch.float)
        self.walls = torch.tensor([[[0., 0., .1], [1., 0., .1]]])
        self.half = torch.tensor([[.1, 1., .3], [.1, 1., .3]])

    def test_both_sides_all_wheels_and_ground_traction(self):
        n = 11
        pos = torch.zeros(n, 4, 3)
        pos[..., 0] = .5
        rot = torch.zeros(n, 4, 4)
        rot[..., 3] = 1.
        wheels = torch.zeros_like(pos)
        walls = torch.zeros(n, 2, 3)
        wheels[..., 2] = 90.  # normal ground support
        for i in range(n):
            j = i % 4
            pos[i, j, 0] = -.187
            wheels[i, j, 0] = -4.
            walls[i, 0, 0] = 6.
        pos[1, 1, 0] = 1.187
        wheels[1, 1, 0] = 4.
        walls[1, :, 0] = torch.tensor([0., -6.])
        wheels[4, 0, 0] = 0.   # only ground support
        walls[5, 0, 0] = 0.    # traction without a wall reaction
        walls[6, :, 0] = torch.tensor([0., 6.])  # reaction on the other table
        pos[7, 3, 0] -= .01    # too far from the face
        pos[8, 0, 1] = 1.2     # past the table end
        pos[9, 1, 2] = .6      # above the wall
        wheels[10, 2, 0] = 4.  # same direction as table force
        hits = conveyor_wheel_contact(pos, rot, self.cylinders, self.walls.expand(n, -1, -1),
                                      self.half, wheels, walls)
        self.assertEqual(hits.tolist(), [True] * 4 + [False] * 7)

    def test_yaw_rotates_both_axle_and_offset(self):
        # FL points along world X after a quarter turn. Its X projection is
        # now about 22 mm, and the wheel center is 25 mm left of the link.
        pos = torch.tensor([[[-.187, 0., 0.]], [[-.097, 0., 0.]]])
        rot = torch.tensor([[[0., 0., .5 ** .5, .5 ** .5]]]).expand(2, -1, -1)
        wheels = torch.tensor([[[-4., 0., 90.]]]).expand(2, -1, -1)
        walls = torch.tensor([[[4., 0., 0.], [0., 0., 0.]]]).expand(2, -1, -1)
        hits = conveyor_wheel_contact(pos, rot, self.cylinders[:1], self.walls.expand(2, -1, -1),
                                      self.half, wheels, walls)
        self.assertEqual(hits.tolist(), [False, True])

    def test_prediction_is_signed_bounded_and_uses_nearest_rim(self):
        # Wheel axle along Y. Gap on the left = .23 - .10 - .10 = .03 m.
        cylinder = torch.tensor([[0., 0., 0., 0., 1., 0., .10, .02]]).repeat(2, 1)
        v = torch.tensor([.11, .05, -.8, .8, -.11, .11, .11, .11, .11, -.11, .11, .11])
        n = len(v)
        pos = torch.zeros(n, 2, 3)
        pos[:, :, 0] = torch.tensor([-.8, -.23])
        pos[4:6, 1, 0] = 1.23  # approaching from the right
        pos[6, :, 1] = 1.05  # open end
        pos[7, :, 2] = .55   # above the table
        pos[10, 1, 0] = -.199  # touching, clearance clamped to zero
        pos[11, 1, 0] = -.30   # 10 cm is enough at this speed
        q = torch.zeros(n, 2, 4)
        q[..., 3] = 1.
        base = q[:, 0].clone()
        base[8, 2:] = .5 ** .5  # drive parallel
        base[9, 2:] = torch.tensor([1., 0.])  # reversing toward table
        cost = conveyor_wheel_prediction(pos, q, cylinder, self.walls.expand(n, -1, -1), self.half, base, v)
        torch.testing.assert_close(cost, torch.tensor([.5, 0., 0., 1., .5, 0., 0., 0., 0., .5, 11./12, 0.]))

    def test_prediction_and_contact_costs_add_once_and_leave_raw_score_unchanged(self):
        env = environment()
        env._wheel_prediction = torch.tensor([.5, 1., 0., 0.])
        env.wheel_table_collision = torch.tensor([False, True, True, False])
        env.extras = {}
        env.cfg = {"reward": {"only_positive_rewards": False}}
        env.rew_buf = torch.zeros(4)
        env.reward_scales = {"wheel_prediction": -.10, "wheel_table": -.05}
        env.reward_component_names = env.reward_names = list(env.reward_scales)
        env.reward_functions = [MethodType(source_method(
            "d1_piper_pickmulti.py", "D1PiperPickMulti", "_reward_" + name), env)
            for name in env.reward_names]
        env.episode_sums = {k: torch.zeros(4) for k in env.reward_scales}
        env.episode_metric_sums = {k: torch.zeros(4) for k in env.reward_scales}
        source_method("b1z1_base.py", "B1Z1Base", "compute_reward")(env)
        torch.testing.assert_close(env.rew_buf, torch.tensor([-.05, -.15, -.05, 0.]))
        torch.testing.assert_close(env._wheel_prediction, torch.tensor([.5, 1., 0., 0.]))
        self.assertEqual(env.extras["diagnostics"]["Wheel table / prediction step fraction"].item(), .5)

    def test_substep_latch_and_single_penalty_on_terminal_step(self):
        env = environment()
        env._wall_centers = self.walls.expand(4, -1, -1)
        env._wall_half_extents = self.half
        env._wheel_body_ids = torch.tensor([env.body_names_to_idx["wheel_link"],
                                           env.body_names_to_idx["arm_link"]])
        env._wheel_cylinders = self.cylinders[:2]
        # Append the two table actors after the robot, as in Gym.
        env._wall_body_ids = torch.arange(2) + env._contact_forces.size(1)
        env._contact_forces = torch.cat([env._contact_forces, torch.zeros(4, 2, 3)], dim=1)
        env.wheel_table_collision = torch.zeros(4, dtype=torch.bool)
        env._update_table_chassis_collision.__func__.__globals__.update(
            conveyor_chassis_contact=conveyor_chassis_contact, conveyor_wheel_contact=conveyor_wheel_contact)
        env._rigid_body_pos[..., 0] = -2.  # keep the chassis clear of the table
        env._rigid_body_pos[0, env._wheel_body_ids, 0] = -.187
        env._contact_forces[0, env._wheel_body_ids, 0] = -4.
        env._contact_forces[0, env._wall_body_ids[0], 0] = 8.
        env._update_table_chassis_collision()
        env._contact_forces.zero_()
        env._update_table_chassis_collision()
        self.assertFalse(env.table_chassis_collision.any())
        self.assertEqual(env.wheel_table_collision.tolist(), [True, False, False, False])

        env.extras = {}
        env.cfg = {"reward": {"only_positive_rewards": False}}
        env.rew_buf = torch.zeros(4)
        env.reward_scales = {"wheel_table": -.2, "termination": -1.}
        env.reward_component_names = tuple(env.reward_scales)
        env.episode_sums = {k: torch.zeros(4) for k in env.reward_scales}
        env.episode_metric_sums = {k: torch.zeros(4) for k in env.reward_scales}
        env.reward_names = ["wheel_table"]
        env.reward_functions = [MethodType(source_method(
            "d1_piper_pickmulti.py", "D1PiperPickMulti", "_reward_wheel_table"), env)]
        terminal = torch.tensor([True, True, False, False])
        env._reward_termination = lambda: (terminal.float(), terminal)
        source_method("b1z1_base.py", "B1Z1Base", "compute_reward")(env)
        torch.testing.assert_close(env.rew_buf, torch.tensor([-1.2, -1., 0., 0.]))
        self.assertEqual(env.episode_metric_sums["wheel_table"].tolist(), [1., 0., 0., 0.])
        self.assertAlmostEqual(env.extras["reward_components"]["wheel_table"].item(), -.05)
        self.assertEqual(env.extras["diagnostics"]["Wheel table / contact step fraction"].item(), .25)


if __name__ == "__main__":
    unittest.main()
