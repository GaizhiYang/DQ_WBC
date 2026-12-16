"""D1 conveyor configuration, ordinary resets and physics submissions on CPU."""

from types import SimpleNamespace
import unittest

import torch

from test_level03_reset import environment
from test_sgs_env import SimSubmission, euler_from_quat, quat_from_euler_xyz, source_method
from utils.config import level02_conveyor_config
from utils.margin_task import InterceptionMarginMixin


start = source_method("b1z1_pickmulti.py", "B1Z1PickMulti", "_start_conveyor")
stage = source_method("b1z1_base.py", "B1Z1Base", "_stage_conveyor")
control = source_method("b1z1_base.py", "B1Z1Base", "floating_table_control")


def conveyor(n):
    env = environment(count=n, level="Level02")
    cfg = env.conveyor_cfg = level02_conveyor_config({})
    env.level02_speed_range = (cfg["minSpeed"], cfg["maxSpeed"])
    env.robot_start_distance_range = (2., 2.)
    env.table_dims = SimpleNamespace(y=cfg["length"])
    env.sim_params = SimpleNamespace(dt=.005)
    env.table_start_pose.p.y = env.cube_start_pose.p.y = 0.
    env._root_states = torch.zeros(n * 3, 13)
    env._robot_root_states, env._table_root_states, env._cube_root_states = (
        env._root_states.view(n, 3, 13).unbind(1))
    env._conveyor_roots = env._table_root_states.clone()
    env._conveyor_faces = torch.tensor([[0., 0., 0., 1.], [1., 0., 0., 0.]])
    env._conveyor_face = 0
    env._conveyor_ids = torch.arange(n, dtype=torch.int32) * 3 + 1
    env._stage_conveyor = lambda: stage(env)
    env.sim, env.gym = object(), SimSubmission()
    return env


class ConveyorTests(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(level02_conveyor_config({}), {
            "minSpeed": .30, "maxSpeed": .5, "width": .5, "length": 4., "entryInset": .5,
            "minHeight": .3, "maxHeight": .6, "objectYawLimitDeg": 180.})
        for invalid in ({"minSpeed": .51}, {"minSpeed": 0}, {"maxSpeed": float("nan")},
                        {"minHeight": .61}, {"minHeight": 0}, {"maxHeight": float("inf")},
                        {"objectYawLimitDeg": 181}, {"objectYawLimitDeg": 0},
                        {"width": -1}, {"entryInset": 2}, {"yaw": .1}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                level02_conveyor_config({"level02Conveyor": invalid})

    def test_height_and_world_yaw_ranges_only_change_on_the_conveyor(self):
        def span(low, high, shape, device):
            return torch.linspace(low, high, torch.Size(shape).numel(), device=device).reshape(shape)

        fixed = {"minHeight": .42, "maxHeight": .42, "objectYawLimitDeg": 60.}
        for level, settings, low, high, angle in (
                ("Level02", {}, .3, .6, 180.), ("Level02", fixed, .42, .42, 60.),
                ("Level02", None, .5, .6, 15.), ("Level03", None, .5, .6, 15.)):
            with self.subTest(level=level, conveyor=settings):
                env = environment(count=5, level=level, random_sampler=span)
                if settings is not None:
                    env.conveyor_cfg = level02_conveyor_config({"level02Conveyor": settings})
                env._reset_actors(torch.arange(5))
                heights = torch.linspace(low, high, 5)
                torch.testing.assert_close(env.table_heights, heights)
                torch.testing.assert_close(env._table_root_states[:, 2], heights - env.table_dimz / 2)
                torch.testing.assert_close(env._cube_root_states[:, 2], heights + env.init_height)
                # The fixture rests on its side. World Z rotation preserves its 90-degree roll.
                yaw = torch.deg2rad(torch.linspace(-angle, angle, 5))
                expected = quat_from_euler_xyz(torch.full_like(yaw, torch.pi / 2), torch.zeros_like(yaw), yaw)
                torch.testing.assert_close(env._cube_root_states[:, 3:7], expected)
                robot_yaw = euler_from_quat(env._robot_root_states[:, 3:7])[2]
                torch.testing.assert_close(robot_yaw, torch.deg2rad(torch.linspace(-15., 15., 5)))

    def test_reset_and_privileged_forecast_match_both_directions(self):
        torch.manual_seed(44)
        env = conveyor(512)
        ids = torch.arange(env.num_envs)
        env._reset_actors(ids)
        start(env, ids)
        v = env.vel_line_forward_y_level02
        self.assertTrue(((.30 <= v.abs()) & (v.abs() <= .5)).all())
        self.assertLess(float(v.abs().min()), .31)
        self.assertLess(float(v.min()), -.49)
        self.assertGreater(float(v.max()), .49)
        self.assertFalse(env.lin_circle_select.any())
        self.assertFalse(env.table_commands[:, [0, 2, 5]].any())
        torch.testing.assert_close(env.table_commands[:, 1], v)
        torch.testing.assert_close(env._cube_root_states[:, 1], -1.5 * v.sign())
        torch.testing.assert_close(env._cube_root_states[:, 8], v)
        torch.testing.assert_close(env._robot_root_states[:, 1], env._cube_root_states[:, 1])
        torch.testing.assert_close(env._robot_root_states[:, 0], torch.full_like(v, -2.))
        velocity, yaw_rate = InterceptionMarginMixin._margin_table_twist(env, ids)
        torch.testing.assert_close(velocity[:, 1], v)
        self.assertFalse(velocity[:, 0].any() or yaw_rate.any())

    def test_partial_reset_and_ticks_only_drive_the_belt(self):
        env = conveyor(4)
        ids = torch.arange(4)
        env._reset_actors(ids)
        start(env, ids)
        env._cube_root_states[1::2, 2] += .25
        env._cube_root_states[1::2, 8] = -.08
        carried = env._cube_root_states[1::2].clone()
        commands = env.table_commands[1::2].clone()
        env._reset_actors(ids[::2])
        start(env, ids[::2])
        for tick in range(4):
            env._table_root_states.fill_(7.)  # Disturb the belt before each physics tick.
            control(env)
            roots = env.gym.root_payloads[-1][env._conveyor_ids.long()]
            torch.testing.assert_close(env.gym.actor_ids[-1], env._conveyor_ids)
            torch.testing.assert_close(roots[:, 8], env.vel_line_forward_y_level02)
            torch.testing.assert_close(roots[:, 1] + .005 * roots[:, 8], torch.zeros(4))
            torch.testing.assert_close(roots[:, 2], env.table_heights - env.table_dimz / 2)
            # Repeating one face across teleports makes PhysX brake the cargo.
            expected_face = env._conveyor_faces[(tick + 1) % 2]
            torch.testing.assert_close(roots[:, 3:7], expected_face.expand(4, -1))
            self.assertFalse(roots[:, [0, 4, 5, 7, 9, 10, 11, 12]].any())
            torch.testing.assert_close(env._cube_root_states[1::2], carried)
            torch.testing.assert_close(env.table_commands[1::2], commands)


if __name__ == "__main__":
    unittest.main()
