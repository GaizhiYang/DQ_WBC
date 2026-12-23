"""Exercise production Level03 actor placement without a simulator/GPU."""

import ast
from copy import deepcopy
import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from test_sgs_env import NAMESPACE, method_node, euler_from_quat
from utils.config import level03_reset_config


SETTINGS = {"horizontalFovDeg": 120., "distanceRange": [2., 3.],
            "tableYawRangeDeg": [-180., 180.]}


def random_float(low, high, shape, device):
    return (high - low) * torch.rand(shape, device=device) + low


def sampling_class(random_sampler=random_float):
    # Execute the real reset hierarchy, including super(), so table/object/robot
    # ordering and their shared reference frames are part of each test.
    base = ast.ClassDef(
        name="B1Z1Base", bases=[ast.Name(id="SimpleNamespace", ctx=ast.Load())],
        keywords=[], decorator_list=[], body=[
            method_node("b1z1_base.py", "B1Z1Base", "_reset_actors")])
    task = ast.ClassDef(
        name="B1Z1PickMulti", bases=[ast.Name(id="B1Z1Base", ctx=ast.Load())],
        keywords=[], decorator_list=[], body=[
            method_node("b1z1_pickmulti.py", "B1Z1PickMulti", name)
            for name in ("_reset_table", "_reset_objs", "_reset_actors")])
    namespace = dict(NAMESPACE, SimpleNamespace=SimpleNamespace, np=np,
                     level03_reset_config=level03_reset_config,
                     torch_rand_float=random_sampler)
    module = ast.Module(body=[base, task], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), __file__, "exec"), namespace)
    return namespace["B1Z1PickMulti"]


def environment(count=2048, level="Level03", settings=SETTINGS, random_sampler=random_float):
    env = sampling_class(random_sampler)()
    env.num_envs, env.device, env.table_level = count, "cpu", level
    env.conveyor_cfg = None
    env.level01_motion_cfg = None
    env.level01_speed_range = (0., .15)
    env.level02_speed_range = (.15, .30)  # Legacy B1 fixture.
    env.cfg = {"env": {"robotStartHeight": .45}}
    if settings is not None:
        env.cfg["env"]["level03Reset"] = deepcopy(settings)
    env.level03_reset_cfg = level03_reset_config(env.cfg["env"])
    # The old override deliberately disagrees with the new distance range: it
    # must not silently override the requested Level03 geometry.
    env.robot_start_distance_range = [.8, .9]
    for name in ("robot", "table", "cube"):
        roots = torch.zeros(count, 13)
        roots[:, :3] = torch.tensor([-.85, 2., .45])
        roots[:, 6] = 1.
        setattr(env, "_" + name + "_root_states", roots.clone())
        setattr(env, "_initial_" + name + "_root_states", roots.clone())
    env._dof_pos = torch.zeros(count, 24)
    env._dof_vel = torch.zeros_like(env._dof_pos)
    env._initial_dof_pos = env._dof_pos.clone()
    env._initial_dof_vel = env._dof_vel.clone()
    env.randomize_gripper_reset = False
    env.update_roboinfo = lambda: None
    env.ee_pos = torch.zeros(count, 3)
    env.arm_base = torch.zeros_like(env.ee_pos)
    for name in ("vel_line_forward_y", "vel_line_forward_y_level02", "vel_line_forward_y_level03",
                 "vel_line_forward_x", "vel_angular_yaw", "vel_line_z", "vel_line_z_fix"):
        setattr(env, name, torch.zeros(count))
    env.lin_circle_select = torch.zeros(count, dtype=torch.bool)
    env.surpass_dist_flag = torch.zeros(count, dtype=torch.bool)
    env.table_start_pose = SimpleNamespace(
        p=SimpleNamespace(x=0., y=2., z=.45),
        r=SimpleNamespace(x=0., y=0., z=0., w=1.))
    env.cube_start_pose = deepcopy(env.table_start_pose)
    env.table_dimz = .1
    env.table_heights = torch.full((count,), .5)
    env.table_commands = torch.zeros(count, 6)
    env.init_height = torch.full((count,), .045)
    env.init_quat = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)]).repeat(count, 1)
    return env


def relative_position(env, object_name="table"):
    delta = getattr(env, "_" + object_name + "_root_states")[:, :2] - env._robot_root_states[:, :2]
    yaw = euler_from_quat(env._robot_root_states[:, 3:7])[2]
    angle = torch.atan2(delta[:, 1], delta[:, 0]) - yaw
    angle = torch.atan2(torch.sin(angle), torch.cos(angle))
    return delta.norm(dim=-1), angle


class Level03ResetTests(unittest.TestCase):
    def test_table_and_object_start_in_robot_relative_sector_at_true_planar_distance(self):
        torch.manual_seed(43)
        env = environment()
        env._reset_actors(torch.arange(env.num_envs))
        for name in ("table", "cube"):
            radius, angle = relative_position(env, name)
            self.assertTrue(bool(((radius >= 2. - 1e-6) & (radius <= 3. + 1e-6)).all()))
            self.assertLessEqual(float(angle.abs().max()), math.pi / 3 + 1e-6)
            self.assertLess(float(radius.min()), 2.05)
            self.assertGreater(float(radius.max()), 2.95)
            self.assertLess(float(angle.min()), math.radians(-55.))
            self.assertGreater(float(angle.max()), math.radians(55.))
        torch.testing.assert_close(env._cube_root_states[:, :2], env._table_root_states[:, :2])
        torch.testing.assert_close(env._cube_root_states[:, 2], env.table_heights + env.init_height)
        torch.testing.assert_close(env._robot_root_states[:, 2], torch.full((env.num_envs,), .45))

    def test_table_yaw_spans_full_circle_and_carrier_starts_at_rest(self):
        torch.manual_seed(44)
        env = environment()
        env._reset_actors(torch.arange(env.num_envs))
        roll, pitch, yaw = euler_from_quat(env._table_root_states[:, 3:7])
        self.assertLess(float(yaw.min()), math.radians(-170.))
        self.assertGreater(float(yaw.max()), math.radians(170.))
        for low in (-math.pi, -math.pi / 2, 0., math.pi / 2):
            self.assertTrue(bool(((yaw >= low) & (yaw < low + math.pi / 2)).any()))
        self.assertEqual(torch.count_nonzero(roll).item(), 0)
        self.assertEqual(torch.count_nonzero(pitch).item(), 0)
        for name in ("table", "cube"):
            self.assertEqual(torch.count_nonzero(getattr(env, "_" + name + "_root_states")[:, 7:13]).item(), 0)

    def test_sector_boundary_is_relative_to_robot_yaw_not_world_x(self):
        def upper_endpoint(low, high, shape, device):
            return torch.full(shape, float(high), device=device)

        env = environment(count=4, random_sampler=upper_endpoint)
        env._reset_actors(torch.arange(env.num_envs))
        radius, angle = relative_position(env)
        torch.testing.assert_close(radius, torch.full((4,), 3.))
        torch.testing.assert_close(angle, torch.full((4,), math.pi / 3))
        delta = env._table_root_states[:, :2] - env._robot_root_states[:, :2]
        self.assertTrue(bool((torch.atan2(delta[:, 1], delta[:, 0]) > math.pi / 3).all()))

    def test_partial_reset_leaves_other_actor_states_unchanged(self):
        env = environment(count=8)
        ids = torch.tensor([0, 2, 7])
        untouched = torch.tensor([1, 3, 4, 5, 6])
        names = ("_robot_root_states", "_table_root_states", "_cube_root_states", "table_heights",
                 "table_commands", "_dof_pos", "_dof_vel")
        before = {name: getattr(env, name).clone() for name in names}
        env._reset_actors(ids)
        for name in names:
            torch.testing.assert_close(getattr(env, name)[untouched], before[name][untouched], msg=name)
        radius, angle = relative_position(env)
        self.assertTrue(bool(((radius[ids] >= 2.) & (radius[ids] <= 3.)).all()))
        self.assertTrue(bool((angle[ids].abs() <= math.pi / 3).all()))

    def test_missing_config_and_non_level03_preserve_legacy_reset(self):
        legacy = environment(count=32, settings=None)
        ignored = environment(count=32, level="Level02")
        torch.manual_seed(67)
        legacy._reset_actors(torch.arange(legacy.num_envs))
        torch.manual_seed(67)
        ignored._reset_actors(torch.arange(ignored.num_envs))
        for name in ("_robot_root_states", "_table_root_states", "_cube_root_states", "table_heights"):
            torch.testing.assert_close(getattr(legacy, name), getattr(ignored, name), msg=name)
        radius, _ = relative_position(legacy)
        self.assertTrue(bool(((radius >= .8) & (radius <= .9)).all()))
        self.assertEqual(torch.count_nonzero(legacy._table_root_states[:, 3:6]).item(), 0)


class Level03ResetConfigTests(unittest.TestCase):
    def test_missing_key_preserves_old_saved_runs_and_valid_config_is_not_mutated(self):
        self.assertIsNone(level03_reset_config({}))
        supplied = {"level03Reset": deepcopy(SETTINGS)}
        before = deepcopy(supplied)
        actual = level03_reset_config(supplied)
        self.assertEqual(actual, SETTINGS)
        self.assertEqual(supplied, before)

    def test_malformed_or_unusable_layouts_fail_validation(self):
        invalid = [[], True, {**SETTINGS, "horizontalFovDeg": 0.},
                   {**SETTINGS, "horizontalFovDeg": 361.},
                   {**SETTINGS, "horizontalFovDeg": float("nan")},
                   {**SETTINGS, "distanceRange": [-1., 3.]},
                   {**SETTINGS, "distanceRange": [3., 2.]},
                   {**SETTINGS, "distanceRange": [2.]},
                   {**SETTINGS, "distanceRange": [2., float("inf")]},
                   {**SETTINGS, "tableYawRangeDeg": [180., -180.]},
                   {**SETTINGS, "tableYawRangeDeg": [False, 180.]},
                   {**SETTINGS, "horizontalFovDegrees": 120.}]
        for supplied in invalid:
            with self.subTest(settings=supplied), self.assertRaises(ValueError):
                level03_reset_config({"level03Reset": supplied})


if __name__ == "__main__":
    unittest.main()
