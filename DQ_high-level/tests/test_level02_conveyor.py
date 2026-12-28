"""D1 conveyor configuration, ordinary resets and physics submissions on CPU."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from test_level03_reset import environment
from test_sgs_env import SimSubmission, euler_from_quat, quat_from_euler_xyz, source_method
from utils.config import configure_teacher_experiment, get_params, level02_conveyor_config, load_cfg
from utils.conveyor import BELT_FILTER, TABLE_FILTER, conveyor_objects, conveyor_table_boxes, set_conveyor_robot_filters
from utils.grasp_candidates import load_shape_inputs
from utils.margin_task import InterceptionMarginMixin
from utils.pick_success import lifted_grasp_mask
from utils.yaw_curriculum import YawCurriculum, NEIGHBOR


start = source_method("b1z1_pickmulti.py", "B1Z1PickMulti", "_start_conveyor")
stage = source_method("b1z1_base.py", "B1Z1Base", "_stage_conveyor")
control = source_method("b1z1_base.py", "B1Z1Base", "floating_table_control")
guard = source_method("d1_piper_pickmulti.py", "D1PiperPickMulti", "_guard_conveyor_physics")


def conveyor(n):
    env = environment(count=n, level="Level02")
    cfg = env.conveyor_cfg = level02_conveyor_config({})
    env.level02_speed_range = (cfg["minSpeed"], cfg["maxSpeed"])
    env.robot_start_distance_range = (2., 2.)
    env.table_dims = SimpleNamespace(y=cfg["length"])
    env.sim_params = SimpleNamespace(dt=.005)
    env.table_start_pose.p.y = env.cube_start_pose.p.y = 0.
    boxes = conveyor_table_boxes(cfg)
    env.num_actors = 5
    env._root_states = torch.zeros(n * env.num_actors, 13)
    roots = env._root_states.view(n, env.num_actors, 13)
    env._robot_root_states, env._table_root_states, env._cube_root_states = roots[:, :3].unbind(1)
    env._wall_centers = roots[:, 3:, :3]
    env._wall_centers[:, :, :2] = torch.tensor([xy for xy, size in boxes])
    roots[:, 3:, 6] = 1.
    env._wall_half_extents = torch.tensor([size for xy, size in boxes]) / 2
    env._conveyor_roots = env._table_root_states.clone()
    env._conveyor_faces = torch.tensor([[0., 0., 0., 1.], [1., 0., 0., 0.]])
    env._conveyor_face = 0
    env._robot_actor_ids = torch.arange(n) * env.num_actors
    env._table_actor_ids = env._robot_actor_ids + 1
    env._conveyor_ids = torch.cat((env._table_actor_ids, env._robot_actor_ids + 3,
                                    env._robot_actor_ids + 4)).int()
    env._stage_conveyor = lambda: stage(env)
    env.sim, env.gym = object(), SimSubmission()
    return env


class ConveyorTests(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(level02_conveyor_config({}), {
            "minSpeed": .30, "maxSpeed": .5, "width": .20, "length": 4., "entryInset": .5,
            "tableGap": .02, "tableSideWidth": .03, "tableDrop": .05,
            "minHeight": .3, "maxHeight": .6, "objectYawLimitDeg": 180., "maxDepenetrationVelocity": 10.})
        for invalid in ({"minSpeed": .51}, {"minSpeed": 0}, {"maxSpeed": float("nan")},
                        {"minHeight": .61}, {"minHeight": 0}, {"maxHeight": float("inf")},
                        {"objectYawLimitDeg": 181}, {"objectYawLimitDeg": 0},
                        {"maxDepenetrationVelocity": float("nan")}, {"maxDepenetrationVelocity": 0},
                        {"tableGap": -1}, {"tableSideWidth": 0}, {"tableGap": float("inf")},
                        {"tableDrop": -.01}, {"tableDrop": .30}, {"tableDrop": float("nan")},
                        {"width": -1}, {"entryInset": 2}, {"yaw": .1}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                level02_conveyor_config({"level02Conveyor": invalid})

    def test_new_and_saved_belt_dimensions(self):
        old = level02_conveyor_config({"level02Conveyor": {"width": .50, "length": 4.}})
        self.assertEqual(old, level02_conveyor_config({}))
        sided = {"width": .35, "tableGap": .05, "tableSideWidth": .10}
        self.assertEqual(level02_conveyor_config({"level02Conveyor": sided}), level02_conveyor_config({}))
        self.assertEqual(sided["width"], .35)
        self.assertEqual(level02_conveyor_config({"level02Conveyor": {"width": .42}})["width"], .42)
        wider = level02_conveyor_config({"level02Conveyor": {"width": .50, "tableGap": .08}})
        self.assertEqual(wider["width"], .50)
        self.assertAlmostEqual(conveyor_table_boxes(wider)[1][0][0], .345)

    def test_robot_yaw_limits(self):
        for invalid in (None, 30, [20], [-10, 20], [40, 20], [0, 91], [True, 40], [20, float('nan')]):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "robotYawTowardMotionDeg"):
                level02_conveyor_config({"level02Conveyor": {"robotYawTowardMotionDeg": invalid}})

    def test_base_yaw_follows_new_belt_direction_on_partial_resets_and_rehearsals(self):
        root = Path(__file__).resolve().parents[1]
        env = conveyor(512)
        env.conveyor_cfg = level02_conveyor_config(load_cfg(
            root / "data/cfg/DQ_teacher_d1_piper_shapes28.yaml")["env"])
        ids = torch.arange(env.num_envs)
        torch.manual_seed(44)
        env._reset_actors(ids)
        old_pose = env._robot_root_states[:, :7].clone()
        old_speed = env.vel_line_forward_y_level02.clone()
        course = YawCurriculum(env.num_envs, ["sugar_box"], {}, "cpu")
        course.apply(env, ids)
        course.origin.copy_(course.fresh)
        start(env, ids)

        def check_yaw():
            yaw = euler_from_quat(env._robot_root_states[:, 3:7])[2].rad2deg()
            for sign in (1, -1):
                angle = sign * yaw[env.vel_line_forward_y_level02.sign() == sign]
                self.assertTrue(((angle >= 15.) & (angle <= 30.)).all())
                self.assertLess(float(angle.min()), 16.)
                self.assertGreater(float(angle.max()), 29.)

        check_yaw()
        pose = env._robot_root_states.clone()
        env._reset_actors(ids[::2])
        start(env, ids[::2])
        self.assertTrue((old_speed * env.vel_line_forward_y_level02 < 0).any())
        torch.testing.assert_close(env._robot_root_states[1::2], pose[1::2])
        check_yaw()

        # The same lesson must restore its original heading together with its speed.
        env._reset_actors(ids)
        course.role[:] = NEIGHBOR
        course.offset[:] = 20.
        course.apply(env, ids)
        torch.testing.assert_close(env._robot_root_states[:, :7], old_pose)
        torch.testing.assert_close(env.vel_line_forward_y_level02, old_speed)
        start(env, ids)
        check_yaw()

    def test_only_two_lowered_sides_leave_ends_open_and_follow_partial_resets(self):
        env = conveyor(4)
        ids = torch.arange(4)
        env._reset_actors(ids)
        env.table_heights[:] = torch.tensor([.3, .4, .5, .6])
        start(env, ids)
        centers = env._wall_centers
        lo, hi = centers - env._wall_half_extents, centers + env._wall_half_extents
        torch.testing.assert_close(lo[0, :, :2], torch.tensor([
            [-.15, -2.], [.12, -2.]]))
        torch.testing.assert_close(hi[0, :, :2], torch.tensor([
            [-.12, 2.], [.15, 2.]]))
        self.assertTrue((lo[:, :, 2] <= 0.).all())
        torch.testing.assert_close(hi[:, :, 2], env.table_heights[:, None].expand(-1, 2) - .05)
        saved = centers.clone()
        env._reset_actors(ids[::2])
        start(env, ids[::2])
        control(env)
        torch.testing.assert_close(centers[1::2], saved[1::2])
        top = centers[:, :, 2] + env._wall_half_extents[:, 2]
        torch.testing.assert_close(top, env.table_heights[:, None].expand(-1, 2) - .05)
        torch.testing.assert_close(centers[:, :, :2], saved[:, :, :2])
        self.assertFalse(env._root_states.view(4, 5, 13)[:, 3:, 7:].any())

    def test_drill_pose_matches_collision_mesh_and_local_grasps(self):
        root = Path(__file__).resolve().parents[1]
        asset = load_cfg(root / "data/cfg/DQ_teacher_d1_piper_shapes.yaml")["env"]["asset"]
        original = asset["asset_multi"]
        objects = conveyor_objects(original)
        self.assertEqual(list(objects), list(original))
        for name in original:
            if name != "power_drill":
                self.assertEqual(objects[name], original[name])
        # Keep the default asset pose for other levels, even when switching
        # tasks with an existing run's YAML.
        self.assertEqual(original["power_drill"]["height"], .094)
        self.assertEqual(original["power_drill"]["orientation"], [0., 0., 0., 1.])
        drill = objects["power_drill"]
        mesh = root / asset["assetRoot"] / asset["assetFileObj"] / "power_drill/collision.obj"
        with mesh.open() as stream:
            max_y = max(float(line.split()[2]) for line in stream if line.startswith("v "))
        self.assertAlmostEqual(drill["height"], max_y)
        _, grasps = load_shape_inputs(root / asset["shapeBank"], ["power_drill"], 1)
        self.assertTrue((drill["height"] - grasps[0, :, 1, 3] > 0).all())

    def test_sideways_drill_uses_belt_for_spawn_and_lift_after_yaw(self):
        env = conveyor(4)
        drill = conveyor_objects({"power_drill": {}})["power_drill"]
        env.init_height.fill_(drill["height"])
        env.init_quat[:] = torch.tensor(drill["orientation"])
        ids = torch.arange(4)
        env._reset_actors(ids)
        start(env, ids)
        x, y, z, w = env._cube_root_states[:, 3:7].unbind(-1)
        torch.testing.assert_close(2 * (x * w + y * z), -torch.ones_like(x))
        torch.testing.assert_close(env._cube_root_states[:, 2], env.table_heights + .027043 + .005)
        heights = env.table_heights + .027043 + torch.tensor([0., .15, .199, .201])
        lifted = lifted_grasp_mask(heights, env.table_heights, env.init_height, torch.zeros(4),
                                   -torch.ones(4), .20)
        self.assertEqual(lifted.tolist(), [False, False, False, True])

    def test_base_and_wheels_only_hit_fixed_table_while_arm_can_touch_both(self):
        names = ["F_base_link", "FL_thigh", "RR_foot", "piper_base_link", "link6", "gripper_link1"]
        shapes = [SimpleNamespace(filter=0) for _ in range(7)]
        spans = [SimpleNamespace(start=0, count=2)] + [
            SimpleNamespace(start=i, count=1) for i in range(2, 7)]
        set_conveyor_robot_filters(names, spans, shapes)
        for i, shape in enumerate(shapes):
            self.assertEqual(bool(shape.filter & BELT_FILTER), i < 4)
            self.assertFalse(shape.filter & TABLE_FILTER)
            self.assertTrue(shape.filter & 1)
        self.assertTrue(BELT_FILTER & TABLE_FILTER)

    def test_only_d1_conveyor_caps_scene_separation_velocity(self):
        for profile, level, original, expected in (
                ("d1_piper_l", "Level02", 50., 10.), ("d1_piper_l", "Level02", 2., 2.),
                ("d1_piper_l", "Level03", 50., 50.), ("b1z1", "Level02", 50., 50.)):
            with self.subTest(profile=profile, level=level, original=original):
                cfg = {"env": {"robotProfile": profile}, "sim": {"physx": {"max_depenetration_velocity": original}}}
                configure_teacher_experiment(cfg, get_params(["--motion_level", level]))
                self.assertEqual(cfg["sim"]["physx"]["max_depenetration_velocity"], expected)

    def test_bad_solver_rows_latch_and_upload_with_the_belt(self):
        env = conveyor(5)
        env.global_step_counter = 17
        env._cube_actor_ids = env._robot_actor_ids + 2
        env.physics_failed = torch.zeros(5, dtype=torch.bool)
        env._dof_state = torch.zeros(5, 24, 2)
        env._dof_vel = env._dof_state[..., 1]
        env._last_dof_vel = env._dof_vel.clone()
        env._contact_forces = torch.zeros(5, 40, 3)
        env._physics_frame = (env._root_states.view(5, -1), env._dof_state.view(5, -1), torch.zeros(5, 520))
        env._before_action = tuple(t.clone() for t in env._physics_frame)
        env._dof_vel[0, 4] = 2892.  # First tick of the divergent collision replay
        env._robot_root_states[1, 8] = float("nan")
        env._physics_frame[2][2, 11] = float("inf")
        env._contact_forces[3, 4, 1] = float("nan")
        env._robot_root_states[4, 0] = .3
        env._dof_state[4, 2, 0] = 1200.  # accumulated position on a continuous wheel
        env._dof_vel[4, 2] = 55.
        with patch("builtins.print") as log:
            guard(env)
            guard(env)  # duplicate refresh before rewards must preserve the failures
            log.assert_called_once()
        self.assertEqual(env.physics_failed.tolist(), [True] * 4 + [False])
        for frame, before in zip(env._physics_frame, env._before_action):
            torch.testing.assert_close(frame[:4], before[:4])
        self.assertTrue(env._contact_forces.isfinite().all())
        self.assertAlmostEqual(env._robot_root_states[4, 0].item(), .3)
        self.assertEqual(env._dof_vel[4, 2].item(), 55.)
        control(env)
        self.assertEqual(len(env.gym.actor_ids), 1)
        self.assertEqual(env.gym.robot_ids[0].tolist(), [0, 5, 10, 15])
        self.assertEqual(sorted(env.gym.actor_ids[0].tolist()), list(range(20)) + [21, 23, 24])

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

    def test_partial_reset_and_ticks_drive_belt_while_sides_stay_fixed(self):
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
            roots = env.gym.root_payloads[-1][env._table_actor_ids]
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
