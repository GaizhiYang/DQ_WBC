"""CPU checks for eval_level03_multi.py (per-object Level01, Level02 and Level03 evaluation).

Most tests need neither Isaac Gym nor torch: outcome classification, the wave
plan, the tilt measure, the aggregates and the --dry-run command line. The
scripted fake-environment test of the evaluation loop needs torch and is
skipped without it.
"""

import contextlib
import csv
import importlib.util
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval_level03_multi as E  # noqa: E402

FLAGS = dict(success=False, hard_failure=False, timeout=False, chassis_collision=False,
             object_fell=False, robot_fell=False, ever_lifted=False, tipped=False, lost_track=False)
SAVED_RUN = ROOT / "DQ_teacher/d1-piper-pick-multi-ekf/esra_6d_nosup_multi30_s44"


def outcome(**flags):
    return E.classify_outcome(**dict(FLAGS, **flags))


def quaternion(axis, angle):
    """xyzw rotation by angle about axis."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate((axis * math.sin(angle / 2), [math.cos(angle / 2)]))


def multiply(a, b):
    """Hamilton product a * b of xyzw quaternions (apply b, then a)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def episode(obj, success, outcome_name, seconds=1., closure=None, **extra):
    row = {key: None for key in E.RECORD_FIELDS}
    row.update(object=obj, success=success, outcome=outcome_name, seconds=seconds, ever_lifted=success,
               tipped_before_lift=False, chassis_collision=outcome_name == "chassis_collision",
               closure_found=closure is not None, closure_rel_speed_mps=closure,
               closure_rel_speed_xy_mps=closure, closure_object_speed_mps=None if closure is None else .3,
               closure_distance_m=None if closure is None else .1, min_ee_object_distance_m=.05,
               base_path_ratio=1.2)
    row.update(extra)
    return row


class OutcomeTests(unittest.TestCase):
    def test_success_wins(self):
        self.assertEqual(outcome(success=True, timeout=True, ever_lifted=True), "success")

    def test_hard_failures_follow_the_env_priority(self):
        self.assertEqual(outcome(hard_failure=True, physics_failed=True, chassis_collision=True), "physics_failed")
        self.assertEqual(outcome(hard_failure=True, chassis_collision=True, object_fell=True), "chassis_collision")
        self.assertEqual(outcome(chassis_collision=True), "chassis_collision")
        self.assertEqual(outcome(hard_failure=True, object_fell=True, robot_fell=True), "object_fell")
        self.assertEqual(outcome(hard_failure=True, robot_fell=True), "robot_fell")
        self.assertEqual(outcome(hard_failure=True), "arm_tracking_fail")
        self.assertEqual(outcome(hard_failure=True, timeout=True, ever_lifted=True), "arm_tracking_fail")

    def test_lost_track_follows_the_physical_failures(self):
        self.assertEqual(outcome(hard_failure=True, lost_track=True), "lost_track")
        self.assertEqual(outcome(hard_failure=True, lost_track=True, timeout=True, ever_lifted=True), "lost_track")
        self.assertEqual(outcome(hard_failure=True, lost_track=True, robot_fell=True), "robot_fell")
        self.assertEqual(outcome(hard_failure=True, lost_track=True, object_fell=True), "object_fell")
        self.assertEqual(outcome(hard_failure=True, lost_track=True, chassis_collision=True), "chassis_collision")
        self.assertEqual(outcome(success=True, lost_track=True), "success")
        # Older call sites without the flag keep their outcomes.
        self.assertEqual(E.classify_outcome(False, True, False, False, False, False, False, False),
                         "arm_tracking_fail")

    def test_timeouts(self):
        self.assertEqual(outcome(timeout=True, ever_lifted=True, tipped=True), "timeout_dropped")
        self.assertEqual(outcome(timeout=True, tipped=True), "timeout_knocked_over")
        self.assertEqual(outcome(timeout=True), "timeout_no_grasp")
        self.assertEqual(outcome(), "other")
        self.assertTrue(all(name in E.OUTCOMES for name in (
            "success", "chassis_collision", "object_fell", "robot_fell", "lost_track", "arm_tracking_fail",
            "timeout_dropped", "timeout_knocked_over", "timeout_no_grasp", "other")))

    def test_stable_grip_timeouts_ignore_legacy_lift(self):
        self.assertEqual(outcome(timeout=True, ever_lifted=True, grip_best_s=0.), "timeout_no_grasp")
        self.assertEqual(outcome(timeout=True, grip_best_s=.5), "timeout_short_grip")
        self.assertEqual(outcome(timeout=True, hard_failure=True, object_fell=True, grip_best_s=.5),
                         "object_fell")


class PlanTests(unittest.TestCase):
    def test_waves_cover_the_episodes_exactly(self):
        self.assertEqual(E.wave_plan(30, 34, 100), [34, 34, 32])
        self.assertEqual(E.wave_plan(3, 2, 5), [2, 2, 1])
        self.assertEqual(E.wave_plan(1, 50, 50), [50])
        for arguments in ((0, 1, 1), (1, 0, 1), (1, 1, 0)):
            with self.assertRaises(ValueError):
                E.wave_plan(*arguments)

    def test_environment_slots_balance_the_objects(self):
        # Environment i holds object i % N in slot i // N; a wave uses slots below its count.
        objects, plan = 3, E.wave_plan(3, 2, 5)
        active = [[i for i in range(objects * 2) if i // objects < slots] for slots in plan]
        self.assertEqual(active, [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5], [0, 1, 2]])
        per_object = [sum(i % objects == o for wave in active for i in wave) for o in range(objects)]
        self.assertEqual(per_object, [5, 5, 5])


class TiltTests(unittest.TestCase):
    def test_tilt_from_rest(self):
        identity = np.array([0., 0., 0., 1.])
        for axis, angle, expected in (((0, 0, 1), 1.3, 1.), ((1, 0, 0), math.pi / 2, 0.),
                                      ((0, 1, 0), math.pi / 3, .5), ((1, 0, 0), math.pi, -1.)):
            self.assertAlmostEqual(float(E.tilt_cosine(quaternion(axis, angle), identity)), expected, places=6)

    def test_table_yaw_is_not_tilt_for_objects_resting_on_a_side(self):
        rest = quaternion((1, 0, 0), math.pi / 2)  # e.g. sugar_box, turned 90 deg about x
        turned = multiply(quaternion((0, 0, 1), .7), rest)  # the table yaws by 0.7 rad
        self.assertAlmostEqual(float(E.tilt_cosine(turned, rest)), 1., places=6)
        tipped = multiply(quaternion((0, 1, 0), .5), turned)  # then tips by 0.5 rad
        self.assertAlmostEqual(float(E.tilt_cosine(tipped, rest)), math.cos(.5), places=6)

    def test_batched_arrays(self):
        rest = np.tile([0., 0., 0., 1.], (2, 1))
        now = np.stack((quaternion((1, 0, 0), math.pi / 2), quaternion((0, 0, 1), 2.)))
        np.testing.assert_allclose(E.tilt_cosine(now, rest), [0., 1.], atol=1e-9)


# Fixed test mounts, independent of the env.perception defaults the script uses.
TEST_FRONT = {"position": (.30, 0., .10), "rpy_deg": (0., 0., 0.), "fov_deg": (69., 42.), "range_m": (.25, 3.)}
TEST_WRIST = {"position": (0., 0., -.10), "rpy_deg": (0., -90., 0.), "fov_deg": (87., 58.), "range_m": (.07, .50)}


def front(**overrides):
    spec = dict(TEST_FRONT, **overrides)
    return E.make_camera("base", spec["position"], spec["rpy_deg"], spec["fov_deg"], spec["range_m"])


def wrist(**overrides):
    spec = dict(TEST_WRIST, **overrides)
    return E.make_camera("end_effector", spec["position"], spec["rpy_deg"], spec["fov_deg"], spec["range_m"])


def seen(camera, points, parent_position=(0., 0., 0.), parent_quaternion=(0., 0., 0., 1.)):
    points = np.asarray(points, dtype=float)
    parent_position = np.broadcast_to(np.asarray(parent_position, dtype=float), points.shape)
    parent_quaternion = np.broadcast_to(np.asarray(parent_quaternion, dtype=float), points.shape[:-1] + (4,))
    return E.in_frustum(E.camera_coordinates(points, parent_position, parent_quaternion, camera), camera).tolist()


class CameraTests(unittest.TestCase):
    def test_rpy_matrix(self):
        # Columns are the rotated axes: positive pitch turns +x down, yaw 90 deg turns +x to +y.
        np.testing.assert_allclose(np.array(E.rpy_matrix((0, 90, 0)))[:, 0], [0, 0, -1], atol=1e-12)
        np.testing.assert_allclose(np.array(E.rpy_matrix((0, 0, 90)))[:, 0], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(np.array(E.rpy_matrix((90, 0, 0)))[:, 2], [0, -1, 0], atol=1e-12)

    def test_rotate_matches_the_matrix(self):
        q = multiply(quaternion((0, 0, 1), .4), quaternion((1, 1, 0), 1.1))
        x, y, z, w = q
        matrix = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                           [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                           [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        v = np.array([.3, -1.2, .7])
        np.testing.assert_allclose(E.rotate(q, tuple(v)), matrix @ v, atol=1e-12)
        np.testing.assert_allclose(E.rotate(q, tuple(v), inverse=True), matrix.T @ v, atol=1e-12)

    def test_front_camera_frustum_and_range(self):
        camera = front()  # at (0.30, 0, 0.10) on the base, looking along +x, 69 x 42 deg, 0.25-3 m
        self.assertEqual(seen(camera, [[2., 0., .1], [2., 2., .1], [.4, 0., .1], [-1., 0., .1],
                                       [4., 0., .1], [2., 1.1, .1], [2., 0., .8]]),
                         [True, False, False, False, False, True, False])

    def test_base_yaw_and_camera_pitch(self):
        yawed = quaternion((0, 0, 1), math.pi / 2)  # the base faces +y
        self.assertEqual(seen(front(), [[0., 2., .1], [2., 0., .1]], parent_quaternion=yawed), [True, False])
        below = [1.3, 0., .1 - math.tan(math.radians(30.))]  # 30 deg below the lens, 1 m ahead
        self.assertEqual(seen(front(), [below]), [False])
        self.assertEqual(seen(front(rpy_deg=(0., 30., 0.)), [below]), [True])

    def test_wrist_camera_looks_along_the_approach_axis(self):
        down = quaternion((1, 0, 0), math.pi)  # TCP +z points down
        tcp = (0., 0., .8)
        self.assertEqual(seen(wrist(), [[0., 0., .6], [0., 0., .3], [0., 0., 1.]], tcp, down),
                         [True, False, False])

    def test_invalid_cameras(self):
        for arguments in ((("pole", (0, 0, 0), (0, 0, 0), (60, 40), (.1, 1.))),
                          ("base", (0, 0), (0, 0, 0), (60, 40), (.1, 1.)),
                          ("base", (0, 0, 0), (0, 0, 0), (180, 40), (.1, 1.)),
                          ("base", (0, 0, 0), (0, 0, 0), (60, 40), (1., .1))):
            with self.assertRaises(ValueError):
                E.make_camera(*arguments)
        self.assertEqual(E.camera_settings(front())["fov_deg"], [69., 42.])
        self.assertIsNone(E.camera_settings(None))


class SummaryTests(unittest.TestCase):
    def test_visibility_aggregates(self):
        common = dict(vis_front_fraction=1., vis_wrist_fraction=0., visible_at_start=True)
        rows = [episode("mug", True, "success", closure=.1, vis_fraction=1., max_gap_s=0.,
                        visible_at_closure=True, max_gap_before_closure_s=0., max_gap_after_closure_s=0., **common),
                episode("mug", True, "success", closure=.2, vis_fraction=.8, max_gap_s=.64,
                        visible_at_closure=False, max_gap_before_closure_s=.32, max_gap_after_closure_s=.64,
                        **common),
                episode("mug", False, "timeout_no_grasp", vis_fraction=.5, max_gap_s=1.2,
                        max_gap_before_closure_s=1.2, **common)]
        for row, unmeasured in zip(rows, (0., .32, 1.12)):
            row["max_unmeasured_s"] = unmeasured  # env.perception runs only
        summary = E.summarize(rows, ["mug"], (.5, 1.))
        mug = summary["per_object"]["mug"]
        self.assertEqual(mug["visibility_episodes"], 3)
        self.assertAlmostEqual(mug["visible_fraction_mean"], .7666666, places=5)
        self.assertAlmostEqual(mug["visible_at_closure_rate"], .5)
        self.assertEqual(mug["visible_at_start_rate"], 1.)
        self.assertEqual(mug["lost_over_rate"], {"0.5": 2 / 3, "1": 1 / 3})
        self.assertEqual(mug["success_without_loss_over"], {"0.5": 1 / 3, "1": 2 / 3})
        self.assertAlmostEqual(mug["max_gap_median_s"], .64)
        self.assertAlmostEqual(mug["max_gap_after_closure_p90_s"], .576)
        self.assertAlmostEqual(mug["max_unmeasured_p90_s"], .96)
        table = E.format_visibility_table(summary, (.5, 1.))
        self.assertIn("lost>0.5", table)
        self.assertIn("unmeas90", table)
        self.assertIn("OVERALL", table)
        # Records without visibility fields leave the visibility block empty.
        self.assertEqual(E.summarize([episode("mug", True, "success")], ["mug"])["overall"]["visibility_episodes"], 0)

    def test_wilson_interval(self):
        low, high = E.wilson_interval(5, 10)
        self.assertAlmostEqual(low, .2366, places=3)
        self.assertAlmostEqual(high, .7634, places=3)
        self.assertAlmostEqual(E.wilson_interval(0, 10)[0], 0.)
        self.assertAlmostEqual(E.wilson_interval(10, 10)[1], 1.)
        self.assertEqual(E.wilson_interval(0, 0), (None, None))

    def test_per_object_and_overall(self):
        rows = [episode("mug", True, "success", 2., closure=.1),
                episode("mug", True, "success", 4., closure=.3),
                episode("mug", False, "timeout_knocked_over", 5., closure=.9, tipped_before_lift=True),
                episode("pitcher", False, "timeout_no_grasp", 5.),
                episode("pitcher", False, "chassis_collision", 3.)]
        summary = E.summarize(rows, ["mug", "pitcher"])
        mug, pitcher, overall = summary["per_object"]["mug"], summary["per_object"]["pitcher"], summary["overall"]
        self.assertEqual((mug["episodes"], mug["successes"]), (3, 2))
        self.assertAlmostEqual(mug["success_rate"], 2 / 3)
        self.assertAlmostEqual(mug["success_time_mean_s"], 3.)
        self.assertAlmostEqual(mug["tipped_before_lift_rate"], 1 / 3)
        self.assertAlmostEqual(mug["closure_rel_speed_median_success_mps"], .2)
        self.assertAlmostEqual(mug["closure_rel_speed_median_failure_mps"], .9)
        self.assertEqual(pitcher["success_rate"], 0.)
        self.assertIsNone(pitcher["closure_rel_speed_median_mps"])
        self.assertAlmostEqual(pitcher["outcome_fractions"]["chassis_collision"], .5)
        self.assertAlmostEqual(pitcher["chassis_collision_rate"], .5)
        self.assertAlmostEqual(sum(overall["outcome_fractions"].values()), 1.)
        self.assertAlmostEqual(overall["success_rate"], .4)
        self.assertAlmostEqual(overall["macro_success_rate"], 1 / 3)
        self.assertEqual(overall["objects_below_0_8"], ["mug", "pitcher"])
        table = E.format_table(summary)
        self.assertIn("OVERALL", table)
        self.assertLess(table.index("pitcher"), table.index("mug"))

    def test_lost_track_column(self):
        rows = [episode("mug", True, "success", 2.), episode("mug", False, "lost_track", 3.)]
        summary = E.summarize(rows, ["mug"])
        self.assertAlmostEqual(summary["per_object"]["mug"]["outcome_fractions"]["lost_track"], .5)
        header, _, mug = E.format_table(summary).splitlines()[:3]
        self.assertEqual(mug.split()[header.split().index("lost")], "0.50")

    def test_outputs(self):
        rows = [episode("mug", True, "success", 2., closure=.1), episode("mug", False, "timeout_no_grasp")]
        summary = E.summarize(rows, ["mug"])
        with tempfile.TemporaryDirectory() as directory:
            E.write_outputs(directory, {"objects": ["mug"], **summary}, rows)
            payload = json.loads((Path(directory) / "summary.json").read_text())
            self.assertEqual(payload["per_object"]["mug"]["episodes"], 2)
            with (Path(directory) / "episodes.csv").open() as stream:
                table = list(csv.DictReader(stream))
            self.assertEqual(tuple(table[0]), E.RECORD_FIELDS)
            self.assertEqual(table[1]["closure_rel_speed_mps"], "")


class CommandLineTests(unittest.TestCase):
    def make_run(self, root, object_name="all", perception=None, level="Level03"):
        run = Path(root) / "group" / "run"
        (run / "checkpoints").mkdir(parents=True)
        for name in ("agent_5000.pt", "agent_25000.pt", "best_agent.pt"):
            (run / "checkpoints" / name).write_bytes(b"")
        config = {"env": {"D1_bench_task_level": level, "robotProfile": "d1_piper_l",
                          "asset": {"asset_multi": {name: {"dict_idx": index}
                                                    for index, name in enumerate(("mug", "pitcher", "bowl"))}}}}
        if perception is not None:
            config["env"]["perception"] = perception
        # Saved run YAMLs keep the asset order, which is the environment order.
        (run / "DQ_teacher_d1_piper.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (run / "teacher_run.json").write_text(json.dumps({
            "arguments": {"object_name": object_name}, "config_file": "DQ_teacher_d1_piper.yaml",
            "planned_timesteps": 120000}))
        return run.resolve()

    def dry_run(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            E.main([*argv, "--dry-run"])
        return out.getvalue()

    def test_dry_run_reports_objects_and_waves(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root)
            text = self.dry_run("--run_dir", str(run), "--checkpoint", "25000",
                                "--envs_per_object", "2", "--episodes_per_object", "5")
            self.assertIn("checkpoints/agent_25000.pt", text)
            self.assertIn("Objects (3): mug, pitcher, bowl", text)
            self.assertIn("Environments: 6 (2 per object); waves: [2, 2, 1]", text)
            self.assertIn(str(run / "eval" / "level03_agent_25000_seed2026_"), text)
            # latest is the highest step; --objects keeps the given order.
            text = self.dry_run("--run_dir", str(run), "--objects", "bowl,mug")
            self.assertIn("checkpoints/agent_25000.pt", text)
            self.assertIn("Objects (2): bowl, mug", text)

    def test_level01_table_speed_and_saved_grip_thresholds(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root, level="Level01")
            info = E.load_run(run, 25000)
            self.assertEqual(info["task"]["level01Motion"], {"minSpeed": .3, "maxSpeed": .5,
                                                            "objectYawLimitDeg": 180.})
            self.assertNotIn("stableGrip", info["task"])
            path = run / "DQ_teacher_d1_piper.yaml"
            cfg = yaml.safe_load(path.read_text())
            cfg["env"].update(level01Motion={"minSpeed": .32, "maxSpeed": .48},
                              stableGrip={"enabled": True}, level02Conveyor={"minSpeed": .1})
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            text = self.dry_run("--run_dir", str(run))
            self.assertIn("Task: Level01 moving table, the run's saved settings", text)
            self.assertIn("world +/-Y, 0.32-0.48 m/s", text)
            self.assertIn("object yaw +/-180 deg", text)
            self.assertIn("0.02 m above the table for 1.5 s continuously", text)
            self.assertIn(str(run / "eval" / "level01_agent_25000_seed2026_"), text)
            self.assertNotIn("belt", text)
            self.assertNotIn("level02Conveyor", E.load_run(run, 25000)["task"])
            self.assertFalse((run / "eval").exists())

    def test_level01_override_reaches_teacher_while_preserving_saved_level(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root, level="Level02")
            argv = ["--run_dir", str(run), "--motion_level", "Level01"]
            self.assertIn("Task: Level01 moving table, applied at evaluation", self.dry_run(*argv))
            info = E.load_run(run, 25000, motion_level="Level01")
            self.assertEqual(info["saved_task_level"], "Level02")
            self.assertEqual(info["task_level"], "Level01")
            self.assertNotIn("level02Conveyor", info["task"])
            get_trainer = mock.Mock()
            with mock.patch.dict(sys.modules, {
                    "train_multistate_DQ_teacher": SimpleNamespace(get_trainer=get_trainer)}):
                E.build_trainer(info, E.build_parser().parse_args(argv), 6)
            flags = get_trainer.call_args[1]["argv"]
            self.assertEqual(flags[flags.index("--motion_level") + 1], "Level01")

    def test_saved_level02_d1_uses_the_conveyor_without_an_override(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root, level="Level02")
            text = self.dry_run("--run_dir", str(run))
            self.assertIn("Task: Level02 conveyor, the run's saved settings", text)
            self.assertIn("world +/-Y, 0.3-0.5 m/s", text)
            self.assertIn("width 0.2 m, length 4 m, entry inset 0.5 m", text)
            self.assertIn("table gap 0.02 m, side tables 0.03 m wide, open ends", text)
            self.assertIn("side tops 0.05 m below the belt, power_drill on its side", text)
            self.assertIn("surface height 0.3-0.6 m, object yaw +/-180 deg", text)
            self.assertIn("base yaw +/-15 deg independent of belt motion", text)
            self.assertIn(str(run / "eval" / "level02_agent_25000_seed2026_"), text)
            self.assertNotIn("Level03", text)
            self.assertFalse((run / "eval").exists())
            task = E.load_run(run, 25000)["task"]
            self.assertFalse(task["applied_at_evaluation"])
            self.assertEqual(task["level02Conveyor"]["entryInset"], .5)
            self.assertNotIn("level03Motion", task)

    def test_conveyor_uses_custom_settings_and_ignores_saved_level03_preset(self):
        env = {"D1_bench_task_level": "Level03", "level03Preset": "hard", "robotProfile": "d1_piper_l",
               "level02Conveyor": {"minSpeed": .4, "maxSpeed": .4, "entryInset": .3,
                                    "minHeight": .45, "maxHeight": .55, "objectYawLimitDeg": 90.,
                                    "robotYawTowardMotionDeg": [15., 30.]}}
        task = E.evaluation_task(env, motion_level="Level02")
        self.assertIsNone(task["preset"])
        self.assertIn("0.4-0.4 m/s", E.describe_task(task))
        self.assertIn("surface height 0.45-0.55 m, object yaw +/-90 deg", E.describe_task(task))
        self.assertIn("base yaw 15-30 deg toward belt motion", E.describe_task(task))
        self.assertEqual(task["level02Conveyor"]["entryInset"], .3)
        self.assertEqual(env["D1_bench_task_level"], "Level03")
        self.assertNotIn("level02Conveyor", E.evaluation_task({"D1_bench_task_level": "Level02"}))

    def test_level02_reports_saved_stable_grip_thresholds(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root, level="Level02")
            self.assertNotIn("stableGrip", E.load_run(run, 25000)["task"])
            path = run / "DQ_teacher_d1_piper.yaml"
            cfg = yaml.safe_load(path.read_text())
            grip = {"enabled": True, "forceThreshold": .7, "clearanceThreshold": .03, "holdSeconds": 2.}
            cfg["env"]["stableGrip"] = grip
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            self.assertEqual(E.load_run(run, 25000)["task"]["stableGrip"], grip)
            text = self.dry_run("--run_dir", str(run))
            self.assertIn("Success: stable grip", text)
            self.assertIn("0.7 N each", text)
            self.assertIn("0.03 m above the belt for 2 s continuously", text)
            text = self.dry_run("--run_dir", str(run), "--motion_level", "Level03")
            self.assertIn("Task: Level03, applied at evaluation", text)
            self.assertIn("0.03 m above the table for 2 s continuously", text)

    def test_level03_reports_grip_separately_from_legacy_lift(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root, level="Level03")
            path = run / "DQ_teacher_d1_piper.yaml"
            cfg = yaml.safe_load(path.read_text())
            cfg["env"]["holdSteps"] = 10
            path.write_text(yaml.safe_dump(cfg))
            self.assertEqual(E.load_run(run, 25000)["hold_steps"], 10)
            cfg["env"]["stableGrip"] = {"enabled": True}
            path.write_text(yaml.safe_dump(cfg))
            info = E.load_run(run, 25000)
            self.assertIsNone(info["hold_steps"])
            self.assertEqual(info["task"]["stableGrip"]["holdSeconds"], 1.5)
            self.assertIn("level03Motion", info["task"])
            text = self.dry_run("--run_dir", str(run))
            self.assertIn("Task: Level03, the run's saved settings", text)
            self.assertIn("0.02 m above the table for 1.5 s continuously", text)

    def test_level02_override_reaches_teacher_and_does_not_mutate_the_run(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root)
            argv = ["--run_dir", str(run), "--motion_level", "Level02"]
            text = self.dry_run(*argv)
            self.assertIn("(d1_piper_l, Level03)", text)
            self.assertIn("Task: Level02 conveyor, applied at evaluation", text)
            self.assertIn(str(run / "eval" / "level02_agent_25000_seed2026_"), text)
            info = E.load_run(run, 25000, motion_level="Level02")
            self.assertEqual(info["task_level"], "Level02")
            self.assertTrue(info["task"]["applied_at_evaluation"])
            self.assertEqual(E.load_run(run, 25000)["task_level"], "Level03")
            get_trainer = mock.Mock()
            with mock.patch.dict(sys.modules, {
                    "train_multistate_DQ_teacher": SimpleNamespace(get_trainer=get_trainer)}):
                E.build_trainer(info, E.build_parser().parse_args(argv), 6)
            options = get_trainer.call_args[1]
            self.assertFalse(options["strict_eval"])
            flags = options["argv"]
            self.assertEqual(flags[flags.index("--motion_level") + 1], "Level02")
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.dry_run(*argv, "--level03_preset", "hard")

    def test_dry_run_reports_the_cameras(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root)
            text = self.dry_run("--run_dir", str(run))
            self.assertIn("Cameras: command line (statistics only", text)
            self.assertIn("Front camera: on base at (0.390, 0.000, 0.050) m, rpy (0, -10, 0) deg, "
                          "FOV 69x42 deg, range 0.3-3 m", text)
            self.assertIn("Wrist camera: on end_effector at (0.065, 0.000, -0.130) m, rpy (-90, -90, 0) deg, "
                          "FOV 69x42 deg, range 0.18-1.5 m", text)
            self.assertIn("Loss-of-view thresholds: 0.5, 1, 1.5 s", text)
            self.assertIn("these are the assumed D435 mounts", text)
            text = self.dry_run("--run_dir", str(run), "--front_camera_pos", "0.2", "0", "0.35",
                                "--front_camera_rpy", "0", "15", "0", "--no_wrist_camera",
                                "--lost_thresholds", "1", "0.3")
            self.assertIn("Front camera: on base at (0.200, 0.000, 0.350) m, rpy (0, 15, 0) deg", text)
            self.assertIn("Wrist camera: none", text)
            self.assertIn("Loss-of-view thresholds: 0.3, 1 s", text)
            self.assertNotIn("assumed D435 mounts", text)
            for argv in (["--front_camera_fov", "190", "40"], ["--wrist_camera_range", "0.5", "0.1"],
                         ["--lost_thresholds", "0"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    E.main(["--run_dir", str(run), *argv, "--dry-run"])

    def test_perception_runs_use_their_own_cameras(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(Path(root) / "custom", perception={
                "enabled": True, "lostTimeout": 1.0, "wristCamera": {"enabled": False},
                "frontCamera": {"position": [.4, 0., .1], "rpyDeg": [0., -5., 0.]}})
            # The command-line cameras are ignored: the policy acted on the run's own.
            text = self.dry_run("--run_dir", str(run), "--front_camera_pos", "0.2", "0", "0.35")
            self.assertIn("Cameras: the run's env.perception", text)
            self.assertIn("lost_track after 1 s without one", text)
            self.assertIn("Front camera: on base at (0.400, 0.000, 0.100) m, rpy (0, -5, 0) deg, "
                          "FOV 69x42 deg, range 0.3-3 m", text)
            self.assertIn("Wrist camera: none", text)
            self.assertNotIn("assumed D435 mounts", text)
            run = self.make_run(Path(root) / "default", perception={"enabled": True, "lostTimeout": 0})
            text = self.dry_run("--run_dir", str(run), "--no_wrist_camera")
            self.assertIn("Front camera: on base at (0.390, 0.000, 0.050) m, rpy (0, -10, 0) deg", text)
            self.assertIn("Wrist camera: on end_effector at (0.065, 0.000, -0.130) m", text)
            self.assertIn("no lost_track termination", text)
            self.assertIn("trained with the assumed D435 mounts", text)
            # Disabled perception keeps the command-line cameras; invalid saved settings are errors.
            run = self.make_run(Path(root) / "off", perception={"enabled": False, "lostTimeout": 1.0})
            self.assertIn("Cameras: command line", self.dry_run("--run_dir", str(run)))
            for perception in ({"enabled": True, "lostTimeout": -1}, {"enabled": "yes"}, {"fps": 30}):
                run = self.make_run(Path(root) / "bad" / str(len(perception)) / str(sorted(perception)[0]),
                                    perception=perception)
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    E.main(["--run_dir", str(run), "--dry-run"])

    def test_saved_objects_and_errors(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root, object_name="pitcher")
            self.assertIn("Objects (1): pitcher", self.dry_run("--run_dir", str(run)))
            for argv in (["--checkpoint", "999"], ["--objects", "teapot"], ["--episodes_per_object", "0"],
                         ["--device", "cpu"], ["--tip_deg", "0"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    E.main(["--run_dir", str(run), *argv, "--dry-run"])

    @unittest.skipUnless((SAVED_RUN / "checkpoints/agent_25000.pt").is_file(), "saved multi-object run not present")
    def test_saved_multi_object_run(self):
        text = self.dry_run("--run_dir", "DQ_teacher/d1-piper-pick-multi-ekf/esra_6d_nosup_multi30_s44",
                            "--checkpoint", "25000")
        self.assertIn("Objects (30): green_bowl, sugar_box", text)
        self.assertIn("(d1_piper_l, Level03)", text)
        self.assertIn("Environments: 1020 (34 per object); waves: [34, 34, 32]", text)

    def test_module_loads_without_torch_or_isaac_gym(self):
        code = ("import sys; sys.path.insert(0, {!r}); import eval_level03_multi; "
                "assert 'torch' not in sys.modules and 'isaacgym' not in sys.modules").format(str(ROOT))
        subprocess.run([sys.executable, "-c", code], check=True, cwd=tempfile.gettempdir())


# ------------------------------------------------------- scripted fake environment
class FakeTask:
    """Four environments, objects a and b (environment i holds object i % 2).

    Scripts by environment, in steps of 0.16 s:
      0 (a): drives 0.25 m per step, closes 0.15 m from the object at step 2,
             lifts at step 3 and succeeds at step 4;
      1 (b): the object tips 90 deg at step 2, leaves the front camera's view
             at steps 3-4 (moved to y = 5 m) and times out at step 5;
      2 (a): the chassis touches the table at step 3;
      3 (b): the object drops below the table top at step 2.
    With lost_timeout, a FakeTracker stands in for env.perception: environment 1
    then fails as lost_track at step 4 (unseen for 0.32 s > 0.3 s).
    """

    def __init__(self, torch, lost_timeout=None):
        self.torch, n = torch, 4
        self.num_envs, self.eval, self.sgs_enabled = n, True, False
        self.obj_list, self.max_episode_length, self.hold_steps = ["a", "b"], 5, 2
        self.control_freq_low, self.dt, self.table_level, self.gripper_idx = 8, .02, "Level03", 1
        self._cube_root_states = torch.zeros(n, 13)
        self._robot_root_states = torch.zeros(n, 13)
        self._rigid_body_vel = torch.zeros(n, 2, 3)
        self.table_heights = torch.full((n,), .5)
        self.reset_buf = torch.ones(n, dtype=torch.long)
        self.progress_buf = torch.zeros(n, dtype=torch.long)
        self.lifted_object = torch.zeros(n, dtype=torch.bool)
        self.episode_success = torch.zeros(n, dtype=torch.bool)
        self._terminate_buf = torch.zeros(n, dtype=torch.bool)
        self.timeout_buf = torch.zeros(n, dtype=torch.bool)
        self.table_chassis_collision = torch.zeros(n, dtype=torch.bool)
        self.curr_dist = torch.ones(n)
        self.actions = torch.zeros(n, 9)
        # The TCP stays at the origin pointing up: the wrist camera never sees the objects.
        self.ee_pos = torch.zeros(n, 3)
        self.ee_orn = torch.zeros(n, 4)
        self.ee_orn[:, 3] = 1.
        self.resets = 0
        if lost_timeout is not None:
            self.perception = FakeTracker(torch, n, lost_timeout)
            self.perception_lost = torch.zeros(n, dtype=torch.bool)

    def reset(self):
        ids = self.reset_buf.bool()
        self.resets += 1
        self._cube_root_states[ids] = 0.
        self._cube_root_states[ids, 2], self._cube_root_states[ids, 6] = .55, 1.
        self._robot_root_states[ids] = 0.
        self._robot_root_states[ids, 0], self._robot_root_states[ids, 2], self._robot_root_states[ids, 6] = -2., .45, 1.
        self._rigid_body_vel[ids] = 0.
        for buffer in (self.lifted_object, self.episode_success, self._terminate_buf, self.timeout_buf,
                       self.table_chassis_collision):
            buffer[ids] = False
        self.progress_buf[ids] = 0
        self.curr_dist[ids] = 1.
        self.reset_buf[ids] = 0
        if hasattr(self, "perception"):
            self.perception.age[ids], self.perception.visible_front[ids] = 0., True
            self.perception_lost[ids] = False

    def step(self, actions):
        torch = self.torch
        self.progress_buf += 1
        k = [int(value) for value in self.progress_buf]
        self.actions = actions.clone()
        self._robot_root_states[0, 0] += .25
        self.curr_dist[0] = {1: .6, 2: .15}.get(k[0], .05)
        if k[0] >= 2:
            self.actions[0, 6] = -1.
        if k[0] == 2:
            self._rigid_body_vel[0, self.gripper_idx] = torch.tensor([.3, 0., 0.])
            self._cube_root_states[0, 7:10] = torch.tensor([.1, 0., 0.])
        if k[0] >= 3:
            self.lifted_object[0] = True
        if k[0] == 4:
            self.episode_success[0] = True
        if k[1] == 2:
            half = math.sqrt(.5)
            self._cube_root_states[1, 3:7] = torch.tensor([half, 0., 0., half])
        self._cube_root_states[1, 1] = 5. if k[1] in (3, 4) else 0.
        if k[2] == 3:
            self.table_chassis_collision[2] = self._terminate_buf[2] = True
        if k[3] == 2:
            self._cube_root_states[3, 2] = .3
            self._terminate_buf[3] = True
        if hasattr(self, "perception"):
            tracker, robot = self.perception, self._robot_root_states
            seen = E.in_frustum(E.camera_coordinates(self._cube_root_states[:, :3], robot[:, :3], robot[:, 3:7],
                                                     tracker.front_camera), tracker.front_camera)
            tracker.visible_front[:] = seen
            tracker.age[:] = torch.where(seen, torch.zeros_like(tracker.age),
                                         tracker.age + self.control_freq_low * self.dt)
            self.perception_lost[:] = tracker.age > tracker.settings["lostTimeout"]
            self._terminate_buf |= self.perception_lost
        self.timeout_buf[:] = ((self.progress_buf >= self.max_episode_length)
                               & ~self.episode_success & ~self._terminate_buf)
        self.reset_buf[:] = (self.timeout_buf | self._terminate_buf | self.episode_success).long()


class FakeTracker:
    """env.perception stand-in: the TEST_FRONT camera only; FakeTask updates the masks and age."""

    def __init__(self, torch, n, lost_timeout):
        self.front_camera, self.wrist_camera = front(), None
        self.settings = {"enabled": True, "lostTimeout": lost_timeout, "inHandTracking": True}
        self.visible_front = torch.ones(n, dtype=torch.bool)
        self.visible_wrist = torch.zeros(n, dtype=torch.bool)
        self.age = torch.zeros(n)


class FakeWrapper:
    def __init__(self, task):
        self._env, self.num_envs = task, task.num_envs

    def reset(self):
        self._env.reset()
        return self._env.torch.zeros(self.num_envs, 3), {}

    def step(self, actions):
        self._env.step(actions)
        done = self._env.reset_buf.clone().view(-1, 1)
        torch = self._env.torch
        return torch.zeros(self.num_envs, 3), torch.zeros(self.num_envs, 1), done, torch.zeros_like(done), {}


def evaluation_harness(torch):
    """sys.modules entries standing in for isaacgym.torch_utils, and a fake agent class."""
    def euler_from_quat(q):
        x, y, z, w = q.unbind(-1)
        roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return roll, pitch, yaw

    torch_utils = types.ModuleType("isaacgym.torch_utils")
    torch_utils.euler_from_quat = euler_from_quat
    isaacgym = types.ModuleType("isaacgym")
    isaacgym.torch_utils = torch_utils

    class Scaler:
        def __init__(self):
            self.mean, self.evaluated = torch.zeros(3), False

        def eval(self):
            self.evaluated = True

        def state_dict(self):
            return {"mean": self.mean}

    class Agent:
        def __init__(self):
            self.policy, self._state_preprocessor, self.modes = SimpleNamespace(deterministic=False), Scaler(), []

        def set_mode(self, mode):
            self.modes.append(mode)

        def act(self, states, timestep, timesteps):
            return torch.zeros(states.shape[0], 9), None, {}

    return {"isaacgym": isaacgym, "isaacgym.torch_utils": torch_utils}, Agent


@unittest.skipUnless(importlib.util.find_spec("torch"), "the evaluation loop needs torch")
class EvaluationLoopTests(unittest.TestCase):
    def test_stable_grip_below_legacy_lift_and_interrupted_hold(self):
        import torch
        modules, Agent = evaluation_harness(torch)
        task = FakeTask(torch)
        task.table_level = "Level02"
        task.stable_grip_enabled = True
        task.grip_hold_seconds = torch.zeros(4)
        task.grip_best_seconds = torch.zeros(4)
        task.pose_metrics = SimpleNamespace(
            angles=torch.tensor([[30., 0.], [60., 20.], [90., math.nan], [math.nan, math.nan]]),
            ever_pinched=torch.tensor([True, True, False, False]))
        original_step = task.step

        def step(actions):
            original_step(actions)
            task.lifted_object.zero_()  # successful object never reached the legacy lift height
            task.grip_hold_seconds[0] = task.progress_buf[0] * .16
            task.grip_best_seconds[0] = task.grip_hold_seconds[0]
            task.grip_best_seconds[1] = .16  # qualifying grasp was lost before timeout

        task.step = step
        trainer = SimpleNamespace(env=FakeWrapper(task), agents=Agent(), timesteps=100)
        args = SimpleNamespace(seed=7, envs_per_object=2, episodes_per_object=2, tip_deg=45., closure_radius=.2)
        with mock.patch.dict(sys.modules, modules):
            records, facts = E.evaluate(trainer, ["a", "b"], [2], args)
        self.assertEqual(facts["success_mode"], "stable_grip")
        self.assertIsNone(facts["hold_steps"])
        by_env = {row["env_id"]: row for row in records}
        self.assertEqual(by_env[0]["outcome"], "success")
        self.assertFalse(by_env[0]["ever_lifted"])
        self.assertIsNone(by_env[0]["first_lift_s"])
        self.assertAlmostEqual(by_env[0]["grip_hold_s"], .64)
        self.assertEqual(by_env[1]["outcome"], "timeout_short_grip")
        self.assertAlmostEqual(by_env[1]["grip_best_s"], .16)
        self.assertEqual(by_env[1]["grip_hold_s"], 0.)
        summary = E.summarize(records, task.obj_list)
        self.assertEqual(summary["overall"]["success_rate"], .25)
        self.assertEqual(summary["overall"]["ever_lifted_rate"], 0.)
        self.assertEqual(summary["overall"]["grip_with_clearance_rate"], .5)
        self.assertAlmostEqual(summary["per_object"]["a"]["grip_best_median_s"], .32)
        self.assertEqual(summary["overall"]["pinched_episodes"], 2)
        self.assertEqual(summary["overall"]["success_after_pinch"], .5)
        self.assertEqual(summary["overall"]["jaw_error_10cm_deg_mean"], 60.)
        self.assertEqual(summary["overall"]["jaw_error_5cm_deg_mean"], 10.)
        self.assertEqual(summary["overall"]["jaw_error_5cm_deg_count"], 2)
        self.assertEqual(summary["per_object"]["a"]["success_after_pinch"], 1.)
        self.assertIsNone(by_env[2]["jaw_error_5cm_deg"])
        self.assertIn("short", E.format_table(summary).splitlines()[0])
        with tempfile.TemporaryDirectory() as root:
            E.write_outputs(root, summary, records)
            with (Path(root) / "episodes.csv").open() as stream:
                rows = {int(row["env_id"]): row for row in csv.DictReader(stream)}
        self.assertAlmostEqual(float(rows[0]["grip_hold_s"]), .64)
        self.assertAlmostEqual(float(rows[1]["grip_best_s"]), .16)
        self.assertEqual(rows[1]["ever_pinched"], "True")
        self.assertEqual(rows[3]["jaw_error_10cm_deg"], "")
        self.assertEqual(float(rows[0]["jaw_error_5cm_deg"]), 0.)

    def test_level01_columns_preserve_signed_table_velocity_with_stable_grip(self):
        import torch
        modules, Agent = evaluation_harness(torch)
        task = FakeTask(torch)
        task.table_level = "Level01"
        task.vel_line_forward_y = torch.tensor([.3125, -.375, -.5, .5])
        task.stable_grip_enabled = True
        task.grip_hold_seconds = task.grip_best_seconds = torch.zeros(4)
        trainer = SimpleNamespace(env=FakeWrapper(task), agents=Agent(), timesteps=100)
        args = SimpleNamespace(seed=7, envs_per_object=2, episodes_per_object=2, tip_deg=45., closure_radius=.2)
        with mock.patch.dict(sys.modules, modules):
            records, facts = E.evaluate(trainer, ["a", "b"], [2], args)
        self.assertEqual(facts["task_level"], "Level01")
        self.assertEqual(facts["success_mode"], "stable_grip")
        with tempfile.TemporaryDirectory() as root:
            E.write_outputs(root, facts, records)
            with (Path(root) / "episodes.csv").open() as stream:
                rows = list(csv.DictReader(stream))
        self.assertNotIn("belt_vy_mps", rows[0])
        self.assertIn("grip_best_s", rows[0])
        self.assertEqual({int(row["env_id"]): float(row["table_vy_mps"]) for row in rows},
                         {0: .3125, 1: -.375, 2: -.5, 3: .5})

    def test_conveyor_columns_preserve_each_episode_direction_and_speed(self):
        import torch
        modules, Agent = evaluation_harness(torch)
        task = FakeTask(torch)
        task.table_level = "Level02"
        task.conveyor_cfg = E.level02_conveyor_config({})
        task.vel_line_forward_y_level02 = torch.tensor([.3125, -.375, -.5, .5])
        trainer = SimpleNamespace(env=FakeWrapper(task), agents=Agent(), timesteps=100)
        args = SimpleNamespace(seed=7, envs_per_object=2, episodes_per_object=2, tip_deg=45., closure_radius=.2)
        with mock.patch.dict(sys.modules, modules):
            records, facts = E.evaluate(trainer, ["a", "b"], [2], args)
        with tempfile.TemporaryDirectory() as root:
            E.write_outputs(root, facts, records)
            with (Path(root) / "episodes.csv").open() as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual({int(row["env_id"]): float(row["belt_vy_mps"]) for row in rows},
                         {0: .3125, 1: -.375, 2: -.5, 3: .5})
        self.assertEqual([row["env_id"] for row in records if row["chassis_collision"]], [2])
        self.assertEqual({row["env_id"]: row["outcome"] for row in records},
                         {0: "success", 1: "timeout_knocked_over", 2: "chassis_collision", 3: "object_fell"})

    def test_scripted_episodes(self):
        import torch

        modules, Agent = evaluation_harness(torch)
        task, agent = FakeTask(torch), Agent()
        trainer = SimpleNamespace(env=FakeWrapper(task), agents=agent, timesteps=100)
        args = SimpleNamespace(seed=7, envs_per_object=2, episodes_per_object=3, tip_deg=45., closure_radius=.2,
                               front_camera=front(), wrist_camera=wrist())
        plan = E.wave_plan(2, 2, 3)
        with mock.patch.dict(sys.modules, modules):
            records, facts = E.evaluate(trainer, ["a", "b"], plan, args)
            # Without cameras the visibility fields stay empty.
            plain = SimpleNamespace(seed=7, envs_per_object=2, episodes_per_object=3, tip_deg=45.,
                                    closure_radius=.2)
            no_camera, _ = E.evaluate(SimpleNamespace(env=FakeWrapper(FakeTask(torch)), agents=Agent(),
                                                      timesteps=100), ["a", "b"], plan, plain)
        self.assertTrue(all(r["vis_fraction"] is None and r["max_gap_s"] is None for r in no_camera))
        self.assertEqual(sorted(no_camera[0]), sorted(E.RECORD_FIELDS))

        self.assertEqual(plan, [2, 1])
        self.assertEqual(task.resets, 2)
        self.assertTrue(agent.policy.deterministic and agent._state_preprocessor.evaluated)
        self.assertEqual(agent.modes, ["eval"])
        self.assertEqual(facts["waves"], 2)
        self.assertEqual(facts["num_envs"], 4)
        by_env = {(r["wave"], r["env_id"]): r for r in records}
        self.assertEqual(sorted(by_env), [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)])
        self.assertEqual({key: r["outcome"] for key, r in by_env.items()},
                         {(0, 0): "success", (0, 1): "timeout_knocked_over", (0, 2): "chassis_collision",
                          (0, 3): "object_fell", (1, 0): "success", (1, 1): "timeout_knocked_over"})
        success = by_env[(0, 0)]
        self.assertEqual((success["object"], success["slot"], success["steps"]), ("a", 0, 4))
        self.assertAlmostEqual(success["seconds"], .64)
        self.assertAlmostEqual(success["first_lift_s"], .48)
        self.assertTrue(success["closure_found"])
        self.assertAlmostEqual(success["closure_s"], .32)
        self.assertAlmostEqual(success["closure_rel_speed_mps"], .2, places=6)
        self.assertAlmostEqual(success["closure_rel_speed_xy_mps"], .2, places=6)
        self.assertAlmostEqual(success["closure_object_speed_mps"], .1, places=6)
        self.assertAlmostEqual(success["closure_distance_m"], .15, places=6)
        self.assertAlmostEqual(success["base_path_m"], 1., places=6)
        self.assertAlmostEqual(success["base_path_ratio"], 1., places=6)
        self.assertAlmostEqual(success["max_tilt_deg_before_lift"], 0., places=4)
        knocked = by_env[(0, 1)]
        self.assertEqual((knocked["object"], knocked["steps"]), ("b", 5))
        self.assertAlmostEqual(knocked["max_tilt_deg_before_lift"], 90., places=3)
        self.assertTrue(knocked["tipped_before_lift"] and knocked["timeout"])
        self.assertFalse(knocked["closure_found"])
        self.assertIsNone(knocked["closure_rel_speed_mps"])
        self.assertIsNone(knocked["first_lift_s"])
        self.assertIsNone(knocked["base_path_ratio"])  # the base did not move
        self.assertTrue(by_env[(0, 2)]["chassis_collision"])
        self.assertTrue(by_env[(0, 3)]["object_fell"] and by_env[(0, 3)]["hard_failure"])
        # Visibility: the front camera (base at x = -2 m, 0.30 m ahead) sees the objects 1.7 m away;
        # the wrist camera looks up from the origin and sees nothing.
        self.assertEqual(sorted(success), sorted(E.RECORD_FIELDS))
        self.assertEqual((success["vis_fraction"], success["vis_front_fraction"], success["vis_wrist_fraction"]),
                         (1., 1., 0.))
        self.assertTrue(success["visible_at_start"] and success["visible_at_closure"])
        self.assertIsNone(success["first_lost_s"])
        self.assertEqual((success["max_gap_s"], success["max_gap_after_closure_s"]), (0., 0.))
        self.assertAlmostEqual(knocked["vis_fraction"], .6, places=6)
        self.assertAlmostEqual(knocked["first_lost_s"], .48)
        self.assertAlmostEqual(knocked["max_gap_s"], .32)
        self.assertAlmostEqual(knocked["max_gap_before_closure_s"], .32)
        self.assertIsNone(knocked["max_gap_after_closure_s"])
        self.assertIsNone(knocked["visible_at_closure"])
        self.assertEqual(by_env[(1, 1)]["max_gap_s"], knocked["max_gap_s"])
        self.assertEqual(by_env[(0, 3)]["vis_fraction"], 1.)  # still in view while it falls
        summary = E.summarize(records, ["a", "b"])
        self.assertAlmostEqual(summary["per_object"]["a"]["success_rate"], 2 / 3)
        self.assertEqual(summary["per_object"]["b"]["success_rate"], 0.)
        self.assertEqual(facts["visibility_source"], "command-line cameras")
        self.assertTrue(all(r["lost_track"] is None and r["max_unmeasured_s"] is None for r in records))

    def test_env_perception(self):
        import torch

        modules, Agent = evaluation_harness(torch)
        task = FakeTask(torch, lost_timeout=.3)
        trainer = SimpleNamespace(env=FakeWrapper(task), agents=Agent(), timesteps=100)
        # A camera 5 m above the base never sees the objects: the env's own cameras must win.
        args = SimpleNamespace(seed=7, envs_per_object=2, episodes_per_object=3, tip_deg=45., closure_radius=.2,
                               front_camera=front(position=(0., 0., 5.)), wrist_camera=wrist())
        with mock.patch.dict(sys.modules, modules):
            records, facts = E.evaluate(trainer, ["a", "b"], E.wave_plan(2, 2, 3), args)
        self.assertEqual(facts["visibility_source"], "env.perception")
        self.assertEqual(facts["perception"]["lostTimeout"], .3)
        by_env = {(r["wave"], r["env_id"]): r for r in records}
        self.assertEqual({key: r["outcome"] for key, r in by_env.items()},
                         {(0, 0): "success", (0, 1): "lost_track", (0, 2): "chassis_collision",
                          (0, 3): "object_fell", (1, 0): "success", (1, 1): "lost_track"})
        lost, success = by_env[(0, 1)], by_env[(0, 0)]
        self.assertTrue(lost["lost_track"] and lost["hard_failure"] and lost["visible_at_start"])
        self.assertEqual(lost["steps"], 4)
        self.assertAlmostEqual(lost["max_unmeasured_s"], .32, places=6)
        self.assertAlmostEqual(lost["max_gap_s"], .32, places=6)
        self.assertIsNone(lost["vis_wrist_fraction"])  # the run has no wrist camera
        self.assertFalse(success["lost_track"])
        self.assertEqual((success["max_unmeasured_s"], success["vis_fraction"]), (0., 1.))
        self.assertTrue(success["visible_at_start"])
        summary = E.summarize(records, ["a", "b"])
        # Object b: environment 1 twice (lost_track), environment 3 once (object_fell).
        self.assertAlmostEqual(summary["per_object"]["b"]["outcome_fractions"]["lost_track"], 2 / 3)
        self.assertAlmostEqual(summary["per_object"]["b"]["max_unmeasured_p90_s"], .32, places=6)


if __name__ == "__main__":
    unittest.main()
