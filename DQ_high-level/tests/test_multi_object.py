"""CPU checks for multi-object teacher training (30 objects on D1 + Piper-L).

Covers the D1 object list, --object_name/OBJECTS selection, the launcher, the
object-to-environment order of the grasp predictions, T's held-out split and
the success-rate window. Isaac Gym itself is not needed.
"""

import ast
import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from modules import reachability as R
from utils import config
from utils.pick_success import RollingEpisodeSuccess, format_success_summary, success_window_size

ROOT = Path(__file__).resolve().parents[1]
D1_CONFIG = ROOT / "data/cfg/DQ_teacher_d1_piper.yaml"
B1_CONFIG = ROOT / "data/cfg/DQ_teacher.yaml"
PREDICTIONS = ROOT / "PredictPiontTransform/transform_info/contact_grasp_info_mul"
LAUNCHER = ROOT / "train_teacher_d1_piper_ekf.sh"
ESRA_FULL_6D = ("--esra", "--future_pose_horizons", "0.30", "0.60", "0.90", "--reach_model", "new:mlp",
                "--reach_online", "--reach_goal", "pose", "--esra_privileged_critic",
                "--esra_supervision", "--margin_reward")


def objects_of(path):
    return yaml.safe_load(path.read_text())["env"]["asset"]["asset_multi"]


def run_launcher(*argv, **environment):
    env = {key: value for key, value in os.environ.items()
           if key not in ("OBJECTS", "EXPERIMENT_DIR")}
    env.update(environment)
    return subprocess.run(["bash", str(LAUNCHER), "--dry-run", "--no-wandb", *argv],
                          cwd="/tmp", text=True, capture_output=True, env=env)


def launcher_args(*argv, **environment):
    result = run_launcher(*argv, **environment)
    if result.returncode:
        raise AssertionError(result.stderr)
    command = next(line[len("Command: "):] for line in result.stdout.splitlines()
                   if line.startswith("Command: "))
    return config.get_params(shlex.split(command)[2:])


class D1ObjectListTests(unittest.TestCase):
    def test_d1_lists_the_thirty_objects_of_the_b1_teacher_in_the_same_order(self):
        d1, b1 = objects_of(D1_CONFIG), objects_of(B1_CONFIG)
        self.assertEqual(len(d1), 30)
        self.assertEqual(list(d1), list(b1))
        for name in d1:
            with self.subTest(object=name):
                expected = dict(b1[name], height=.002) if name == "plate_holder" else b1[name]
                self.assertEqual(d1[name], expected)
        self.assertEqual(sorted(entry["dict_idx"] for entry in d1.values()), list(range(30)))
        # The single-object runs so far used sugar_box with prediction file 01.
        self.assertEqual(d1["sugar_box"], {"dict_idx": 1, "height": .045,
                                           "orientation": [.707, 0, 0, .707], "scale": 1.})

    def test_spawn_heights_match_the_settled_poses_behind_the_grasp_predictions(self):
        """The predictions were labelled on objects resting on a 0.4 m table top."""
        states = torch.load(PREDICTIONS.parent / "30all_nomove_cube_root_states5.pt", map_location="cpu")[0]
        for name, entry in objects_of(D1_CONFIG).items():
            with self.subTest(object=name):
                rest = float(states[entry["dict_idx"], 2]) - .4
                self.assertLess(abs(entry["height"] - rest), .01)

    def test_every_object_has_its_mesh_feature_and_thirty_grasp_predictions(self):
        asset = yaml.safe_load(D1_CONFIG.read_text())["env"]["asset"]
        object_dir = ROOT / asset["assetRoot"] / asset["assetFileObj"]
        for name, entry in objects_of(D1_CONFIG).items():
            with self.subTest(object=name):
                for filename in ("model.urdf", "collision.obj"):
                    self.assertTrue((object_dir / name / filename).is_file())
                self.assertEqual(np.load(object_dir / name / "features.npy").shape, (1, 1024))
                prediction = json.loads(
                    (PREDICTIONS / "predictions_image_{:02d}.json".format(entry["dict_idx"])).read_text())
                self.assertEqual(np.asarray(prediction["transform"]).shape, (30, 4, 4))

    def test_grasp_predictions_follow_the_environment_object_order(self):
        """Environment i holds object i % N (b1z1_pickmulti._create_extra); its
        candidates must come from that object's prediction file."""
        from utils.grasp_candidates import get_predict_point
        selected = config.select_objects(objects_of(D1_CONFIG), "mug,sugar_box,bowl")
        indices = [entry["dict_idx"] for entry in selected.values()]
        with patch("os.getcwd", return_value=str(ROOT)), contextlib.redirect_stdout(io.StringIO()):
            camera, grasps, initial = get_predict_point(
                cube_predict_info_path="contact_grasp_info_mul",
                cube_root_states_info_path="30all_nomove_cube_root_states5.pt",
                num_env=7, intervel=23, delta_height=.1, object_indices=indices)
        self.assertEqual(tuple(grasps.shape), (7, 30, 4, 4))
        self.assertEqual(tuple(camera.shape), (7, 30, 6))
        for env in range(7):
            expected = json.loads((PREDICTIONS / "predictions_image_{:02d}.json".format(
                indices[env % 3])).read_text())["transform"]
            torch.testing.assert_close(grasps[env], torch.tensor(expected, dtype=torch.float32))


class ObjectSelectionTests(unittest.TestCase):
    def setUp(self):
        self.objects = objects_of(D1_CONFIG)

    def test_default_and_all_keep_every_object_in_yaml_order(self):
        for spec in (None, "all", " all "):
            with self.subTest(spec=spec):
                self.assertEqual(list(config.select_objects(self.objects, spec)), list(self.objects))

    def test_one_name_or_a_list_keeps_the_given_order_without_repeats(self):
        self.assertEqual(config.select_objects(self.objects, "sugar_box"),
                         {"sugar_box": self.objects["sugar_box"]})
        selected = config.select_objects(self.objects, " mug, sugar_box,mug,")
        self.assertEqual(list(selected), ["mug", "sugar_box"])
        self.assertEqual([entry["dict_idx"] for entry in selected.values()], [12, 1])

    def test_unknown_empty_and_shared_prediction_files_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown --object_name 'teapot'"):
            config.select_objects(self.objects, "sugar_box,teapot")
        with self.assertRaisesRegex(ValueError, "needs an object name"):
            config.select_objects(self.objects, " , ")
        with self.assertRaisesRegex(ValueError, "share a dict_idx"):
            config.select_objects({"a": {"dict_idx": 1}, "b": {"dict_idx": 1}}, "all")
        with self.assertRaisesRegex(ValueError, "lists no objects"):
            config.select_objects({}, None)

    def test_strict_sgs_evaluation_still_requires_sugar_box_alone(self):
        cfg = config.load_cfg(B1_CONFIG)
        args = config.get_params(["--object_name", "all"])
        args.checkpoint, args.resume, args.eval_episodes = "agent_24.pt", False, 10
        with self.assertRaisesRegex(ValueError, "supports --object_name sugar_box"):
            config.configure_teacher_experiment(cfg, args, is_eval=True, strict_eval=True)


class LauncherObjectTests(unittest.TestCase):
    def test_default_stays_sugar_box_in_the_existing_directory(self):
        args = launcher_args()
        self.assertEqual(args.object_name, "sugar_box")
        self.assertEqual(args.experiment_dir, "DQ_teacher/d1-piper-pick-sugar-box-ekf")

    def test_objects_all_or_a_list_use_the_multi_object_directory(self):
        for argv, environment, expected in (((), {"OBJECTS": "all"}, "all"),
                                            (("--object_name", "green_bowl,mug"), {}, "green_bowl,mug"),
                                            (("--object_name=all",), {"OBJECTS": "mug"}, "all")):
            with self.subTest(argv=argv, environment=environment):
                args = launcher_args(*argv, **environment)
                self.assertEqual(args.object_name, expected)
                self.assertEqual(args.experiment_dir, "DQ_teacher/d1-piper-pick-multi-ekf")

    def test_one_other_object_or_an_explicit_directory(self):
        args = launcher_args("--object_name", "power_drill")
        self.assertEqual(args.object_name, "power_drill")
        self.assertEqual(args.experiment_dir, "DQ_teacher/d1-piper-pick-power-drill-ekf")
        args = launcher_args(OBJECTS="all", EXPERIMENT_DIR="DQ_teacher/custom")
        self.assertEqual(args.experiment_dir, "DQ_teacher/custom")

    def test_missing_object_value_fails_before_training(self):
        for argv, environment in ((("--object_name",), {}), ((), {"OBJECTS": " , "})):
            with self.subTest(argv=argv, environment=environment):
                result = run_launcher(*argv, **environment)
                self.assertEqual(result.returncode, 2)
                self.assertIn("needs an object name", result.stderr)

    def test_full_6d_esra_command_configures_with_all_thirty_objects(self):
        args = launcher_args(*ESRA_FULL_6D, OBJECTS="all")
        cfg = config.load_cfg(ROOT / args.cfg_file)
        config.configure_teacher_experiment(cfg, args)
        config.apply_pose_prediction_config(cfg, args)
        margin = config.apply_margin_config(cfg, args)
        config.validate_teacher_robot_config(cfg, args)
        esra = config.apply_esra_config(cfg, args)
        selected = config.select_objects(cfg["env"]["asset"]["asset_multi"], args.object_name)
        self.assertEqual(len(selected), 30)
        self.assertTrue(esra["enabled"] and esra["supervision"] and esra["privilegedCritic"])
        self.assertEqual((margin["reachGoal"], margin["online"], margin["reward"]), ("pose", True, True))


class HeldOutSplitTests(unittest.TestCase):
    def split(self, num_envs, group):
        learner = R.ReachLearner(R.TimeToReach(R.reach_state_dim(1), kind="mlp", hidden=16, latent=8),
                                 num_envs, "cpu", window=8, max_steps=4, validation_group=group)
        return learner.train_envs, learner.validation_envs

    def test_every_object_appears_in_both_splits(self):
        num_envs, objects = 8192, 30
        train, validation = self.split(num_envs, objects)
        self.assertEqual(train.numel() + validation.numel(), num_envs)
        self.assertEqual(set((validation % objects).tolist()), set(range(objects)))
        self.assertEqual(set((train % objects).tolist()), set(range(objects)))
        share = validation.numel() / num_envs
        self.assertGreater(share, .09)
        self.assertLess(share, .11)
        # The old id % 10 rule held out all environments of objects 0, 10 and 20.
        old = torch.arange(num_envs)[torch.arange(num_envs) % 10 == 0]
        self.assertEqual(set((old % objects).tolist()), {0, 10, 20})

    def test_one_object_keeps_the_original_split(self):
        train, validation = self.split(64, 1)
        torch.testing.assert_close(validation, torch.arange(0, 64, 10))

    def test_group_must_be_a_positive_integer(self):
        for group in (0, -1, 1.5, True):
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, "validation_group"):
                self.split(8, group)


class SuccessWindowTests(unittest.TestCase):
    def test_window_holds_about_one_hundred_episodes_per_object(self):
        self.assertEqual(success_window_size(1), 1000)
        self.assertEqual(success_window_size(5), 1000)
        self.assertEqual(success_window_size(30), 3000)

    def test_summary_line_lists_the_total_and_every_object(self):
        window = RollingEpisodeSuccess(success_window_size(3))
        window.extend([(0, True), (0, False), (1, True)])
        names = ["mug", "bowl", "pitcher"]
        line = format_success_summary(window.metrics(names), names)
        self.assertEqual(line, "total 66.7% (2/3) | mug 50.0% (1/2) | bowl 100.0% (1/1) | pitcher N/A (0/0)")
        self.assertEqual(format_success_summary(RollingEpisodeSuccess().metrics(names), names),
                         "total N/A (0/0) | mug N/A (0/0) | bowl N/A (0/0) | pitcher N/A (0/0)")


def pick_task_method(name, **globals_):
    """One B1Z1PickMulti method, without importing Isaac Gym."""
    path = ROOT / "envs/b1z1_pickmulti.py"
    task = next(node for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.ClassDef) and node.name == "B1Z1PickMulti")
    node = next(node for node in task.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = dict(globals_)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


class EpisodeOutcomeTests(unittest.TestCase):
    def setUp(self):
        self.lines = []
        stub_tqdm = type("StubTqdm", (), {"write": staticmethod(self.lines.append)})
        names = dict(torch=torch, tqdm=stub_tqdm, format_success_summary=format_success_summary)

        class Task:
            _record_episode_outcomes = pick_task_method("_record_episode_outcomes", **names)
            _print_object_success_rates = pick_task_method("_print_object_success_rates", **names)
        self.Task = Task

    def task(self, objects):
        task = self.Task()
        task.obj_list = objects
        task.success_window = RollingEpisodeSuccess(success_window_size(len(objects)))
        task.episode_outcome_recorded = torch.zeros(6, dtype=torch.bool)
        task.progress_buf = torch.full((6,), 5)
        task.extras, task.global_step_counter, task.sgs_log_interval = {}, 100, 240
        return task

    def finish(self, task, envs, successes):
        task.reset_buf = torch.zeros(6, dtype=torch.long)
        task.reset_buf[envs] = 1
        task.episode_outcome_recorded[envs] = False
        task.pick_success_recorded = torch.zeros(6, dtype=torch.bool)
        task.pick_success_recorded[successes] = True
        task._record_episode_outcomes()

    def test_several_objects_get_rates_and_one_line_per_logging_interval(self):
        task = self.task(["mug", "bowl", "pitcher"])
        self.finish(task, [0, 1, 3], [0, 3])  # environments 0 and 3 hold the mug
        rates = task.extras["success_rate"]
        self.assertEqual((rates["SuccessRate / total"], rates["SuccessRate / mug"],
                          rates["SuccessRate / bowl"]), (2 / 3, 1., 0.))
        self.assertNotIn("SuccessRate / pitcher", rates)
        self.assertEqual(self.lines, ["[Success step=100 window=1000] total 66.7% (2/3) | mug 100.0% (2/2) "
                                      "| bowl 0.0% (0/1) | pitcher N/A (0/0)"])
        task.global_step_counter = 339
        self.finish(task, [2], [2])
        self.assertEqual(len(self.lines), 1)
        self.assertEqual(task.extras["success_rate"]["SuccessRate / pitcher"], 1.)
        task.global_step_counter = 340
        self.finish(task, [5], [])
        self.assertEqual(len(self.lines), 2)
        self.assertTrue(self.lines[1].startswith("[Success step=340 window=1000] total 60.0% (3/5)"))

    def test_one_object_keeps_the_per_step_dictionary(self):
        task = self.task(["sugar_box"])
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.finish(task, [0, 1], [1])
        self.assertEqual(self.lines, [])
        self.assertIn("'SuccessRate / sugar_box': 0.5", output.getvalue())
        self.assertIn("'window_size': 1000", output.getvalue())


class PlaybackObjectTests(unittest.TestCase):
    def test_dry_run_checks_the_object_against_the_run_and_names_the_output(self):
        import play_teacher_sgs_ekf as play
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "checkpoints").mkdir()
            (run / "checkpoints/agent_24.pt").touch()
            cfg = yaml.safe_load(D1_CONFIG.read_text())
            cfg["env"]["asset"]["asset_multi"] = config.select_objects(cfg["env"]["asset"]["asset_multi"],
                                                                       "sugar_box,mug")
            (run / D1_CONFIG.name).write_text(yaml.safe_dump(cfg, sort_keys=False))
            (run / "teacher_run.json").write_text(json.dumps({"config_file": D1_CONFIG.name}))
            base = ["--run_dir", str(run), "--task-mode", "saved", "--dry-run"]
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                play.main(base + ["--object_name", "mug"])
            self.assertIn("Object: mug", output.getvalue())
            self.assertIn("/videos/saved_mug_agent_24_", output.getvalue())
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                play.main(base)
            self.assertIn("/videos/saved_agent_24_", output.getvalue())
            with contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
                play.main(base + ["--object_name", "pitcher"])
            self.assertIn("not one of the run's objects: sugar_box, mug", error.getvalue())


if __name__ == "__main__":
    unittest.main()
