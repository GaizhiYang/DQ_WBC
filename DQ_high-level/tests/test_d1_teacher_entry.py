"""CPU checks for the D1 teacher's saved configuration and backend selection."""

import ast
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/cfg/DQ_teacher_d1_piper.yaml"
spec = importlib.util.spec_from_file_location("d1_teacher_config_test", ROOT / "utils/config.py")
config = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config)


def entry_function(name, **globals_):
    path = ROOT / "train_multistate_DQ_teacher.py"
    node = next(node for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace = {"Path": Path, "json": json, **globals_}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


class D1TeacherEntryTests(unittest.TestCase):
    def test_checkpoint_layout_overrides_launcher_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "teacher_run.json").write_text(json.dumps({"config_file": SOURCE.name}))
            args = config.get_params(["--checkpoint", str(path / "checkpoints/agent_24.pt")])
            for saved, expected in (({}, False), ({"compactTeacherObs": True}, True)):
                (path / SOURCE.name).write_text(json.dumps({"env": saved}))
                cfg = config.load_cfg(SOURCE)
                cfg["env"]["compactTeacherObs"] = not expected
                config.configure_teacher_experiment(cfg, args)
                self.assertIs(cfg["env"]["compactTeacherObs"], expected)

    def test_yaml_paths_and_start_pose_survive_default_cli_and_snapshot(self):
        cfg = config.load_cfg(SOURCE)
        args = config.get_params([])
        asset = dict(cfg["env"]["asset"])
        low_policy = cfg["env"]["low_policy_path"]
        config.configure_teacher_experiment(cfg, args)
        config.apply_margin_config(cfg, args)
        config.validate_teacher_robot_config(cfg, args)
        self.assertEqual(cfg["env"]["robotProfile"], "d1_piper_l")
        self.assertEqual(cfg["env"]["asset"], asset)
        self.assertEqual(cfg["env"]["low_policy_path"], low_policy)
        self.assertEqual(args.task, "B1Z1PickMulti")
        self.assertEqual(config.teacher_robot_start_pose(cfg["env"]), (-2., 0., .45))
        with tempfile.TemporaryDirectory() as directory:
            config.copy_cfg(SOURCE, directory, cfg=cfg)
            config_path = Path(directory) / SOURCE.name
            self.assertEqual(config.load_cfg(config_path), cfg)
            checkpoint = Path(directory) / "checkpoints/agent_24.pt"
            checkpoint.parent.mkdir()
            checkpoint.touch()
            (Path(directory) / "teacher_run.json").write_text(
                json.dumps({"config_file": SOURCE.name}))
            eval_args = SimpleNamespace(checkpoint=str(checkpoint), cfg_file=None)
            selected = entry_function("teacher_config_path")(
                eval_args, is_eval=True, strict_eval=True)
            self.assertEqual(Path(selected), config_path)

    def test_explicit_low_policy_override_and_legacy_b1_start_defaults(self):
        cfg = config.load_cfg(SOURCE)
        args = config.get_params(["--low_policy_path", "/tmp/alternate_d1.onnx"])
        config.apply_teacher_robot_config(cfg, args)
        self.assertEqual(cfg["env"]["low_policy_path"], "/tmp/alternate_d1.onnx")
        self.assertEqual(config.teacher_robot_start_pose({}), (-2., 0., .55))
        self.assertEqual(config.teacher_robot_start_pose({}, is_eval=True), (-.85, 0., .55))
        self.assertEqual(config.teacher_robot_start_pose({"robotStartHeight": .48}), (-2., 0., .48))
        direct_args = config.get_params(["--robot_profile", "d1_piper_l"])
        self.assertEqual(entry_function("teacher_config_path")(direct_args),
                         "data/cfg/DQ_teacher_d1_piper.yaml")
        for pose in ([0, 0, 0], [0, 0, float("nan")], [0, 0, True], [0, 1], "0,0,.45"):
            with self.subTest(pose=pose), self.assertRaisesRegex(ValueError, "robotStartPose"):
                config.teacher_robot_start_pose({"robotStartPose": pose})

    def test_d1_rejects_incompatible_b1_flags_and_methods(self):
        for flag in ("--observe_gait_commands", "--fixed_base", "--pitch_control"):
            cfg = config.load_cfg(SOURCE)
            args = config.get_params([flag])
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, flag):
                config.validate_teacher_robot_config(cfg, args)
        for section, key, value in (("sgs", "mode", "sgs"), ("tsil", "enabled", True)):
            cfg = config.load_cfg(SOURCE)
            cfg["env"][section][key] = value
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, "does not support"):
                config.validate_teacher_robot_config(cfg, config.get_params([]))

    def test_d1_accepts_r_online_but_not_the_unported_margin_features(self):
        cfg = config.load_cfg(SOURCE)
        cfg["env"]["margin"].update(reachModel="analytic")
        config.validate_teacher_robot_config(cfg, config.get_params([]))
        for key, value, name in (("tokens", True, "margin tokens"),
                                 ("curriculum", "frontier", "margin curriculum"),
                                 ("hits", "log", "HITS")):
            cfg = config.load_cfg(SOURCE)
            cfg["env"]["margin"].update({"reachModel": "analytic", key: value})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, name):
                config.validate_teacher_robot_config(cfg, config.get_params([]))

    def test_create_env_selects_d1_backend_and_passes_robot_height(self):
        cfg = config.load_cfg(SOURCE)
        args = config.get_params(["--task", "B1Z1PickMulti", "--roboinfo"])
        args.eval = False
        created = {}

        def d1_backend(**kwargs):
            created.update(kwargs)
            return SimpleNamespace(robot_profile="d1_piper_l")

        module = ModuleType("envs.d1_piper_pickmulti")
        module.D1PiperPickMulti = d1_backend
        create_env = entry_function(
            "create_env", apply_pose_prediction_config=config.apply_pose_prediction_config,
            apply_actor_history_config=config.apply_actor_history_config,
            apply_critic_history_config=config.apply_critic_history_config,
            teacher_robot_start_pose=config.teacher_robot_start_pose,
            B1Z1RoughCfg=lambda: None,
            wrapper=SimpleNamespace(IsaacGymPreview3Wrapper=lambda env, **kwargs: env))
        with patch.dict(sys.modules, {"envs.d1_piper_pickmulti": module}):
            result = create_env(cfg, args, None, None, None)
        self.assertEqual(result.robot_profile, "d1_piper_l")
        self.assertEqual(created["robot_start_pose"], (-2., 0., .45))
        self.assertFalse(created["observe_gait_commands"])

    def test_launcher_enforces_supported_baseline_and_accepts_overrides(self):
        output = subprocess.check_output(
            ["bash", str(ROOT / "train_teacher_d1_piper_ekf.sh"), "--dry-run", "--no-wandb",
             "--num_envs", "4", "--motion_level", "Level00", "--low_policy_path", "/tmp/custom.onnx"],
            cwd="/tmp", text=True)
        command = next(line[len("Command: "):] for line in output.splitlines()
                       if line.startswith("Command: "))
        args = config.get_params(shlex.split(command)[2:])
        self.assertEqual(args.num_envs, 4)
        self.assertEqual(args.motion_level, "Level00")
        self.assertEqual(args.robot_profile, "d1_piper_l")
        self.assertEqual(args.low_policy_path, "/tmp/custom.onnx")
        self.assertFalse(args.observe_gait_commands)
        self.assertFalse(args.wandb)
        cfg = config.load_cfg(ROOT / args.cfg_file)
        config.configure_teacher_experiment(cfg, args)
        margin = config.apply_margin_config(cfg, args)
        config.validate_teacher_robot_config(cfg, args)
        self.assertFalse(cfg["env"]["tsil"]["enabled"])
        self.assertEqual(cfg["env"]["sgs"]["mode"], "disabled")
        self.assertEqual(margin["reachModel"], "")
        self.assertEqual(margin["hits"], "off")

    def test_launcher_passes_r_online_flags_and_keeps_unported_features_off(self):
        output = subprocess.check_output(
            ["bash", str(ROOT / "train_teacher_d1_piper_ekf.sh"), "--dry-run", "--no-wandb",
             "--reach_model", "new:mlp", "--reach_online", "--margin_reward", "--margin_tokens",
             "--hits", "log"], cwd="/tmp", text=True)
        command = next(line[len("Command: "):] for line in output.splitlines()
                       if line.startswith("Command: "))
        args = config.get_params(shlex.split(command)[2:])
        cfg = config.load_cfg(ROOT / args.cfg_file)
        config.configure_teacher_experiment(cfg, args)
        margin = config.apply_margin_config(cfg, args)
        config.validate_teacher_robot_config(cfg, args)
        self.assertEqual(margin["reachModel"], "new:mlp")
        self.assertTrue(margin["online"])
        self.assertTrue(margin["reward"])
        self.assertEqual(cfg["reward"]["scales"]["margin_shaping"], 1.0)
        # The launcher's fixed flags come last and win over unported features.
        self.assertFalse(margin["tokens"])
        self.assertEqual(margin["hits"], "off")
        self.assertEqual(margin["curriculum"], "disabled")


if __name__ == "__main__":
    unittest.main()
