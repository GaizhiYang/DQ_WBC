"""Saved D1 controller compatibility when switching the baseline to cached IK."""
import ast
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

import yaml

from utils import config
from utils.d1_piper_robot import resolve_arm_target_frame


ROOT = Path(__file__).resolve().parents[1]


def snapshot(directory, settings, name="teacher.yaml", metadata=True):
    directory = Path(directory)
    path = directory / name
    cfg = {"env": {"robotProfile": "d1_piper_l", **settings}}
    path.write_text(yaml.safe_dump(cfg))
    if metadata:
        (directory / "teacher_run.json").write_text(json.dumps({"config_file": name}))
    return cfg, path


def entry_configuration_prefix():
    """Run the real entry up to the guard without creating a simulator."""
    path = ROOT / "train_multistate_DQ_teacher.py"
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_trainer")
    end = next(i for i, statement in enumerate(node.body)
               if isinstance(statement, ast.If) and any(
                   isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                   and n.func.id == "validate_d1_resume_arm_control" for n in ast.walk(statement)))
    node.body = node.body[:end + 1] + [ast.Return(value=ast.Name(id="cfg", ctx=ast.Load()))]
    choose = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "teacher_config_path")
    namespace = dict(__file__=str(path), Path=Path, os=os, json=json, deepcopy=deepcopy,
                     get_params=config.get_params, set_seed=lambda seed: None,
                     cprint=lambda *args: None, load_cfg=config.load_cfg,
                     configure_teacher_experiment=config.configure_teacher_experiment,
                     validate_d1_resume_arm_control=config.validate_d1_resume_arm_control)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[choose, node], type_ignores=[])),
                 str(path), "exec"), namespace)
    return namespace["get_trainer"]


class D1ArmTargetFrameTests(unittest.TestCase):
    def test_old_snapshots_keep_their_original_frame_and_explicit_choice_wins(self):
        legacy = {"referenceBaseline": True}
        self.assertEqual(resolve_arm_target_frame(legacy), "world")
        self.assertEqual(legacy, {"referenceBaseline": True})
        self.assertEqual(resolve_arm_target_frame({}), "body")
        self.assertEqual(resolve_arm_target_frame({"referenceBaseline": False}), "body")
        self.assertEqual(resolve_arm_target_frame({**legacy, "armTargetFrame": "body"}), "body")
        self.assertEqual(resolve_arm_target_frame({"armTargetFrame": "world"}), "world")

    def test_invalid_frames_and_gains_fail_before_environment_construction(self):
        base = config.load_cfg(ROOT / "data/cfg/DQ_teacher_d1_piper.yaml")
        for value in ("", "cache", "BODY", None, True, [], 1):
            cfg = deepcopy(base)
            cfg["env"]["armTargetFrame"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "armTargetFrame"):
                config.validate_teacher_robot_config(cfg, config.get_params([]))
        for key in ("armIkDamping", "armMaxJointTargetVelocity"):
            for value in (0, -.1, True, None, float("nan"), float("inf")):
                cfg = deepcopy(base)
                cfg["env"][key] = value
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    config.validate_teacher_robot_config(cfg, config.get_params([]))


class D1ArmResumeTests(unittest.TestCase):
    def test_old_world_run_cannot_silently_resume_with_new_body_template(self):
        with tempfile.TemporaryDirectory() as directory:
            saved, path = snapshot(directory, {"referenceBaseline": True})
            original = path.read_bytes()
            requested = deepcopy(saved)
            requested["env"]["armTargetFrame"] = "body"
            with self.assertRaisesRegex(ValueError, "armTargetFrame.*new RUN_NAME.*--cfg_file"):
                config.validate_d1_resume_arm_control(requested, directory)
            self.assertEqual(path.read_bytes(), original)
            self.assertNotIn("armTargetFrame", saved["env"])

    def test_matching_effective_frame_and_defaults_are_accepted(self):
        for reference, frame in ((True, "world"), (False, "body")):
            with self.subTest(reference=reference), tempfile.TemporaryDirectory() as directory:
                saved, _ = snapshot(directory, {"referenceBaseline": reference})
                requested = deepcopy(saved)
                requested["env"].update(armTargetFrame=frame, armIkDamping=.02,
                                         armMaxJointTargetVelocity=1.)
                config.validate_d1_resume_arm_control(requested, directory)

    def test_changed_damping_or_target_slew_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            saved, _ = snapshot(directory, {"referenceBaseline": True})
            for key, value in (("armIkDamping", .05), ("armMaxJointTargetVelocity", 2.)):
                requested = deepcopy(saved)
                requested["env"][key] = value
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    config.validate_d1_resume_arm_control(requested, directory)

    def test_metadata_selects_original_snapshot_over_other_yaml_files(self):
        with tempfile.TemporaryDirectory() as directory:
            saved, _ = snapshot(directory, {"referenceBaseline": True}, name="original.yaml")
            requested, _ = snapshot(directory, {"armTargetFrame": "body"},
                                    name="aaa_new_template.yaml", metadata=False)
            config.validate_d1_resume_arm_control(saved, directory)
            with self.assertRaisesRegex(ValueError, "armTargetFrame"):
                config.validate_d1_resume_arm_control(requested, directory)

    def test_legacy_single_yaml_fallback_and_missing_or_ambiguous_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            saved, path = snapshot(directory, {}, name="legacy.yml", metadata=False)
            config.validate_d1_resume_arm_control(saved, directory)
            (Path(directory) / "another.yaml").write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, "expected one saved YAML"):
                config.validate_d1_resume_arm_control(saved, directory)
            (Path(directory) / "teacher_run.json").write_text(json.dumps({"config_file": "missing.yaml"}))
            with self.assertRaisesRegex(ValueError, "saved config is missing"):
                config.validate_d1_resume_arm_control(saved, directory)

    def test_real_resume_entry_checks_explicit_new_template_before_simulation(self):
        prepare = entry_configuration_prefix()
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "v3"
            (run_dir / "checkpoints").mkdir(parents=True)
            (run_dir / "checkpoints/agent_20000.pt").touch()
            old = config.load_cfg(ROOT / "data/cfg/DQ_teacher_d1_piper_baseline.yaml")
            old["env"].pop("armTargetFrame", None)
            old_path = run_dir / "original.yaml"
            old_path.write_text(yaml.safe_dump(old))
            (run_dir / "teacher_run.json").write_text(json.dumps({"config_file": old_path.name}))
            new = deepcopy(old)
            new["env"]["armTargetFrame"] = "body"
            new_path = Path(directory) / "new_template.yaml"
            new_path.write_text(yaml.safe_dump(new))
            args = ["--resume", "--experiment_dir", directory, "--wandb_name", "v3"]
            with self.assertRaisesRegex(ValueError, "armTargetFrame.*new RUN_NAME"):
                prepare(argv=args + ["--cfg_file", str(new_path)])
            restored = prepare(argv=args + ["--cfg_file", str(old_path)])
            self.assertEqual(resolve_arm_target_frame(restored["env"]), "world")
            self.assertNotIn("armTargetFrame", yaml.safe_load(old_path.read_text())["env"])

    def test_non_d1_runs_are_not_subject_to_the_new_guard(self):
        config.validate_d1_resume_arm_control({"env": {}}, "/nonexistent/run")


if __name__ == "__main__":
    unittest.main()
