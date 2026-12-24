"""CPU coverage of stable-grip task selection and checkpoint compatibility."""
import json
from pathlib import Path
import tempfile
import unittest

import yaml

from utils import config


SPEC = Path(__file__).resolve().parents[1] / "data/cfg/DQ_teacher_d1_piper_shapes.yaml"
LEVEL02 = ["--motion_level", "Level02"]


def resolve(argv, cfg=None, *, is_eval=False):
    return config.configure_teacher_experiment(
        config.load_cfg(SPEC) if cfg is None else cfg, config.get_params(argv), is_eval=is_eval)


class StableGripConfigTests(unittest.TestCase):
    def test_legacy_default_and_opt_in(self):
        self.assertIsNone(config.get_params([]).stable_grip)
        original = config.load_cfg(SPEC)
        self.assertEqual(original["env"]["stableGrip"], {
            "enabled": False, "forceThreshold": 0.5, "clearanceThreshold": 0.02, "holdSeconds": 1.5})
        for extra in ([], ["--no_stable_grip"]):
            legacy = resolve(LEVEL02 + extra)
            self.assertFalse(legacy["env"]["stableGrip"]["enabled"])
            self.assertEqual(legacy["reward"], original["reward"])
        cfg = resolve(LEVEL02 + ["--stable_grip", "--wheel_table_penalty", "0.05"])
        self.assertTrue(cfg["env"]["stableGrip"]["enabled"])
        self.assertEqual(cfg["env"]["successMode"], "hold")
        self.assertEqual(cfg["env"]["holdSteps"], 10)
        self.assertEqual(cfg["reward"]["scales"], dict(original["reward"]["scales"],
                                                       grip=5., lifting=2., pick_up=50., wheel_table=-.05))

    def test_yaml_override_and_return_to_legacy(self):
        cfg = config.load_cfg(SPEC)
        cfg["env"]["stableGrip"].update(enabled=True, holdSeconds=2.)
        resolve(LEVEL02, cfg)
        self.assertEqual(cfg["env"]["stableGrip"]["holdSeconds"], 2.)
        self.assertEqual(cfg["reward"]["scales"]["grip"], 5.)
        resolve(["--no_stable_grip"], cfg)
        self.assertFalse(cfg["env"]["stableGrip"]["enabled"])
        self.assertEqual(cfg["reward"], config.load_cfg(SPEC)["reward"])

    def test_invalid_settings_and_incompatible_tasks(self):
        for bad in [None, {"unknown": .5}, {"enabled": 1}, {"holdSeconds": False},
                    {"holdSeconds": float("nan")}, {"forceThreshold": 0}, {"clearanceThreshold": -.1}]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "stableGrip"):
                config.stable_grip_config({"stableGrip": bad})
        for extra in [["--motion_level", "Level00"], LEVEL02 + ["--robot_profile", "b1z1"],
                      LEVEL02 + ["--approach_shaping", "potential"]]:
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "--stable_grip"):
                resolve(extra + ["--stable_grip"])

    def test_resume_and_eval_restore_thresholds_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            checkpoint = ["--checkpoint", str(run / "checkpoints/agent_200.pt")]
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "saved.yaml"}))
            settings = {"enabled": True, "forceThreshold": .7, "clearanceThreshold": .03, "holdSeconds": 2.}
            weights = {"grip": 4., "lifting": 1.7, "pick_up": 42.}
            saved = {"env": {"D1_bench_task_level": "Level02", "stableGrip": settings},
                     "reward": {"scales": weights}}
            (run / "saved.yaml").write_text(yaml.safe_dump(saved))
            for is_eval in (True, False):
                argv = checkpoint + ([] if is_eval else ["--resume"])
                cfg = resolve(argv, is_eval=is_eval)
                self.assertEqual(cfg["env"]["D1_bench_task_level"], "Level02")
                self.assertEqual(cfg["env"]["stableGrip"], settings)
                for key, value in weights.items():
                    self.assertEqual(cfg["reward"]["scales"][key], value)
                with self.assertRaisesRegex(ValueError, "--no_stable_grip conflicts"):
                    resolve(argv + ["--no_stable_grip"], is_eval=is_eval)
                with self.assertRaisesRegex(ValueError, "--stable_grip"):
                    resolve(argv + ["--motion_level", "Level00"], is_eval=is_eval)
            cross_level = resolve(checkpoint + ["--motion_level", "Level03"], is_eval=True)
            self.assertEqual(cross_level["env"]["D1_bench_task_level"], "Level03")
            self.assertEqual(cross_level["env"]["stableGrip"], settings)
            fresh = resolve(checkpoint + LEVEL02 + ["--no_stable_grip"])
            self.assertFalse(fresh["env"]["stableGrip"]["enabled"])

    def test_level03_opt_in_and_saved_task_restore(self):
        level03 = ["--motion_level", "Level03"]
        legacy = resolve(level03)
        self.assertFalse(legacy["env"]["stableGrip"]["enabled"])
        cfg = resolve(level03 + ["--stable_grip"])
        for key in ("level03Motion", "level03Reset"):
            self.assertEqual(cfg["env"][key], legacy["env"][key])
        self.assertEqual(cfg["env"]["stableGrip"], dict(config.STABLE_GRIP_DEFAULTS, enabled=True))
        self.assertEqual(cfg["reward"]["scales"], dict(legacy["reward"]["scales"],
                                                       grip=5., lifting=2., pick_up=50.))
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            checkpoint = ["--checkpoint", str(run / "checkpoints/agent_200.pt")]
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "saved.yaml"}))
            (run / "saved.yaml").write_text(yaml.safe_dump(cfg))
            for evaluation in (True, False):
                argv = checkpoint + ([] if evaluation else ["--resume"])
                loaded = resolve(argv, resolve(LEVEL02), is_eval=evaluation)
                self.assertEqual(loaded["env"]["D1_bench_task_level"], "Level03")
                self.assertEqual(loaded["env"]["stableGrip"], cfg["env"]["stableGrip"])
                self.assertEqual(loaded["reward"]["scales"], cfg["reward"]["scales"])

    def test_legacy_checkpoints_ignore_changed_launcher_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            checkpoint = ["--checkpoint", str(run / "checkpoints/agent_200.pt")]
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "saved.yaml"}))
            (run / "saved.yaml").write_text(yaml.safe_dump({"reward": {"scales": {"lifting": .6}}}))
            for is_eval in (True, False):
                argv = checkpoint + ([] if is_eval else ["--resume"])
                cfg = resolve(LEVEL02 + ["--stable_grip"])
                resolve(argv, cfg, is_eval=is_eval)
                self.assertFalse(cfg["env"]["stableGrip"]["enabled"])
                self.assertNotIn("grip", cfg["reward"]["scales"])
                self.assertEqual(cfg["reward"]["scales"]["lifting"], .6)
                with self.assertRaisesRegex(ValueError, "--stable_grip conflicts"):
                    resolve(argv + ["--stable_grip"], is_eval=is_eval)

    def test_missing_run_yaml_uses_saved_argument_or_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            checkpoint = ["--checkpoint", str(run / "checkpoints/agent_200.pt")]
            cfg = resolve(LEVEL02 + ["--stable_grip"])
            resolve(checkpoint, cfg, is_eval=True)
            self.assertFalse(cfg["env"]["stableGrip"]["enabled"])
            self.assertEqual(cfg["reward"], config.load_cfg(SPEC)["reward"])
            (run / "teacher_run.json").write_text(json.dumps({"arguments": {"stable_grip": True}}))
            cfg = resolve(checkpoint, is_eval=True)
            self.assertTrue(cfg["env"]["stableGrip"]["enabled"])
            self.assertEqual(cfg["env"]["D1_bench_task_level"], "Level02")
            self.assertEqual(cfg["reward"]["scales"]["grip"], 5.)


if __name__ == "__main__":
    unittest.main()
