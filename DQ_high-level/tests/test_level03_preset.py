"""CPU checks for the Level03-H preset (--level03_preset hard); no Isaac Gym or torch needed.

Covers the resolved configuration (only the intended keys change, Level03
itself is untouched), the validations, both launchers and the evaluation's
dry run. The rolling-start motion itself is tested in test_level03_motion.py.
"""

import contextlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import config  # noqa: E402

D1_CONFIG = ROOT / "data/cfg/DQ_teacher_d1_piper.yaml"
B1_CONFIG = ROOT / "data/cfg/DQ_teacher.yaml"
CHANGED_MOTION = {"rollingStart", "maxSpeed", "maxYawRate", "yawAcceleration", "straightProbability",
                  "turnHoldTime"}


def resolve(argv, path=D1_CONFIG):
    args = config.get_params(list(argv))
    cfg = config.load_cfg(str(path))
    config.configure_teacher_experiment(cfg, args)
    return cfg["env"]


def launcher_command(script, *argv, objects="all"):
    result = subprocess.run(["bash", str(ROOT / script), "--dry-run", "--no-wandb", *argv],
                            env={"OBJECTS": objects, "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
    return result.returncode, result.stdout + result.stderr


class PresetConfigTests(unittest.TestCase):
    def test_level03_h_changes_only_the_intended_keys(self):
        base, hard = resolve([]), resolve(["--level03_preset", "hard"])
        changed = {key for key in hard["level03Motion"] if hard["level03Motion"][key] != base["level03Motion"][key]}
        self.assertEqual(changed, CHANGED_MOTION)
        motion = hard["level03Motion"]
        self.assertEqual((motion["maxSpeed"], motion["maxYawRate"], motion["yawAcceleration"]), (.5, .7, 6.3))
        self.assertEqual((motion["straightProbability"], motion["turnHoldTime"]), (.2, [1., 2.5]))
        self.assertIs(motion["rollingStart"], True)
        self.assertEqual((motion["stopProbability"], motion["reverseProbability"]), (0., 0.))
        self.assertEqual(hard["level03Reset"]["distanceRange"], [2., 3.])
        self.assertEqual({k: v for k, v in hard["level03Reset"].items() if k != "distanceRange"},
                         {k: v for k, v in base["level03Reset"].items() if k != "distanceRange"})
        self.assertEqual(hard["level03Preset"], "hard")
        # Nothing outside the Level03 blocks changes.
        rest = {key for key in set(base) | set(hard) if base.get(key) != hard.get(key)}
        self.assertEqual(rest, {"level03Motion", "level03Reset", "level03Preset"})

    def test_level03_itself_is_unchanged(self):
        saved = yaml.safe_load(D1_CONFIG.read_text())["env"]
        base = resolve([])
        self.assertIs(base["level03Motion"]["rollingStart"], False)
        self.assertNotIn("level03Preset", base)
        for key, value in saved["level03Motion"].items():
            self.assertEqual(base["level03Motion"][key], value, key)
        self.assertEqual(base["level03Reset"]["distanceRange"], saved["level03Reset"]["distanceRange"])
        self.assertIs(config.level03_motion_config({})["rollingStart"], False)

    def test_hard_keeps_the_robot_limit_and_level03_response_time(self):
        base, hard = resolve([]), resolve(["--level03_preset", "hard"])
        # The carrier's per-axis limits are independent of the D1 forward command.
        self.assertEqual(base["baseCommandVelocityLimit"], .6)
        self.assertEqual(hard["baseCommandVelocityLimit"], base["baseCommandVelocityLimit"])

        def steering_tau(motion):
            return 4 * motion["maxYawRate"] / (math.e * motion["yawAcceleration"])

        self.assertAlmostEqual(steering_tau(hard["level03Motion"]), steering_tau(base["level03Motion"]), places=9)

    def test_preset_is_idempotent(self):
        env = resolve(["--level03_preset", "hard"])
        again = config.apply_level03_preset(json.loads(json.dumps(env)), "hard")
        self.assertEqual(config.level03_motion_config(again), env["level03Motion"])

    def test_rejections(self):
        for argv, path, message in ((["--level03_preset", "hard", "--motion_level", "Level02"], D1_CONFIG, "Level02"),
                                    (["--level03_preset", "hard", "--sgs_mode", "uniform"], D1_CONFIG, "SGS"),
                                    (["--level03_preset", "hard", "--motion_level", "Level03"], B1_CONFIG, "D1")):
            with self.subTest(argv=argv, path=path.name), self.assertRaisesRegex(ValueError, message):
                resolve(argv, path)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            config.get_params(["--level03_preset", "easy"])
        env = yaml.safe_load(D1_CONFIG.read_text())["env"]
        env["level03Motion"]["rollingStart"] = 1
        with self.assertRaisesRegex(ValueError, "rollingStart"):
            config.level03_motion_config(env)
        with self.assertRaisesRegex(ValueError, "Unknown Level03 preset"):
            config.apply_level03_preset(env, "medium")


class LauncherTests(unittest.TestCase):
    def test_both_launchers_pass_the_preset_and_use_their_own_directory(self):
        for script, directory in (("train_teacher_d1_piper_ekf.sh", "d1-piper-pick-multi-ekf"),
                                  ("train_teacher_d1_piper_baseline.sh", "d1-piper-pick-multi-dqnet")):
            for argv in (["--level03_preset", "hard"], ["--level03_preset=hard"]):
                with self.subTest(script=script, argv=argv):
                    code, text = launcher_command(script, *argv)
                    self.assertEqual(code, 0, text)
                    self.assertIn("--experiment_dir DQ_teacher/{}-l03h ".format(directory), text)
                    self.assertIn(" ".join(argv), text)
            code, text = launcher_command(script)
            self.assertIn("--experiment_dir DQ_teacher/{} ".format(directory), text)
            self.assertNotIn("level03_preset", text)
            code, text = launcher_command(script, "--level03_preset", "hard", objects="sugar_box")
            self.assertIn("d1-piper-pick-sugar-box-", text)
            self.assertIn("-l03h ", text)
            code, text = launcher_command(script, "--level03_preset", "easy")
            self.assertEqual(code, 2)
            self.assertIn("must be hard", text)


class EvaluationDryRunTests(unittest.TestCase):
    def make_run(self, root):
        run = Path(root) / "group" / "run"
        (run / "checkpoints").mkdir(parents=True)
        (run / "checkpoints" / "agent_25000.pt").write_bytes(b"")
        cfg = yaml.safe_load(D1_CONFIG.read_text())
        names = list(cfg["env"]["asset"]["asset_multi"])[:2]
        cfg["env"]["asset"]["asset_multi"] = {name: cfg["env"]["asset"]["asset_multi"][name] for name in names}
        (run / "DQ_teacher_d1_piper.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        (run / "teacher_run.json").write_text(json.dumps({
            "arguments": {"object_name": "all"}, "config_file": "DQ_teacher_d1_piper.yaml",
            "planned_timesteps": 120000}))
        return run.resolve()

    def dry_run(self, *argv):
        import eval_level03_multi as E

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            E.main([*argv, "--dry-run"])
        return out.getvalue()

    def test_zero_shot_level03_h(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root)
            text = self.dry_run("--run_dir", str(run), "--checkpoint", "25000")
            self.assertIn("Task: Level03, the run's saved settings: standstill start", text)
            self.assertIn(str(run / "eval" / "level03_agent_25000_seed2026_"), text)
            text = self.dry_run("--run_dir", str(run), "--checkpoint", "25000", "--level03_preset", "hard")
            self.assertIn("Task: Level03-H (preset hard), applied at evaluation: rolling start, "
                          "carrier <= 0.5 m/s per axis and 0.7 rad/s, stop/reverse 0/0, start 2-3 m", text)
            self.assertIn(str(run / "eval" / "level03h_agent_25000_seed2026_"), text)

    def test_a_level03_h_run_replays_its_own_task(self):
        with tempfile.TemporaryDirectory() as root:
            run = self.make_run(root)
            cfg = yaml.safe_load((run / "DQ_teacher_d1_piper.yaml").read_text())
            config.apply_level03_preset(cfg["env"], "hard")
            (run / "DQ_teacher_d1_piper.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            text = self.dry_run("--run_dir", str(run))
            self.assertIn("Task: Level03-H (preset hard), the run's saved settings: rolling start", text)
            self.assertIn(str(run / "eval" / "level03h_agent_25000_seed2026_"), text)


if __name__ == "__main__":
    unittest.main()
