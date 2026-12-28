"""CPU checks of the Level02 V4 Four2 timing CLI, directories and eval lookup."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import yaml

from utils import config


ROOT = Path(__file__).resolve().parents[1]
FOUR2 = "esra_step_v2_four2_ray2"
TIMED = "esra_step_v2_four2_timed_ray2"
FLAG = "--pose_guidance_timing"


def launch(*argv, **overrides):
    env = dict(os.environ, OBJECTS="shapes28", SEED="44", RUN_NAME="", EXPERIMENT_DIR="",
               PYTHON_BIN=sys.executable)
    return subprocess.run(["bash", "level02.sh", "v4", *argv, "--dry-run"], cwd=ROOT,
                          env={**env, **overrides}, capture_output=True, text=True, check=True).stdout


def resolve(*argv, **overrides):
    options = shlex.split(launch(*argv, **overrides).split("train_multistate_DQ_teacher.py ", 1)[1])
    assert options.count(FLAG) <= 1
    args = config.get_params(options)
    cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
    return args, cfg


class TimingLauncherTests(unittest.TestCase):
    def test_presets_and_last_override(self):
        baseline, cfg = resolve(FOUR2)
        self.assertEqual(baseline.wandb_name, FOUR2 +
                         "_aligned_limit_belt20_vx08_pred_v4_current_time_stable_grip_level02_shapes28_s44")
        self.assertEqual(resolve(TIMED), resolve(FOUR2, FLAG, "adaptive"))
        for mode, tag in (("off", ""), ("adaptive", "_timed"), ("selected", "_timed_selected"),
                          ("always", "_timed_always")):
            with self.subTest(mode=mode):
                result = resolve(FOUR2, FLAG, mode)
                self.assertEqual(result, resolve(TIMED, FLAG, "always", f"{FLAG}={mode}"))
                self.assertEqual(result, resolve(FOUR2, f"{FLAG}=selected", FLAG, mode))
                args, run = result
                self.assertEqual(args.wandb_name, baseline.wandb_name.replace("_ray2_", tag + "_ray2_"))
                self.assertEqual(args.pose_guidance_timing, mode)
                self.assertEqual(run["env"]["posePrior"]["guidanceTiming"], mode)
                run["env"]["posePrior"]["guidanceTiming"] = "off"
                self.assertEqual(run, cfg)

    def test_ablation_names_and_resume(self):
        for mode, group in (("four", FOUR2), ("geometry", "esra_step_v2_geom2_ray2"),
                            ("rotation", "esra_step_v2_rot2_ray2")):
            self.assertEqual(resolve(group, FLAG, "adaptive"),
                             resolve(TIMED, "--pose_guidance", mode))
        args, _ = resolve("four2_30k_control", FLAG, "always")
        self.assertEqual(args.wandb_name, "four2_30k_control_timed_always_level02_shapes28_s44")
        self.assertEqual(resolve(TIMED, "--resume")[0].wandb_name, resolve(TIMED)[0].wandb_name)
        self.assertEqual(resolve(TIMED, RUN_NAME="explicit")[0].wandb_name, "explicit")

    def test_invalid_timing(self):
        for arg in (FLAG, FLAG + "=", FLAG + "=invalid"):
            with self.subTest(arg=arg), self.assertRaises(subprocess.CalledProcessError) as err:
                launch(FOUR2, arg)
            self.assertIn(FLAG, err.exception.stderr)

    def test_eval_finds_run_without_forwarding_training_flags(self):
        args, cfg = resolve(TIMED)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / args.wandb_name
            (run / "checkpoints").mkdir(parents=True)
            checkpoint = run / "checkpoints/agent_30000.pt"
            checkpoint.touch()
            (run / "run.yaml").write_text(yaml.safe_dump(cfg))
            (run / "teacher_run.json").write_text(json.dumps(
                {"arguments": vars(args), "config_file": "run.yaml"}))
            output = launch("eval", FOUR2, FLAG, "always", FLAG + "=adaptive", EXPERIMENT_DIR=tmp)
            self.assertIn(str(checkpoint), output)
            self.assertNotIn(FLAG, output)
