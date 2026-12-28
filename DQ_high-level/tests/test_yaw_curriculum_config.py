"""CPU checks of the Level02 Four2 continuation presets and saved reset options."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

import yaml

from utils import config


ROOT = Path(__file__).resolve().parents[1]
FOUR2 = "esra_step_v2_four2_ray2"


def launch(*args, **overrides):
    env = dict(os.environ, OBJECTS="shapes28", SEED="44", RUN_NAME="", EXPERIMENT_DIR="")
    return subprocess.run(["bash", "level02.sh", "v4", *args], cwd=ROOT, env={**env, **overrides},
                          capture_output=True, text=True, check=True).stdout


def resolve(*options, **overrides):
    cmd = launch(*options, "--dry-run", **overrides)
    args = config.get_params(shlex.split(cmd.split("train_multistate_DQ_teacher.py ", 1)[1]))
    cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
    config.apply_pose_prediction_config(cfg, args)
    config.apply_margin_config(cfg, args)
    config.apply_esra_config(cfg, args)
    config.apply_action_scaling_config(cfg, args)
    config.apply_hybrid_grasp_config(cfg, args)
    return args, cfg


class YawCurriculumConfigTests(unittest.TestCase):
    def test_forks_use_same_frozen_recipe_and_separate_outputs(self):
        original, cfg = resolve(FOUR2)
        self.assertEqual(cfg["env"]["yawCurriculum"], config.YAW_CURRICULUM_DEFAULTS)
        self.assertEqual(original.stop_after, 30000)
        self.assertFalse(original.checkpoint)
        source = Path(original.experiment_dir) / original.wandb_name / "checkpoints/agent_30000.pt"
        baseline = None
        for variant, mode in (("control", "off"), ("adaptive", "adaptive"), ("repeat", "repeat")):
            args, run = resolve("four2_35k_" + variant)
            self.assertEqual(args.wandb_name, f"four2_35k_{variant}_level02_shapes28_s44")
            self.assertFalse(args.resume)
            self.assertEqual(Path(args.checkpoint), source)
            self.assertEqual((args.seed, args.timesteps, args.stop_after), (44, 120000, 5000))
            self.assertEqual(config.teacher_run_end(args.timesteps, 30000, args.stop_after), 35000)
            self.assertEqual(run["env"].pop("yawCurriculum"),
                             dict(config.YAW_CURRICULUM_DEFAULTS, mode=mode, metrics=True))
            if baseline is None:
                baseline = run
            self.assertEqual(run, baseline)
            self.assertEqual(run["env"]["posePrior"], cfg["env"]["posePrior"])
            self.assertEqual(run["reward"], cfg["reward"])
            self.assertEqual(run["env"]["asset"]["asset_multi"], cfg["env"]["asset"]["asset_multi"])

    def test_explicit_mode_and_yaml(self):
        args, cfg = resolve(FOUR2, "--yaw_curriculum=adaptive", "--yaw_curriculum_fraction", ".2",
                            "--yaw_curriculum_offset_deg", "15", "--yaw_curriculum_max_episodes", "20")
        self.assertIn("_yaw_adaptive_", args.wandb_name)
        settings = cfg["env"]["yawCurriculum"]
        self.assertEqual(settings, dict(mode="adaptive", metrics=True, fraction=.2, offsetDeg=15., maxEpisodes=20))
        base, _ = resolve(FOUR2)
        self.assertEqual(resolve(FOUR2, "--yaw_curriculum", "off")[0].wandb_name, base.wandb_name)
        blank = config.get_params([])
        for test in ({"mode": "wrong"}, {"offsetDeg": float("nan")}, {"fraction": 1.1},
                     {"fraction": 0}, {"metrics": 1}, {"maxEpisodes": 0}, {"typo": .1}):
            with self.subTest(test=test), self.assertRaisesRegex(ValueError, "yawCurriculum"):
                config.apply_yaw_curriculum_config({"yawCurriculum": test}, blank)
        cfg["env"]["yawCurriculum"]["metrics"] = False
        config.apply_yaw_curriculum_config(cfg["env"], blank)
        self.assertTrue(cfg["env"]["yawCurriculum"]["metrics"])

    def test_unsupported_recipes_and_accidental_fork_reuse(self):
        for options in (("esra_step_v2_four3_ray2",), (FOUR2, "--shape_bank", "inputs_v3_45.npz")):
            with self.subTest(args=options), self.assertRaisesRegex(ValueError, "yaw_curriculum"):
                resolve(*options, "--yaw_curriculum", "adaptive")
        args, cfg = resolve(FOUR2, "--yaw_curriculum", "adaptive")
        with self.assertRaisesRegex(ValueError, "Level02"):
            config.apply_yaw_curriculum_config(dict(cfg["env"], D1_bench_task_level="Level01"), args)
        args.object_name = "sugar_box"
        with self.assertRaisesRegex(ValueError, "shapes28"):
            config.apply_yaw_curriculum_config(cfg["env"], args)
        for opts in (("--resume",), ("--stop_after=12",), ("--checkpoint", "agent_30000.pt")):
            with self.subTest(args=opts), self.assertRaises(subprocess.CalledProcessError):
                resolve("four2_35k_repeat", *opts)
        with tempfile.TemporaryDirectory() as tmp:
            old, _ = resolve(FOUR2, EXPERIMENT_DIR=tmp)
            checkpoint = Path(tmp) / old.wandb_name / "checkpoints/agent_30000.pt"
            with self.assertRaises(subprocess.CalledProcessError) as err:
                launch("four2_35k_repeat", EXPERIMENT_DIR=tmp, PYTHON_BIN="false")
            self.assertIn("Missing Four2 checkpoint", err.exception.stderr)
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            with self.assertRaises(subprocess.CalledProcessError) as err:
                launch("four2_35k_repeat", RUN_NAME=old.wandb_name, EXPERIMENT_DIR=tmp, PYTHON_BIN="false")
            self.assertIn("RUN_NAME", err.exception.stderr)
            run = Path(tmp) / "four2_35k_repeat_level02_shapes28_s44"
            (run / "checkpoints").mkdir(parents=True)
            target = run / "checkpoints/agent_35000.pt"
            target.touch()
            args, cfg = resolve("four2_35k_repeat", EXPERIMENT_DIR=tmp)
            (run / "teacher.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            (run / "teacher_run.json").write_text(json.dumps(dict(arguments=vars(args), config_file="teacher.yaml")))
            output = launch("eval", "four2_35k_repeat", "--dry-run", EXPERIMENT_DIR=tmp)
            self.assertIn(str(target), output)
            self.assertIn("seed: 44", output)
            for direction in ("toward", "away"):
                output = launch("eval", "four2_35k_repeat", "--long_box_yaw", direction, "--dry-run",
                                EXPERIMENT_DIR=tmp)
                self.assertIn("leading end " + direction, output)

    def test_resume_is_strict_eval_is_random_and_old_yaml_defaults_off(self):
        args, cfg = resolve(FOUR2, "--yaw_curriculum", "adaptive")
        expected = cfg["env"]["yawCurriculum"]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            checkpoint = ("--checkpoint", str(run / "checkpoints/agent_35000.pt"))
            metadata = run / "teacher_run.json"
            metadata.write_text(json.dumps(dict(arguments=vars(args), config_file="teacher.yaml")))
            file = run / "teacher.yaml"
            file.write_text(yaml.safe_dump(cfg, sort_keys=False))
            self.assertEqual(resolve(FOUR2, "--resume", *checkpoint)[1]["env"]["yawCurriculum"], expected)
            with self.assertRaisesRegex(ValueError, "yaw_curriculum.*conflicts"):
                resolve(FOUR2, "--resume", *checkpoint, "--yaw_curriculum", "repeat")
            playback = config.configure_teacher_experiment(config.load_cfg(file),
                                                           config.get_params(checkpoint), is_eval=True)
            self.assertEqual(playback["env"]["yawCurriculum"], config.YAW_CURRICULUM_DEFAULTS)
            del cfg["env"]["yawCurriculum"]
            file.write_text(yaml.safe_dump(cfg, sort_keys=False))
            metadata.write_text(json.dumps(dict(arguments={}, config_file="teacher.yaml")))
            self.assertEqual(resolve(FOUR2, "--resume", *checkpoint)[1]["env"]["yawCurriculum"],
                             config.YAW_CURRICULUM_DEFAULTS)


if __name__ == "__main__":
    unittest.main()
