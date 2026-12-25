"""CPU tests of the training-only ESRA pose prior and the Level02 presets."""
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
SPEC = ROOT / "data/cfg/DQ_teacher_d1_piper_shapes.yaml"
COMMON = ["--motion_level", "Level02", "--esra", "--stable_grip"]
GROUPS = {"esra_base": "off", "esra_pose": "full", "esra_pose_pos": "position",
          "esra_pose_uncond": "unconditional", "esra_geo": "geometry",
          "esra_pose_sigmoid": "full", "esra_pose_pos_sigmoid": "position",
          "esra_pose_uncond_sigmoid": "unconditional",
          "esra_axis": "axis", "esra_axis_no_lateral": "axis_no_lateral",
          "esra_axis_no_approach": "axis_no_approach", "esra_axis_no_closing": "axis_no_closing",
          "esra_axis_endpoint": "axis_endpoint"}


def resolve(argv, cfg=None, *, is_eval=False):
    cfg = config.load_cfg(SPEC) if cfg is None else cfg
    config.configure_teacher_experiment(cfg, config.get_params(argv), is_eval=is_eval)
    return cfg["env"]["posePrior"]


def launch(group, *extra):
    line = subprocess.check_output(
        ["bash", str(ROOT / "level02.sh"), "v4", group, "--dry-run", *extra], cwd="/tmp", text=True,
        env=dict(os.environ, OBJECTS="shapes", SEED="44", RUN_NAME=""))
    return config.get_params(shlex.split(line.split("train_multistate_DQ_teacher.py ", 1)[1]))


class PosePriorConfigTests(unittest.TestCase):
    def test_yaml_cli_and_off(self):
        cfg = config.load_cfg(SPEC)
        self.assertEqual(cfg["env"]["posePrior"], config.POSE_PRIOR_DEFAULTS)
        self.assertEqual(config.pose_prior_config({}), config.POSE_PRIOR_DEFAULTS)
        self.assertEqual(config.pose_prior_config({"posePrior": {"mode": False}})["mode"], "off")
        cfg["env"]["posePrior"] = {"mode": "position", "weight": .2}
        self.assertEqual(resolve(COMMON, cfg)["mode"], "position")
        opts = ["--pose_prior", "full", "--pose_prior_weight", ".3", "--pose_prior_start_distance", ".25",
                "--pose_prior_full_distance", ".07", "--pose_prior_episode_cap", "3",
                "--pose_prior_batch_size", "512", "--pose_prior_updates", "2", "--pose_prior_lr", ".0003",
                "--pose_prior_gradient_penalty", "0"]
        self.assertEqual(resolve(COMMON + opts, cfg),
                         dict(mode="full", mapping="amp", weight=.3, startDistance=.25, fullDistance=.07, episodeCap=3.,
                              batchSize=512, updates=2, learningRate=.0003, gradientPenalty=0., axisSigma=.05))
        self.assertEqual(resolve(COMMON + ["--pose_prior", "off"], cfg)["mode"], "off")

    def test_invalid_prior_parameters_and_task(self):
        for invalid in (None, {"extra": True}, {"mode": "invalid"}, {"mapping": "invalid"}, {"weight": -1.},
                        {"startDistance": .1}, {"fullDistance": -.01}, {"batchSize": True}, {"updates": 0},
                        {"axisSigma": 0}, {"axisSigma": -0.2}, {"axisSigma": float("nan")},
                        {"learningRate": float("nan")}, {"episodeCap": 0}, {"gradientPenalty": float("inf")}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "posePrior"):
                config.pose_prior_config({"posePrior": invalid})
        with self.assertRaisesRegex(ValueError, "--stable_grip"):
            resolve(["--esra", "--pose_prior", "full"])

    def test_axis_yaml_cli_and_resume(self):
        cfg = config.load_cfg(SPEC)
        cfg["env"]["posePrior"] = {"mode": "axis", "axisSigma": .04}
        self.assertEqual(resolve(COMMON, cfg), dict(config.POSE_PRIOR_DEFAULTS, mode="axis", axisSigma=.04))
        args = launch("esra_axis", "--pose_prior_axis_sigma", ".06", "--pose_prior_start_distance", ".25")
        config.configure_teacher_experiment(cfg, args)
        expected = dict(config.POSE_PRIOR_DEFAULTS, mode="axis", axisSigma=.06, startDistance=.25)
        self.assertEqual(cfg["env"]["posePrior"], expected)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "saved.yaml"}))
            (run / "saved.yaml").write_text(yaml.safe_dump(cfg))
            checkpoint = ["--checkpoint", str(run / "checkpoints/agent_24.pt")]
            self.assertEqual(resolve(COMMON + checkpoint + ["--resume"]), expected)
            for flags in (["--pose_prior_axis_sigma", ".05"], ["--pose_prior", "axis_no_closing"]):
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    resolve(COMMON + checkpoint + ["--resume"] + flags)
            self.assertEqual(resolve(checkpoint, cfg, is_eval=True)["mode"], "off")

    def test_mapping_from_yaml_and_cli_on_original_presets(self):
        self.assertEqual(config.pose_prior_config({"posePrior": {"mode": "full"}})["mapping"], "amp")
        for group in ("esra_pose", "esra_pose_pos", "esra_pose_uncond", "esra_base", "esra_geo"):
            with self.subTest(group=group):
                cfg = config.load_cfg(SPEC)
                cfg["env"]["posePrior"]["mapping"] = "sigmoid"
                config.configure_teacher_experiment(cfg, launch(group))
                self.assertEqual(cfg["env"]["posePrior"]["mapping"], "sigmoid")
                config.configure_teacher_experiment(cfg, launch(group, "--pose_prior_mapping", "amp"))
                self.assertEqual(cfg["env"]["posePrior"]["mapping"], "amp")
        self.assertEqual(launch("esra_pose", "--pose_prior_mapping=sigmoid").pose_prior_mapping, "sigmoid")

    def test_resume_restores_settings_and_eval_disables_training_reward(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            checkpoint = ["--checkpoint", str(run / "checkpoints/agent_24.pt")]
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "saved.yaml"}))
            cfg = config.load_cfg(SPEC)
            original = resolve(COMMON + ["--pose_prior", "full", "--pose_prior_weight", ".25",
                                         "--pose_prior_mapping", "sigmoid"], cfg)
            (run / "saved.yaml").write_text(yaml.safe_dump(cfg))
            resume = COMMON + checkpoint + ["--resume"]
            self.assertEqual(resolve(resume), original)
            for cli in (["--pose_prior", "off"], ["--pose_prior_weight", ".5"], ["--pose_prior_mapping", "amp"]):
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    resolve(resume + cli)
            # Legacy AMP runs saved only the mode and hyperparameters.
            del cfg["env"]["posePrior"]["mapping"]
            del cfg["env"]["posePrior"]["axisSigma"]
            (run / "saved.yaml").write_text(yaml.safe_dump(cfg))
            self.assertEqual(resolve(resume)["mapping"], "amp")
            self.assertEqual(resolve(resume)["axisSigma"], .05)
            with self.assertRaisesRegex(ValueError, "pose_prior_mapping.*conflicts"):
                resolve(resume + ["--pose_prior_mapping", "sigmoid"])
            self.assertEqual(resolve(checkpoint, cfg, is_eval=True)["mode"], "off")
            cfg["env"].pop("posePrior")
            (run / "saved.yaml").write_text(yaml.safe_dump(cfg))
            self.assertEqual(resolve(resume)["mode"], "off")

    def test_v4_45_presets_change_only_the_prior(self):
        original = launch("esra")
        self.assertIsNone(original.pose_prior)
        names = {original.wandb_name}
        for group, mode in GROUPS.items():
            with self.subTest(group=group):
                args = launch(group)
                mapping = "sigmoid" if group.endswith("_sigmoid") else None
                self.assertEqual(vars(args), dict(vars(original), wandb_name=args.wandb_name, pose_prior=mode,
                                                  pose_prior_mapping=mapping))
                self.assertNotIn(args.wandb_name, names)
                names.add(args.wandb_name)
                self.assertTrue(args.wandb_name.endswith("_v4_current_time_stable_grip_level02_shapes45_s44"))
                cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
                config.apply_margin_config(cfg, args)
                self.assertTrue(config.apply_esra_config(cfg, args)["enabled"])
                hybrid = config.apply_hybrid_grasp_config(cfg, args)
                self.assertEqual((hybrid["enabled"], hybrid["speedMode"]), (False, "off"))
                env = cfg["env"]
                self.assertEqual(env["posePrior"], dict(config.POSE_PRIOR_DEFAULTS, mode=mode, mapping=mapping or "amp"))
                self.assertEqual(env["stableGrip"], dict(config.STABLE_GRIP_DEFAULTS, enabled=True))
                self.assertEqual(env["asset"]["shapeBank"], "data/asset/d1_shapes/inputs_v4_45.npz")
                self.assertEqual(len(env["asset"]["asset_multi"]), 45)
                self.assertEqual((args.seed, args.stop_after, args.object_name), (44, 30000, "all"))

    def test_same_run_and_bundled_skrl_for_eval_and_explicit_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Stop at the command boundary, before importing Isaac Gym.
            stub = Path(tmp) / "interpreter"
            stub.write_text('#!/bin/bash\nif [[ $1 == -c ]]; then exec "$TEST_PY" "$@"; fi\n'
                            'printf "%s\\n" "$PYTHONPATH" "$@"\n')
            stub.chmod(0o700)
            env = dict(os.environ, OBJECTS="shapes", SEED="44", RUN_NAME="", EXPERIMENT_DIR=tmp,
                       PYTHON_BIN=str(stub), TEST_PY=sys.executable, PYTHONPATH="/unrelated/checkout")
            def run(*flags):
                return subprocess.run(["bash", str(ROOT / "level02.sh"), "v4", *flags], env=env,
                                      capture_output=True, text=True, cwd="/tmp")

            expected = f"{ROOT}/../third_party/skrl:/unrelated/checkout"
            for group in GROUPS:
                out = run("eval", group)
                self.assertEqual(out.returncode, 0, out.stderr)
                self.assertIn(expected, out.stdout.splitlines())
                self.assertIn(str(Path(tmp) / launch(group).wandb_name), out.stdout.splitlines())
                self.assertNotIn("--pose_prior_mapping", out.stdout.splitlines())
            folder = Path(tmp) / launch("esra_pose").wandb_name
            (folder / "checkpoints").mkdir(parents=True)
            (folder / "teacher_run.json").write_text("{}")
            self.assertNotEqual(run("esra_pose", "--resume").returncode, 0)
            (folder / "checkpoints/agent_5000.pt").touch()
            self.assertNotEqual(run("esra_pose").returncode, 0)
            out = run("esra_pose", "--resume")
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("--resume", out.stdout.splitlines())
            self.assertIn(expected, out.stdout.splitlines())


if __name__ == "__main__":
    unittest.main()
