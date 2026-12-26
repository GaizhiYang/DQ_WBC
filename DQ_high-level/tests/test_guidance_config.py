"""Level02 Step V2 actor guidance presets, validation and resume compatibility."""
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


def resolve(group="esra_step_v2_four", *options):
    output = subprocess.check_output(
        ["bash", str(ROOT / "level02.sh"), "v4", group, "--dry-run", *options], text=True,
        env=dict(os.environ, OBJECTS="shapes28", SEED="44", RUN_NAME=""))
    args = config.get_params(shlex.split(output.split("train_multistate_DQ_teacher.py ", 1)[1]))
    cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
    config.apply_pose_prediction_config(cfg, args)
    config.apply_margin_config(cfg, args)
    config.apply_esra_config(cfg, args)
    config.apply_action_scaling_config(cfg, args)
    config.apply_hybrid_grasp_config(cfg, args)
    return args, cfg


class GuidanceConfigTests(unittest.TestCase):
    def test_ray_presets_reuse_original_recipes_and_separate_runs(self):
        for group in ("esra_joint", "esra_step_v2", "esra_step_v2_four", "esra_step_v2_geom",
                      "esra_step_v2_pos", "esra_step_v2_rot"):
            with self.subTest(group=group):
                original, baseline = resolve(group)
                args, cfg = resolve(group + "_ray")
                self.assertEqual(args.wandb_name, original.wandb_name.replace(group, group + "_ray", 1))
                prior = cfg["env"]["posePrior"]
                self.assertTrue(prior["jointApproach"] and prior["rayApproach"])
                self.assertEqual((prior["rayBeta"], prior["guidanceWeight"], prior["guidanceMargin"]),
                                 (1., .3, .1))
                self.assertEqual(cfg["reward"]["scales"]["approaching"], .5)
                self.assertTrue(cfg["env"]["stableGrip"]["enabled"])
                self.assertEqual(len(cfg["env"]["asset"]["asset_multi"]), 28)
                self.assertEqual((args.seed, args.motion_level), (44, "Level02"))
                prior["rayApproach"] = False
                self.assertEqual(cfg, baseline)

    def test_ray_overrides(self):
        _, cfg = resolve("esra_joint_ray", "--ray_beta", "0")
        prior = cfg["env"]["posePrior"]
        self.assertEqual((prior["mode"], prior["rayApproach"], prior["rayBeta"]), ("off", True, 0.))
        self.assertFalse(config.pose_prior_config(cfg["env"], {"jointApproach": False})["rayApproach"])
        self.assertEqual(resolve("esra_step_v2_four_ray", "--no_ray_approach")[1],
                         resolve("esra_step_v2_four")[1])
        for key, value in (("rayBeta", True), ("rayBeta", -1.), ("rayBeta", float("inf")),
                           ("rayBeta", float("nan")), ("rayApproach", 1)):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                config.pose_prior_config(cfg["env"], {key: value})
        with self.assertRaisesRegex(ValueError, "ray_approach.*joint_approach"):
            resolve("esra_base", "--ray_approach")

    def test_groups_only_change_actor_guidance(self):
        args, baseline = resolve("esra_step_v2")
        env = baseline["env"]
        self.assertEqual(env["posePrior"]["guidance"], "off")
        self.assertTrue(env["posePrior"]["guardedStep"])
        self.assertEqual(env["asset"]["shapeBank"], "data/asset/d1_shapes/inputs_v4_45.npz")
        self.assertEqual(len(env["asset"]["asset_multi"]), 28)
        self.assertEqual(env["graspAblation"], "aligned_t")
        self.assertEqual(env["hybridGrasp"]["speedMode"], "off")
        self.assertTrue(env["stableGrip"]["enabled"])
        self.assertEqual(args.seed, 44)
        for suffix, mode in (("four", "four"), ("geom", "geometry"), ("pos", "position"), ("rot", "rotation")):
            group = "esra_step_v2_" + suffix
            with self.subTest(group=group):
                opts, cfg = resolve(group)
                self.assertEqual(opts.wandb_name, args.wandb_name.replace("esra_step_v2", group))
                self.assertEqual(cfg["env"]["posePrior"]["guidance"], mode)
                cfg["env"]["posePrior"]["guidance"] = "off"
                self.assertEqual(cfg, baseline)

    def test_validation_and_disable(self):
        _, cfg = resolve()
        env = cfg["env"]
        for key, value in (("guidance", "unknown"), ("guidanceWeight", -1), ("guidanceBackoff", .21),
                           ("guidanceTurnDeg", 0), ("guidanceMinDeg", 180), ("guidanceEnd", 1.),
                           ("guidanceStart", float("inf")), ("guidanceMargin", float("nan")),
                           ("useBackoff", False), ("jointApproach", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                config.pose_prior_config(env, {key: value})
        for opts in (("--action_scaling", "legacy"), ("--no_guarded_step",),
                     ("--grasp_ablation", "nearest"), ("--hybrid_grasp", "wide")):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                resolve("esra_step_v2_four", *opts)
        self.assertEqual(config.pose_prior_config(env, {"guardedStep": False})["guidance"], "off")
        self.assertEqual(config.pose_prior_config(env, {"mode": "off"})["guidance"], "off")
        self.assertEqual(resolve("esra_step_v2_four", "--pose_guidance", "off")[1],
                         resolve("esra_step_v2")[1])

    def test_saved_settings_and_eval(self):
        args, cfg = resolve("esra_step_v2_four_ray", "--ray_beta", ".6", "--pose_guidance_weight", ".07",
                            "--pose_guidance_start", ".9", "--pose_guidance_turn_deg", "8")
        prior = cfg["env"]["posePrior"]
        self.assertEqual((prior["rayApproach"], prior["rayBeta"]), (True, .6))
        self.assertEqual((prior["guidanceWeight"], prior["guidanceStart"], prior["guidanceTurnDeg"]),
                         (.07, .9, 8.))
        for key, flag in config.POSE_PRIOR_ARGS.items():
            setattr(args, flag, prior[key])
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "run.yaml", "arguments": vars(args)}))
            (run / "run.yaml").write_text(yaml.safe_dump(cfg))
            checkpoint = ["--checkpoint", str(run / "checkpoints/agent_24.pt")]
            resumed = resolve("esra_step_v2_four", "--resume", *checkpoint)[1]
            self.assertEqual(resumed["env"]["posePrior"], prior)
            for option in (("--no_ray_approach",), ("--ray_beta", ".5")):
                with self.assertRaisesRegex(ValueError, "ray_.*conflicts"):
                    resolve("esra_step_v2_four_ray", "--resume", *checkpoint, *option)
            with self.assertRaisesRegex(ValueError, "pose_guidance.*conflicts"):
                resolve("esra_step_v2_geom", "--resume", *checkpoint)
            config.configure_teacher_experiment(cfg, config.get_params(checkpoint), is_eval=True)
            self.assertEqual(cfg["env"]["posePrior"], config.POSE_PRIOR_DEFAULTS)
            (run / "run.yaml").unlink()
            self.assertEqual(resolve("esra_step_v2_four", "--resume", *checkpoint)[1]["env"]["posePrior"], prior)

    def test_legacy_yaml(self):
        _, cfg = resolve("esra_step_v2")
        prior = cfg["env"]["posePrior"]
        legacy = {k: v for k, v in prior.items() if not k.startswith("guidance")}
        self.assertEqual(config.pose_prior_config({"posePrior": legacy}), prior)
        _, old = resolve("esra_step_v2_four", "--pose_guidance_weight", ".1")
        saved = old["env"]["posePrior"]
        del saved["rayApproach"], saved["rayBeta"]
        legacy = config.pose_prior_config(old["env"])
        self.assertFalse(legacy["rayApproach"])
        self.assertEqual(legacy["guidanceWeight"], .1)
