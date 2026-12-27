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
                self.assertEqual(prior["rayVersion"], "v1")
                self.assertEqual((prior["rayBeta"], prior["guidanceWeight"], prior["guidanceMargin"]),
                                 (1., .3, .1))
                self.assertEqual(cfg["reward"]["scales"]["approaching"], .5)
                self.assertTrue(cfg["env"]["stableGrip"]["enabled"])
                self.assertEqual(len(cfg["env"]["asset"]["asset_multi"]), 28)
                self.assertEqual((args.seed, args.motion_level), (44, "Level02"))
                prior["rayApproach"] = False
                self.assertEqual(cfg, baseline)

    def test_ray_v2_preset_changes_only_score_and_run_name(self):
        for group in ("esra_step_v2_four_ray", "esra_joint_ray", "esra_step_v2_ray"):
            with self.subTest(group=group):
                old_args, old_cfg = resolve(group)
                args, cfg = resolve(group + "2")
                self.assertEqual(args.wandb_name, old_args.wandb_name.replace(group, group + "2", 1))
                self.assertEqual((args, cfg), resolve(group, "--ray_version", "v2"))
                self.assertEqual(args.ray_version, "v2")
                old_cfg["env"]["posePrior"]["rayVersion"] = "v2"
                self.assertEqual(cfg, old_cfg)
        args, cfg = resolve("esra_step_v2_four_ray2")
        self.assertEqual((args, cfg), resolve("esra_step_v2_four_ray", "--ray_version=v2"))
        prior = cfg["env"]["posePrior"]
        self.assertEqual((prior["mode"], prior["rewardMode"], prior["guidance"]), ("full", "stepwise", "four"))
        self.assertEqual((prior["guidanceWeight"], prior["guidanceMargin"]), (.3, .1))

    def test_ray_version_does_not_enable_ray(self):
        for group in ("esra_joint", "esra_step_v2"):
            _, cfg = resolve(group, "--ray_version", "v2")
            self.assertFalse(cfg["env"]["posePrior"]["rayApproach"])
        self.assertFalse(resolve("esra_joint_ray2", "--no_ray_approach")[1]["env"]["posePrior"]["rayApproach"])
        for value in ("v3", 2, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "rayVersion"):
                config.pose_prior_config({"posePrior": {"rayVersion": value}})

    def test_guidance_v2_groups_reuse_ray_v2_and_separate_runs(self):
        for suffix, mode in (("four", "four"), ("geom", "geometry"), ("pos", "position"), ("rot", "rotation")):
            with self.subTest(mode=mode):
                group = "esra_step_v2_" + suffix
                legacy, baseline = resolve(group + "_ray2")
                args, cfg = resolve(group + "2_ray2")
                self.assertEqual(args.wandb_name, legacy.wandb_name.replace(group, group + "2", 1))
                self.assertEqual((args, cfg), resolve(group + "_ray2", "--pose_guidance_version", "v2"))
                self.assertEqual((args, cfg), resolve(group + "_ray", "--ray_version=v2",
                                                      "--pose_guidance_version=v2"))
                self.assertEqual((args, cfg), resolve("esra_step_v2_ray2", "--pose_guidance", mode,
                                                      "--pose_guidance_version", "v2"))
                prior = cfg["env"]["posePrior"]
                self.assertEqual((prior["guidance"], prior["guidanceVersion"]), (mode, "v2"))
                self.assertEqual((prior["rayApproach"], prior["rayVersion"]), (True, "v2"))
                self.assertEqual(baseline["env"]["posePrior"]["guidanceVersion"], "v1")
                baseline["env"]["posePrior"]["guidanceVersion"] = "v2"
                self.assertEqual(cfg, baseline)

    def test_guidance_v3_presets_only_change_actor_guidance(self):
        legacy, baseline = resolve("esra_step_v2_four2_ray2")
        for tag, mode, version in (("four3", "four", "v3"), ("geom3", "geometry", "v3"),
                                   ("pos3", "position", "v3"), ("rot3", "rotation", "v3"),
                                   ("four3_static", "four", "v3_static"), ("four3_gated", "four", "v3_gated"),
                                   ("four3_wrist", "four", "v3_wrist")):
            with self.subTest(tag=tag):
                args, cfg = resolve(f"esra_step_v2_{tag}_ray2")
                self.assertEqual(args.wandb_name, legacy.wandb_name.replace("four2", tag, 1))
                self.assertEqual((args.pose_guidance, args.pose_guidance_version), (mode, version))
                self.assertEqual((args, cfg), resolve("esra_step_v2_ray2", "--pose_guidance", mode,
                                                      "--pose_guidance_version", version))
                self.assertEqual((args, cfg), resolve("esra_step_v2_four2_ray2", f"--pose_guidance={mode}",
                                                      f"--pose_guidance_version={version}"))
                prior = cfg["env"]["posePrior"]
                self.assertEqual((prior["guidance"], prior["guidanceVersion"]), (mode, version))
                prior.update(guidance="four", guidanceVersion="v2")
                self.assertEqual(cfg, baseline)

    def test_later_guidance_requires_active_guidance_and_ray_v2(self):
        for version in ("v2", "v3", "v3_static", "v3_gated", "v3_wrist"):
            for group in ("esra_step_v2_four", "esra_step_v2_four_ray", "esra_step_v2_ray2"):
                with self.subTest(version=version, group=group):
                    with self.assertRaisesRegex(ValueError, f"pose_guidance_version {version} requires"):
                        resolve(group, "--pose_guidance_version", version)
        with self.assertRaisesRegex(ValueError, "requires --ray_approach"):
            resolve("esra_step_v2_four2_ray2", "--no_ray_approach")
        with self.assertRaisesRegex(ValueError, "requires --pose_guidance"):
            resolve("esra_step_v2_four2_ray2", "--pose_guidance", "off")
        for version in ("v4", "v3_typo", 2, None):
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "guidanceVersion"):
                config.pose_prior_config({"posePrior": {"guidanceVersion": version}})

    def test_guidance_v3_resume_restores_variant_and_rejects_switches(self):
        args, cfg = resolve("esra_step_v2_four3_static_ray2")
        prior = cfg["env"]["posePrior"]
        for key, flag in config.POSE_PRIOR_ARGS.items():
            setattr(args, flag, prior[key])
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            checkpoint = ["--resume", "--checkpoint", str(run / "checkpoints/agent_24.pt")]
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "run.yaml", "arguments": vars(args)}))
            (run / "run.yaml").write_text(yaml.safe_dump(cfg))
            self.assertEqual(resolve("esra_step_v2_four3_static_ray2", *checkpoint)[1]["env"]["posePrior"], prior)
            for tag in ("four2", "four3", "four3_gated"):
                with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, "pose_guidance_version.*conflicts"):
                    resolve(f"esra_step_v2_{tag}_ray2", *checkpoint)
            (run / "run.yaml").unlink()
            self.assertEqual(resolve("esra_step_v2_four_ray2", *checkpoint)[1]["env"]["posePrior"], prior)

    def test_guidance_v2_resume_and_legacy_four(self):
        args, cfg = resolve("esra_step_v2_four2_ray2")
        prior = cfg["env"]["posePrior"]
        for key, flag in config.POSE_PRIOR_ARGS.items():
            setattr(args, flag, prior[key])
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            metadata, saved = run / "teacher_run.json", run / "run.yaml"
            checkpoint = ["--resume", "--checkpoint", str(run / "checkpoints/agent_24.pt")]
            metadata.write_text(json.dumps({"config_file": saved.name, "arguments": vars(args)}))
            saved.write_text(yaml.safe_dump(cfg))
            self.assertEqual(resolve("esra_step_v2_four2_ray2", *checkpoint)[1]["env"]["posePrior"], prior)
            with self.assertRaisesRegex(ValueError, "pose_guidance_version.*conflicts"):
                resolve("esra_step_v2_four_ray2", "--pose_guidance_version", "v1", *checkpoint)
            saved.unlink()
            self.assertEqual(resolve("esra_step_v2_four_ray2", *checkpoint)[1]["env"]["posePrior"], prior)
            del prior["guidanceVersion"], args.pose_guidance_version
            metadata.write_text(json.dumps({"config_file": saved.name, "arguments": vars(args)}))
            saved.write_text(yaml.safe_dump(cfg))
            old = resolve("esra_step_v2_four_ray2", *checkpoint)[1]["env"]["posePrior"]
            self.assertEqual(old, dict(prior, guidanceVersion="v1"))
            with self.assertRaisesRegex(ValueError, "pose_guidance_version.*conflicts"):
                resolve("esra_step_v2_four2_ray2", *checkpoint)

    def test_ray_v2_resume_and_pre_version_checkpoint(self):
        args, cfg = resolve("esra_joint_ray2")
        prior = cfg["env"]["posePrior"]
        for key, flag in config.POSE_PRIOR_ARGS.items():
            setattr(args, flag, prior[key])
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            metadata = run / "teacher_run.json"
            saved = run / "run.yaml"
            checkpoint = ["--resume", "--checkpoint", str(run / "checkpoints/agent_24.pt")]
            metadata.write_text(json.dumps({"config_file": saved.name, "arguments": vars(args)}))
            saved.write_text(yaml.safe_dump(cfg))
            self.assertEqual(resolve("esra_joint_ray2", *checkpoint)[1]["env"]["posePrior"], prior)
            with self.assertRaisesRegex(ValueError, "ray_version.*conflicts"):
                resolve("esra_joint_ray", "--ray_version", "v1", *checkpoint)
            saved.unlink()
            self.assertEqual(resolve("esra_joint", *checkpoint)[1]["env"]["posePrior"], prior)
            del prior["rayVersion"], args.ray_version
            metadata.write_text(json.dumps({"config_file": saved.name, "arguments": vars(args)}))
            saved.write_text(yaml.safe_dump(cfg))
            old = resolve("esra_joint_ray", *checkpoint)[1]["env"]["posePrior"]
            self.assertEqual(old, dict(prior, rayVersion="v1"))
            with self.assertRaisesRegex(ValueError, "ray_version.*conflicts"):
                resolve("esra_joint_ray2", *checkpoint)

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
