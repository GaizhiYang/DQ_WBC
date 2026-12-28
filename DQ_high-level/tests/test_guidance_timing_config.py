"""CPU configuration checks for optional Four V2 wrist timing."""
from pathlib import Path
import unittest

import yaml

from utils import config


SPEC = Path(__file__).resolve().parents[1] / "data/cfg/DQ_teacher_d1_piper_shapes28.yaml"
FOUR2 = [
    "--motion_level", "Level02", "--esra", "--stable_grip", "--grasp_ablation", "aligned_t",
    "--pose_prior", "full", "--pose_prior_reward_mode", "stepwise", "--guarded_step",
    "--joint_approach", "--ray_approach", "--ray_version", "v2",
    "--pose_guidance", "four", "--pose_guidance_version", "v2",
]


class GuidanceTimingConfigTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config.load_cfg(SPEC)
        config.configure_teacher_experiment(self.cfg, config.get_params(FOUR2))
        self.prior = self.cfg["env"]["posePrior"]

    def test_off_by_default_and_legacy_yaml(self):
        self.assertEqual(config.load_cfg(SPEC)["env"]["posePrior"]["guidanceTiming"], "off")
        self.assertEqual(self.prior["guidanceTiming"], "off")
        for value in ({}, yaml.safe_load("guidanceTiming: off")):
            prior = dict(self.prior)
            prior.pop("guidanceTiming")
            prior.update(value)
            self.assertEqual(config.pose_prior_config({"posePrior": prior}), self.prior)

    def test_cli_modes_override_yaml_without_changing_other_settings(self):
        for timing in ("off", "adaptive", "selected", "always"):
            with self.subTest(timing=timing):
                cfg = config.load_cfg(SPEC)
                cfg["env"]["posePrior"]["guidanceTiming"] = "selected"
                args = config.get_params(FOUR2 + ["--pose_guidance_timing", timing])
                config.configure_teacher_experiment(cfg, args)
                self.assertEqual(cfg["env"]["posePrior"], dict(self.prior, guidanceTiming=timing))

    def test_wrist_guidance_requires_four_v2_and_ray_v2(self):
        for mode in ("four", "geometry", "rotation"):
            prior = dict(self.prior, guidance=mode, guidanceTiming="adaptive")
            self.assertEqual(config.pose_prior_config({"posePrior": prior}), prior)
        for change in ({"guidance": "off"}, {"guidance": "position"}, {"rayApproach": False},
                       {"rayVersion": "v1"}, {"guidanceVersion": "v1"}, {"guidanceVersion": "v3"}):
            prior = dict(self.prior, guidanceTiming="adaptive", **change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "pose_guidance_timing"):
                config.pose_prior_config({"posePrior": prior})
        for value in ("never", True, 0, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "guidanceTiming"):
                config.pose_prior_config(self.cfg["env"], {"guidanceTiming": value})

    def test_disable_and_eval_clear_saved_timing(self):
        self.prior["guidanceTiming"] = "always"
        for override in ({"guidance": "off"}, {"guardedStep": False}, {"mode": "off"}):
            cfg = config.pose_prior_config(self.cfg["env"], override)
            self.assertEqual((cfg["guidance"], cfg["guidanceTiming"]), ("off", "off"))
        config.apply_pose_prior_config(self.cfg, config.get_params([]), is_eval=True)
        self.assertEqual(self.cfg["env"]["posePrior"], config.POSE_PRIOR_DEFAULTS)

    def test_resume_from_yaml_or_metadata_with_and_without_timing(self):
        for timing in ("selected", None):
            prior = dict(self.prior, guidanceTiming=timing)
            if timing is None:
                del prior["guidanceTiming"]
            metadata = {config.POSE_PRIOR_ARGS[key]: value for key, value in prior.items()}
            for saved in ((metadata, {}, {}), ({}, {"posePrior": prior}, {})):
                with self.subTest(timing=timing, yaml=bool(saved[1])):
                    config.apply_pose_prior_config(self.cfg, config.get_params(["--resume"]), saved)
                    restored = self.cfg["env"]["posePrior"]
                    self.assertEqual(restored, dict(self.prior, guidanceTiming=timing or "off"))
                    conflict = config.get_params(["--resume", "--pose_guidance_timing", "adaptive"])
                    with self.assertRaisesRegex(ValueError, "pose_guidance_timing conflicts"):
                        config.apply_pose_prior_config(self.cfg, conflict, saved)
