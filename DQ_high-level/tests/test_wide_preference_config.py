"""CPU checks of D1 arm rewards, Wide execution feedback, swing limits and saved runs."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

import yaml

from utils import config


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "data/cfg/DQ_teacher_d1_piper_shapes.yaml"
VARIANTS = {
    "wide_v4": (None, None, None),
    "wide_v3_xdown": (None, None, None),
    "wide_limit_v4": (.1, 10., None),
    "wide_limit_v3_xdown": (.1, 10., None),
    "wide_local_v4": (None, None, 15.),
}


def recipe():
    cfg = config.load_cfg(SPEC)
    cfg["env"]["actionScaling"] = "normalized"
    cfg["env"]["esra"]["enabled"] = True
    return cfg


def flags(key):
    out = subprocess.check_output(["bash", str(ROOT / "level02.sh"), key, "--dry-run"],
                                  cwd="/tmp", env=dict(os.environ, OBJECTS="shapes", SEED="44"), text=True)
    line = next(line for line in out.splitlines() if "train_multistate_DQ_teacher.py" in line)
    return config.get_params(shlex.split(line.split("train_multistate_DQ_teacher.py", 1)[1]))


class WideLimitConfigTests(unittest.TestCase):
    def test_speed_mode_default_yaml_and_cli(self):
        cfg = recipe()
        wide = config.get_params(["--hybrid_grasp", "wide"])
        self.assertIsNone(wide.hybrid_speed_mode)
        self.assertEqual(config.apply_hybrid_grasp_config(cfg, wide)["speedMode"], "off")
        cfg["env"]["hybridGrasp"]["speedMode"] = "independent"
        self.assertEqual(config.apply_hybrid_grasp_config(cfg, wide)["speedMode"], "independent")
        for head in ("single", "dual"):
            for mode in ("independent", "shared", "position", "rotation", "off"):
                with self.subTest(head=head, mode=mode):
                    args = config.get_params(["--hybrid_grasp", "wide", "--hybrid_action_head", head,
                                              "--hybrid_speed_mode", mode, "--execution_feedback", "both"])
                    expected = dict(config.HYBRID_GRASP_WIDE, actionHead=head, speedMode=mode,
                                    executionFeedback="both")
                    self.assertEqual(config.apply_hybrid_grasp_config(cfg, args), expected)
                    self.assertEqual(config.apply_hybrid_grasp_config(cfg, config.get_params([])), expected)
        cfg["env"]["hybridGrasp"]["speedMode"] = yaml.safe_load("off")
        self.assertEqual(config.apply_hybrid_grasp_config(cfg, wide)["speedMode"], "off")
        for invalid in (True, "unknown"):
            cfg["env"]["hybridGrasp"]["speedMode"] = invalid
            with self.assertRaisesRegex(ValueError, "speedMode"):
                config.apply_hybrid_grasp_config(cfg, wide)
        with self.assertRaisesRegex(ValueError, "--hybrid_speed_mode requires hybrid"):
            config.apply_hybrid_grasp_config(recipe(), config.get_params(["--hybrid_speed_mode", "shared"]))

    def test_speed_mode_restores_on_eval_and_resume_and_rejects_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ckpt = ["--checkpoint", str(run / "checkpoints/agent_30000.pt")]
            # Saved YAML, saved argument fallback, missing legacy option and unquoted YAML off.
            for mode, arg_mode in (("independent", None), ("shared", None), ("position", None),
                                   (None, "rotation"), (None, None), (False, None)):
                saved = dict(config.HYBRID_GRASP_WIDE, actionHead="single", executionFeedback="both")
                if mode is None:
                    del saved["speedMode"]
                else:
                    saved["speedMode"] = mode
                metadata = {"config_file": "saved.yaml", "arguments": {"hybrid_speed_mode": arg_mode}}
                (run / "teacher_run.json").write_text(json.dumps(metadata))
                (run / "saved.yaml").write_text(yaml.safe_dump(
                    {"env": {"compactTeacherObs": True, "hybridGrasp": saved}}))
                expected = mode or arg_mode or "off"
                conflict = "position" if expected == "shared" else "shared"
                for is_eval in (True, False):
                    with self.subTest(mode=mode, arg_mode=arg_mode, is_eval=is_eval):
                        argv = ckpt + ([] if is_eval else ["--resume", "--hybrid_grasp", "wide"])
                        for explicit in ([], ["--hybrid_speed_mode", expected]):
                            cfg = recipe()
                            cfg["env"]["hybridGrasp"]["speedMode"] = conflict
                            args = config.get_params(argv + explicit)
                            config.configure_teacher_experiment(cfg, args, is_eval=is_eval)
                            self.assertEqual(config.apply_hybrid_grasp_config(cfg, args),
                                             dict(saved, speedMode=expected))
                        args = config.get_params(argv + ["--hybrid_speed_mode", conflict])
                        with self.assertRaisesRegex(ValueError, "--hybrid_speed_mode conflicts"):
                            config.configure_teacher_experiment(recipe(), args, is_eval=is_eval)

    def test_action_head_defaults_yaml_and_cli(self):
        cfg = recipe()
        args = config.get_params(["--hybrid_grasp", "wide"])
        self.assertIsNone(args.hybrid_action_head)
        self.assertEqual(config.apply_hybrid_grasp_config(cfg, args)["actionHead"], "dual")
        cfg["env"]["hybridGrasp"]["actionHead"] = "single"
        self.assertEqual(config.apply_hybrid_grasp_config(cfg, args)["actionHead"], "single")
        dual = config.get_params(["--hybrid_action_head", "dual"])
        self.assertEqual(config.apply_hybrid_grasp_config(cfg, dual)["actionHead"], "dual")
        cfg["env"]["hybridGrasp"]["actionHead"] = "bad"
        with self.assertRaisesRegex(ValueError, "actionHead"):
            config.apply_hybrid_grasp_config(cfg, args)
        with self.assertRaisesRegex(ValueError, "--hybrid_action_head single requires hybrid"):
            config.apply_hybrid_grasp_config(recipe(), config.get_params(["--hybrid_action_head", "single"]))

    def test_action_head_restored_from_checkpoint_or_defaults_to_dual(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ckpt = ["--checkpoint", str(run / "checkpoints/agent_25000.pt")]
            for head in (None, "dual", "single"):
                saved = dict(config.HYBRID_GRASP_WIDE, executionFeedback="both")
                if head is None:
                    del saved["actionHead"]
                else:
                    saved["actionHead"] = head
                (run / "teacher_run.json").write_text(json.dumps({"config_file": "saved.yaml"}))
                (run / "saved.yaml").write_text(yaml.safe_dump(
                    {"env": {"compactTeacherObs": True, "hybridGrasp": saved}}))
                for is_eval in (False, True):
                    with self.subTest(head=head, is_eval=is_eval):
                        argv = ckpt + ([] if is_eval else ["--resume", "--hybrid_grasp", "wide"])
                        cfg = recipe()
                        conflict = "dual" if head == "single" else "single"
                        cfg["env"]["hybridGrasp"] = dict(config.HYBRID_GRASP_WIDE, actionHead=conflict)
                        args = config.get_params(argv)
                        config.configure_teacher_experiment(cfg, args, is_eval=is_eval)
                        settings = config.apply_hybrid_grasp_config(cfg, args)
                        self.assertEqual(settings, dict(saved, actionHead=head or "dual"))
                        args = config.get_params(argv + ["--hybrid_action_head", conflict])
                        with self.assertRaisesRegex(ValueError, "--hybrid_action_head conflicts"):
                            config.configure_teacher_experiment(recipe(), args, is_eval=is_eval)

    def test_execution_feedback_modes_and_yaml_override(self):
        cfg = recipe()
        args = config.get_params(["--hybrid_grasp", "wide"])
        self.assertIsNone(args.execution_feedback)
        self.assertEqual(config.apply_hybrid_grasp_config(cfg, args)["executionFeedback"], "off")
        for mode in ("rotation", "j5", "both", "off"):
            with self.subTest(mode=mode):
                args = config.get_params(["--hybrid_grasp", "wide", "--execution_feedback", mode])
                expected = dict(config.HYBRID_GRASP_WIDE, executionFeedback=mode)
                self.assertEqual(config.apply_hybrid_grasp_config(cfg, args), expected)
                self.assertEqual(config.apply_hybrid_grasp_config(cfg, config.get_params([])), expected)
        cfg["env"]["hybridGrasp"]["executionFeedback"] = yaml.safe_load("off")
        self.assertEqual(config.apply_hybrid_grasp_config(cfg, config.get_params([]))["executionFeedback"], "off")
        cfg["env"]["hybridGrasp"]["executionFeedback"] = "bad"
        with self.assertRaisesRegex(ValueError, "executionFeedback"):
            config.apply_hybrid_grasp_config(cfg, config.get_params([]))

    def test_execution_feedback_needs_hybrid_d1(self):
        args = config.get_params(["--execution_feedback", "both"])
        with self.assertRaisesRegex(ValueError, "--execution_feedback requires hybrid"):
            config.apply_hybrid_grasp_config(recipe(), args)
        cfg = recipe()
        cfg["env"]["robotProfile"] = "b1z1"
        args.hybrid_grasp = "wide"
        with self.assertRaisesRegex(ValueError, "d1_piper_l"):
            config.apply_hybrid_grasp_config(cfg, args)

    def test_execution_feedback_restores_checkpoint_and_legacy_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ckpt = ["--checkpoint", str(run / "checkpoints/agent_25000.pt")]
            for mode in (None, "rotation", "j5", "both"):
                saved = dict(config.HYBRID_GRASP_WIDE)
                if mode is None:
                    del saved["executionFeedback"]  # archived Wide without a feedback setting
                else:
                    saved["executionFeedback"] = mode
                (run / "teacher_run.json").write_text(json.dumps({"config_file": "saved.yaml"}))
                (run / "saved.yaml").write_text(yaml.safe_dump(
                    {"env": {"compactTeacherObs": True, "hybridGrasp": saved}}))
                for is_eval in (False, True):
                    with self.subTest(mode=mode, is_eval=is_eval):
                        argv = ckpt + ([] if is_eval else ["--resume", "--hybrid_grasp", "wide"])
                        cfg = recipe()
                        cfg["env"]["hybridGrasp"] = dict(config.HYBRID_GRASP_WIDE, executionFeedback="both")
                        args = config.get_params(argv)
                        config.configure_teacher_experiment(cfg, args, is_eval=is_eval)
                        settings = config.apply_hybrid_grasp_config(cfg, args)
                        self.assertEqual(settings["executionFeedback"], mode or "off")
                        conflict = "off" if mode else "both"
                        args = config.get_params(argv + ["--execution_feedback", conflict])
                        with self.assertRaisesRegex(ValueError, "--execution_feedback conflicts"):
                            config.configure_teacher_experiment(recipe(), args, is_eval=is_eval)

    def test_reward_is_optional_and_independent_of_hybrid_grasp(self):
        cfg = recipe()
        cfg["env"]["esra"]["enabled"] = False
        self.assertEqual(config.configure_teacher_experiment(cfg, config.get_params([]))["reward"],
                         recipe()["reward"])
        args = config.get_params(["--arm_limit_penalty", ".1"])
        config.configure_teacher_experiment(cfg, args)
        self.assertFalse(config.apply_hybrid_grasp_config(cfg, args)["enabled"])
        self.assertEqual(cfg["reward"]["scales"]["arm_limit"], -.1)
        self.assertEqual(cfg["reward"]["armLimitStartDeg"], 10.)
        config.configure_teacher_experiment(cfg, config.get_params(["--arm_limit_penalty", "0"]))
        self.assertEqual(cfg["reward"]["scales"]["arm_limit"], 0.)
        cfg = config.configure_teacher_experiment(recipe(), config.get_params(["--arm_limit_start_deg", "8"]))
        self.assertEqual(cfg["reward"]["armLimitStartDeg"], 8.)
        self.assertNotIn("arm_limit", cfg["reward"]["scales"])

    def test_wheel_table_reward_uses_level02_and_cli_precedence(self):
        level = ["--motion_level", "Level02"]
        cfg = config.configure_teacher_experiment(recipe(), config.get_params(level))
        self.assertNotIn("wheel_table", cfg["reward"]["scales"])
        cfg["reward"]["scales"]["wheel_table"] = -.3
        config.configure_teacher_experiment(cfg, config.get_params([]))
        self.assertEqual(cfg["reward"]["scales"]["wheel_table"], -.3)
        for magnitude in (.15, 0.):
            args = config.get_params(["--wheel_table_penalty", str(magnitude)])
            config.configure_teacher_experiment(cfg, args)
            self.assertEqual(cfg["reward"]["scales"]["wheel_table"], -magnitude)
        for extra in (["--motion_level", "Level03"], [*level, "--robot_profile", "b1z1"]):
            args = config.get_params(extra + ["--wheel_table_penalty", ".2"])
            with self.assertRaisesRegex(ValueError, "d1_piper_l.*Level02"):
                config.configure_teacher_experiment(recipe(), args)
        for invalid in (True, .1, float("-inf"), float("nan")):
            cfg = recipe()
            cfg["reward"]["scales"]["wheel_table"] = invalid
            with self.assertRaisesRegex(ValueError, "reward.scales.wheel_table"):
                config.configure_teacher_experiment(cfg, config.get_params(level))

    def test_wheel_table_checkpoint_and_legacy_restoration(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ckpt = ["--checkpoint", str(run / "checkpoints/agent_25000.pt")]
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "saved.yaml"}))
            for enabled in (False, True):
                saved = {"env": {"D1_bench_task_level": "Level02", "compactTeacherObs": True}}
                if enabled:
                    saved["reward"] = {"scales": {"wheel_table": -.2}}
                (run / "saved.yaml").write_text(yaml.safe_dump(saved))
                for is_eval in (False, True):
                    with self.subTest(enabled=enabled, is_eval=is_eval):
                        argv = ckpt + ([] if is_eval else ["--resume"])
                        cfg = recipe()
                        cfg["reward"]["scales"]["wheel_table"] = -.8
                        config.configure_teacher_experiment(cfg, config.get_params(argv), is_eval=is_eval)
                        self.assertEqual(cfg["reward"]["scales"].get("wheel_table"), -.2 if enabled else None)
                        if enabled:
                            self.assertEqual(cfg["env"]["D1_bench_task_level"], "Level02")
                        override = config.get_params(argv + ["--wheel_table_penalty", ".3"])
                        with self.assertRaisesRegex(ValueError, "--wheel_table_penalty conflicts"):
                            config.configure_teacher_experiment(recipe(), override, is_eval=is_eval)
                cross_level = config.get_params(ckpt + ["--motion_level", "Level03"])
                cfg = config.configure_teacher_experiment(recipe(), cross_level, is_eval=True)
                self.assertNotIn("wheel_table", cfg["reward"]["scales"])
                self.assertEqual(cfg["env"]["D1_bench_task_level"], "Level03")
                fresh = config.get_params(ckpt + ["--motion_level", "Level02", "--wheel_table_penalty", ".3"])
                cfg = config.configure_teacher_experiment(recipe(), fresh)
                self.assertEqual(cfg["reward"]["scales"]["wheel_table"], -.3)

    def test_prediction_switch_is_independent_and_restored_only_on_level02(self):
        level = ["--motion_level", "Level02"]
        def resolve(flags, evaluation=False):
            return config.configure_teacher_experiment(recipe(), config.get_params(flags), is_eval=evaluation)

        base = resolve(level)
        on = resolve(level + ["--wheel_prediction"])
        self.assertEqual(on["env"], base["env"])
        self.assertFalse(base["reward"]["scales"].get("wheel_prediction"))
        self.assertEqual(on["reward"]["scales"], dict(base["reward"]["scales"], wheel_prediction=-.1))
        off = resolve(level + ["--wheel_table_penalty", ".05", "--no_wheel_prediction"])
        self.assertEqual(off["reward"]["scales"]["wheel_table"], -.05)
        self.assertEqual(off["reward"]["scales"]["wheel_prediction"], 0.)
        for flags in (["--motion_level", "Level01"], [*level, "--robot_profile", "b1z1"]):
            with self.assertRaisesRegex(ValueError, "d1_piper_l.*Level02"):
                resolve(flags + ["--wheel_prediction"])
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            ckpt = ["--checkpoint", str(run / "checkpoints/agent_24.pt")]
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "saved.yaml"}))
            on["env"]["baseCommandVelocityLimit"] = .6
            on["env"]["level02Conveyor"]["width"] = .30
            # Simulate a run saved before the belt-relative base yaw was introduced.
            on["env"]["level02Conveyor"].pop("robotYawTowardMotionDeg")
            (run / "saved.yaml").write_text(yaml.safe_dump(on))
            for evaluation in (True, False):
                args = ckpt if evaluation else ckpt + ["--resume"]
                loaded = resolve(args, evaluation)
                self.assertEqual(loaded["reward"]["scales"]["wheel_prediction"], -.1)
                self.assertEqual(loaded["env"]["baseCommandVelocityLimit"], .6)
                self.assertEqual(loaded["env"]["level02Conveyor"]["width"], .30)
                self.assertNotIn("robotYawTowardMotionDeg", loaded["env"]["level02Conveyor"])
                with self.assertRaisesRegex(ValueError, "wheel_prediction_penalty conflicts"):
                    resolve(args + ["--no_wheel_prediction"], evaluation)
            self.assertNotIn("wheel_prediction", resolve(ckpt + ["--motion_level", "Level03"], True)["reward"]["scales"])
            on["reward"]["scales"].pop("wheel_prediction")
            (run / "saved.yaml").write_text(yaml.safe_dump(on))
            self.assertNotIn("wheel_prediction", resolve(ckpt, True)["reward"]["scales"])

    def test_reward_validation(self):
        for key, invalid in (("--arm_limit_penalty", ["-1", "inf", "nan"]),
                             ("--wheel_table_penalty", ["-1", "inf", "nan"]),
                             ("--wheel_prediction_penalty", ["-1", "inf", "nan"]),
                             ("--arm_limit_start_deg", ["0", "-1", "inf", "nan"])):
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    config.configure_teacher_experiment(recipe(), config.get_params([key, value]))
        with self.assertRaisesRegex(ValueError, "d1_piper_l"):
            config.configure_teacher_experiment(recipe(), config.get_params(
                ["--robot_profile", "b1z1", "--arm_limit_penalty", ".1"]))
        for invalid in (True, .1, float("inf"), float("nan")):
            cfg = recipe()
            cfg["reward"]["scales"]["arm_limit"] = invalid
            with self.assertRaisesRegex(ValueError, "arm_limit"):
                config.configure_teacher_experiment(cfg, config.get_params([]))

    def test_saved_reward_restores_on_resume_and_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            checkpoint = ["--checkpoint", str(run / "checkpoints/agent_30000.pt")]
            (run / "teacher_run.json").write_text(json.dumps({"config_file": SPEC.name}))
            args = config.get_params(["--arm_limit_penalty", ".2", "--arm_limit_start_deg", "12"])
            trained = config.configure_teacher_experiment(recipe(), args)
            config.copy_cfg(SPEC, run, cfg=trained)
            for is_eval in (False, True):
                argv = checkpoint + ([] if is_eval else ["--resume"])
                cfg = config.configure_teacher_experiment(recipe(), config.get_params(argv), is_eval=is_eval)
                self.assertEqual(cfg["reward"], trained["reward"])
                for key in ("--arm_limit_penalty", "--arm_limit_start_deg"):
                    with self.assertRaisesRegex(ValueError, key):
                        config.configure_teacher_experiment(recipe(), config.get_params(argv + [key, "1"]),
                                                            is_eval=is_eval)
            # A new run initialized from a checkpoint may explicitly change its reward.
            cfg = config.configure_teacher_experiment(recipe(), config.get_params(
                checkpoint + ["--arm_limit_penalty", ".3"]))
            self.assertEqual(cfg["reward"]["scales"]["arm_limit"], -.3)
            self.assertEqual(cfg["reward"]["armLimitStartDeg"], 12.)
            # An old checkpoint must remain unpenalized with a newer launcher recipe.
            config.copy_cfg(SPEC, run, cfg=recipe())
            cfg = config.configure_teacher_experiment(trained, config.get_params(checkpoint), is_eval=True)
            self.assertEqual(cfg["reward"], recipe()["reward"])

    def test_swing_limit_is_relative_to_the_resolved_rotation_range(self):
        for mode, maximum in (("on", 10.), ("wide", 60.)):
            with self.subTest(mode=mode):
                def resolve(limit):
                    args = config.get_params(["--hybrid_grasp", mode, "--swing_limit_deg", str(limit)])
                    return config.apply_hybrid_grasp_config(recipe(), args)["swingLimitDeg"]
                self.assertEqual(resolve(0), 0.)
                self.assertEqual(resolve(maximum), maximum)
                with self.assertRaisesRegex(ValueError, "rotationLimitDeg"):
                    resolve(maximum + .1)
                for bad in (-1., float("inf"), float("nan")):
                    with self.assertRaisesRegex(ValueError, "swingLimitDeg"):
                        resolve(bad)
        with self.assertRaisesRegex(ValueError, "requires hybrid"):
            config.apply_hybrid_grasp_config(recipe(), config.get_params(["--swing_limit_deg", "15"]))

    def test_checkpoint_restores_swing_and_rejects_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "recipe.yaml"}))
            checkpoint = ["--checkpoint", str(run / "checkpoints/agent_30000.pt")]
            for legacy in (True, False):
                saved = dict(config.HYBRID_GRASP_WIDE, swingLimitDeg=15.)
                if legacy:
                    del saved["swingLimitDeg"]
                (run / "recipe.yaml").write_text(yaml.safe_dump(
                    {"env": {"compactTeacherObs": True, "hybridGrasp": saved}}))
                for is_eval in (False, True):
                    for profile in ([], ["--hybrid_grasp", "wide"]):
                        args = config.get_params(checkpoint + profile)
                        cfg = config.configure_teacher_experiment(recipe(), args, is_eval=is_eval)
                        self.assertEqual(config.apply_hybrid_grasp_config(cfg, args),
                                         dict(config.HYBRID_GRASP_DEFAULTS, **saved))
                    args = config.get_params(checkpoint + ["--swing_limit_deg", "1"])
                    with self.assertRaisesRegex(ValueError, "--swing_limit_deg"):
                        config.configure_teacher_experiment(recipe(), args, is_eval=is_eval)

    def test_training_and_eval_use_distinct_runs_with_matched_banks(self):
        with tempfile.TemporaryDirectory() as tmp:
            high = Path(tmp) / ROOT.name
            high.mkdir()
            shutil.copy2(ROOT / "level02.sh", high)
            (high / "eval_level03_multi.sh").write_text('echo "$@"\n')
            runs = []
            for variant, values in VARIANTS.items():
                args = flags(variant)
                # Compare launcher flags before configuration fills yaw curriculum defaults.
                launched = vars(args).copy()
                self.assertEqual((args.arm_limit_penalty, args.arm_limit_start_deg, args.swing_limit_deg), values)
                bank = "inputs_v4_45.npz" if variant.endswith("_v4") else "inputs_v3_45_xdown.npz"
                self.assertEqual(args.shape_bank, "data/asset/d1_shapes/" + bank)
                self.assertEqual(args.wandb_name, f"hybrid_{variant}_current_time_level02_shapes45_s44")
                cfg = config.configure_teacher_experiment(recipe(), args)
                self.assertEqual(config.apply_hybrid_grasp_config(cfg, args),
                                 dict(config.HYBRID_GRASP_WIDE, swingLimitDeg=values[2] or 0.))
                self.assertEqual(cfg["reward"]["scales"].get("arm_limit"), -.1 if values[0] else None)
                self.assertEqual(cfg["reward"].get("armLimitStartDeg"), values[1])
                if variant.startswith("wide_limit_"):
                    expected = vars(flags(variant.replace("_limit_", "_")))
                    expected.update(wandb_name=args.wandb_name, arm_limit_penalty=.1, arm_limit_start_deg=10.)
                    self.assertEqual(launched, expected)
                run = Path(args.experiment_dir) / args.wandb_name
                (high / run / "checkpoints").mkdir(parents=True)
                (high / run / "checkpoints/agent_30000.pt").touch()
                runs.append(run)
            out = subprocess.check_output(["bash", str(high / "level02.sh"), "eval", "--dry-run"],
                                          cwd=tmp, env=dict(os.environ, OBJECTS="shapes", SEED="44"), text=True)
            self.assertEqual(out.count("--run_dir "), len(VARIANTS))
            for run in runs:
                self.assertIn(f"--run_dir {run} --motion_level Level02 --checkpoint 30000", out)


if __name__ == "__main__":
    unittest.main()
