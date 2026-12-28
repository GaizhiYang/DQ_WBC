"""Level02 bank variants keep the same training flags and remember the bank on replay."""
import csv
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from utils import config
from utils.grasp_candidates import load_shape_inputs


ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "data/cfg/DQ_teacher_d1_piper_shapes26.yaml"
V1 = "data/asset/d1_shapes/inputs_v1.npz"
V2 = "data/asset/d1_shapes/inputs_v2.npz"
V2_45 = "data/asset/d1_shapes/inputs_v2_45.npz"
V3_45 = "data/asset/d1_shapes/inputs_v3_45.npz"
V3_TCP = "data/asset/d1_shapes/inputs_v3_45_tcp.npz"
V3_XDOWN = "data/asset/d1_shapes/inputs_v3_45_xdown.npz"
V4 = "data/asset/d1_shapes/inputs_v4_45.npz"
FEEDBACK = {"wide_feedback_limit_v4": "both", "wide_rotfb_limit_v4": "rotation",
            "wide_j5fb_limit_v4": "j5"}
SINGLE = {"wide_single_feedback_limit_v4": "wide_feedback_limit_v4",
          "wide_single_limit_v4": "wide_limit_v4"}
WHEEL = {"wide_single_feedback_wheel_limit_v4": "wide_single_feedback_limit_v4",
         "wide_single_wheel_limit_v4": "wide_single_limit_v4"}
SPEED = {"wide_speed_v4": "independent", "wide_speed_off_v4": "off",
         "wide_speed_shared_v4": "shared", "wide_speed_pos_v4": "position",
         "wide_speed_rot_v4": "rotation"}


def level02_flags(key, objects="", *extra):
    text = subprocess.check_output(["bash", str(ROOT / "level02.sh"), *key.split(), "--dry-run", *extra],
                                   cwd="/tmp", env=dict(os.environ, OBJECTS=objects, SEED="44"), text=True)
    line = next(line for line in text.splitlines() if "train_multistate_DQ_teacher.py" in line)
    return config.get_params(shlex.split(line.split("train_multistate_DQ_teacher.py", 1)[1]))


class ShapeBankSwitchTests(unittest.TestCase):
    def test_level02_stable_v4_comparisons(self):
        choices = ("nearest", "current", "no_lock", "no_pose", "no_pos", "no_rot")
        feedback = {"no_feedback": "off", "rot_feedback": "rotation", "j5_feedback": "j5"}
        groups = ("wide", "esra", "no_prediction", "esra_no_prediction", "no_contact",
                  *choices, *feedback, "no_margin", "no_limit", "dual")
        runs = set()
        for group in groups:
            with self.subTest(group=group):
                args = level02_flags("v4 " + group, "shapes")
                cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
                config.apply_margin_config(cfg, args)
                config.apply_esra_config(cfg, args)
                config.apply_action_scaling_config(cfg, args)
                hybrid = config.apply_hybrid_grasp_config(cfg, args)
                env = cfg["env"]
                self.assertEqual((args.motion_level, args.seed, args.stop_after), ("Level02", 44, 30000))
                self.assertEqual(args.object_name, "all")
                self.assertEqual(len(env["asset"]["asset_multi"]), 45)
                self.assertEqual(env["asset"]["shapeBank"], V4)
                self.assertEqual(env["stableGrip"], dict(config.STABLE_GRIP_DEFAULTS, enabled=True))
                self.assertEqual(env["level02Conveyor"]["width"], .20)
                self.assertEqual(env["baseCommandVelocityLimit"], .8)
                self.assertEqual(config.ee_delta_limits(env), (.02, .06))
                self.assertEqual(env["armMaxJointTargetVelocity"], 1.)
                esra = group.startswith("esra")
                self.assertEqual(hybrid["enabled"], not esra)
                self.assertEqual(hybrid["speedMode"], "off")
                self.assertEqual(hybrid["actionHead"], "dual" if esra or group == "dual" else "single")
                self.assertEqual(hybrid["executionFeedback"], "off" if esra else feedback.get(group, "both"))
                self.assertEqual(env.get("graspAblation"), "aligned_t" if esra else group if group in choices else None)
                if group == "wide":
                    base = dict(cfg["reward"]["scales"])
                    self.assertEqual((base["wheel_table"], base["wheel_prediction"], base["arm_limit"]),
                                     (-.05, -.1, -.1))
                expected = base.copy()
                if group.endswith("no_prediction"):
                    expected["wheel_prediction"] = 0.
                if group == "no_contact":
                    expected["wheel_table"] = 0.
                if group == "no_limit":
                    expected["arm_limit"] = 0.
                if group == "no_margin":
                    expected["margin_shaping"] = 0.
                self.assertEqual(cfg["reward"]["scales"], expected)
                runs.add(args.wandb_name)
        self.assertEqual(len(runs), len(groups))

    def test_stable_grip_uses_separate_names_and_keeps_the_same_recipes(self):
        for key in ("wide_speed_v4", "wide_speed_off_v4", "aligned_t_v4", "no_pose_limit_v4"):
            with self.subTest(group=key):
                old = level02_flags(key, "shapes")
                new = level02_flags(key, "shapes", "--stable_grip")
                name = old.wandb_name.replace("_level02_", "_stable_grip_level02_")
                self.assertNotEqual(old.wandb_name, name)
                self.assertEqual(vars(new), dict(vars(old), wandb_name=name, stable_grip=True))
                cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / new.cfg_file), new)
                self.assertTrue(cfg["env"]["stableGrip"]["enabled"])
                self.assertEqual(cfg["reward"]["scales"]["grip"], 5.)

    def test_level02_v3_v4_use_one_bank_for_both_object_sets(self):
        for objects, count in (("shapes26", 26), ("shapes", 45)):
            for key in ("wide", "aligned_t", "nearest", "no_pose", "no_rot", "no_pos", "current",
                        "no_lock", "no_margin", "gfm_t", "gfm", "dqnet"):
                v2 = vars(level02_flags(key + "_v2", objects))
                for suffix, bank in (("_v3", V3_45), ("_v3_tcp", V3_TCP), ("_v3_xdown", V3_XDOWN), ("_v4", V4)):
                    with self.subTest(objects=objects, key=key, suffix=suffix):
                        args = level02_flags(key + suffix, objects)
                        # Compare raw launcher flags before resolving yaw curriculum defaults.
                        self.assertEqual(vars(args), dict(v2, shape_bank=bank,
                                                          wandb_name=v2["wandb_name"].replace("_v2", suffix)))
                        cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
                        asset = cfg["env"]["asset"]
                        self.assertEqual(len(asset["asset_multi"]), count)
                        self.assertEqual(asset["shapeBank"], bank)
                        self.assertEqual(args.stop_after, 30000)
                        self.assertIn(f"shapes{count}_s44", args.wandb_name)
                        self.assertIn(suffix, args.wandb_name)

    def test_level02_v2_ablation_commands(self):
        names = set()
        for key in ("nearest", "no_pose", "current", "no_rot", "no_pos", "no_lock", "aligned_t",
                    "no_margin", "gfm_t", "gfm", "dqnet"):
            with self.subTest(key=key):
                old = vars(level02_flags(key))
                new = vars(level02_flags(key + "_v2"))
                self.assertIsNone(old.pop("shape_bank"))
                self.assertEqual(new.pop("shape_bank"), V2)
                run = new.pop("wandb_name")
                self.assertNotEqual(run, old.pop("wandb_name"))
                self.assertNotIn(run, names)
                names.add(run)
                self.assertEqual(new, old)
        old, repeat = vars(level02_flags("wide")), vars(level02_flags("wide_v1"))
        self.assertNotEqual(old.pop("wandb_name"), repeat.pop("wandb_name"))
        self.assertEqual(old, repeat)

    def test_level02_same_training_flags_different_bank(self):
        def flags(group):
            args = level02_flags(group)
            cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
            asset = cfg["env"]["asset"]
            self.assertEqual(len(asset["asset_multi"]), 26)
            self.assertEqual(asset["shapeBank"], V2 if group == "wide_v2" else V1)
            return vars(args)

        baseline, new = flags("wide"), flags("wide_v2")
        self.assertEqual(new.pop("wandb_name"), "hybrid_wide_v2_current_time_level02_shapes26_s44")
        self.assertEqual(baseline.pop("wandb_name"), "hybrid_wide_current_time_level02_shapes26_s44")
        self.assertEqual(new.pop("shape_bank"), V2)
        self.assertIsNone(baseline.pop("shape_bank"))
        self.assertEqual(new, baseline)

    def test_level02_shapes45_variants(self):
        for key in ("wide", "wide_v2", "aligned_t_v2", "nearest_v2", "no_pose_v2", "current_v2",
                    "no_rot_v2", "no_pos_v2", "no_lock_v2", "no_margin_v2", "gfm_t_v2", "gfm_v2", "dqnet_v2"):
            with self.subTest(key=key):
                small = vars(level02_flags(key))
                args = level02_flags(key, "shapes")
                full = vars(args).copy()
                cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
                asset = cfg["env"]["asset"]
                self.assertEqual(len(asset["asset_multi"]), 45)
                self.assertEqual(asset["shapeBank"], V2_45 if key.endswith("_v2") else V1)
                self.assertEqual(args.object_name, "all")
                for field in ("experiment_dir", "wandb_name"):
                    self.assertIn("shapes26", small[field])
                    self.assertEqual(full.pop(field), small.pop(field).replace("shapes26", "shapes45"))
                for field in ("shape_bank", "cfg_file"):
                    small.pop(field)
                    full.pop(field)
                self.assertEqual(small, full)
        self.assertEqual(vars(level02_flags("wide_v2", "shapes45")), vars(level02_flags("wide_v2", "shapes")))

    def test_v4_execution_feedback_only_changes_the_feature_switch_and_run_name(self):
        base = level02_flags("wide_limit_v4", "shapes")
        self.assertEqual(base.shape_bank, V4)
        self.assertEqual(base.arm_limit_penalty, .1)
        self.assertEqual(base.margin_potential, "current_time")
        self.assertIn(base.execution_feedback, (None, "off"))
        for key, mode in FEEDBACK.items():
            with self.subTest(key=key):
                args = level02_flags(key, "shapes")
                self.assertEqual(vars(args), dict(vars(base), execution_feedback=mode,
                                                 wandb_name=f"hybrid_{key}_current_time_level02_shapes45_s44"))
                self.assertEqual(vars(level02_flags(key)), vars(args))
                cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
                self.assertEqual(len(cfg["env"]["asset"]["asset_multi"]), 45)

    def test_v4_single_head_only_changes_architecture_and_run_name(self):
        for key, original in SINGLE.items():
            for objects in ("shapes", "shapes26"):
                with self.subTest(key=key, objects=objects):
                    base = level02_flags(original, objects)
                    args = level02_flags(key, objects)
                    self.assertEqual(vars(args), dict(vars(base), hybrid_action_head="single",
                                                     wandb_name=base.wandb_name.replace(original, key)))
                    if objects == "shapes":
                        self.assertEqual(vars(level02_flags(key)), vars(args))
                    cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
                    self.assertEqual(len(cfg["env"]["asset"]["asset_multi"]), 45 if objects == "shapes" else 26)

    def test_wheel_groups_enable_wheel_table_penalty(self):
        for key, original in WHEEL.items():
            with self.subTest(key=key):
                base = level02_flags(original)
                args = level02_flags(key)
                self.assertIsNone(base.wheel_table_penalty)
                self.assertEqual(vars(args), dict(vars(base), wheel_table_penalty=.05,
                                                 wandb_name=base.wandb_name.replace(original, key)))
                self.assertEqual(vars(args), vars(level02_flags(key, "shapes")))
                cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / args.cfg_file), args)
                self.assertEqual(cfg["reward"]["scales"]["wheel_table"], -.05)
                self.assertEqual(cfg["reward"]["scales"]["arm_limit"], -.1)
                changed = level02_flags(key, "shapes", "--wheel_table_penalty", ".35")
                cfg = config.configure_teacher_experiment(config.load_cfg(ROOT / changed.cfg_file), changed)
                self.assertEqual(cfg["reward"]["scales"]["wheel_table"], -.35)

    def test_v4_speed_groups_only_change_speed_and_run_name(self):
        base = level02_flags("wide_single_feedback_wheel_limit_v4", "shapes")
        self.assertIsNone(base.hybrid_speed_mode)
        for key, mode in SPEED.items():
            with self.subTest(key=key):
                args = level02_flags(key, "shapes")
                self.assertEqual(vars(args), dict(vars(base), hybrid_speed_mode=mode,
                                                 wandb_name=f"hybrid_{key}_current_time_level02_shapes45_s44"))
                self.assertEqual(vars(level02_flags(key)), vars(args))

    def test_v4_limit_ablations_keep_the_penalty_and_load_the_same_variant(self):
        env = dict(os.environ, OBJECTS="shapes", SEED="44")
        methods = ("nearest", "no_pose", "no_pos", "no_rot", "current", "no_lock", "aligned_t", "no_margin")
        with tempfile.TemporaryDirectory() as tmp:
            high = Path(tmp) / ROOT.name
            high.mkdir()
            helper = Path("DQ_high-level/tools/level02/ablation.py")
            (Path(tmp) / helper.parent).mkdir(parents=True)
            shutil.copy2(ROOT / "level02.sh", high)
            shutil.copy2(ROOT.parent / helper, Path(tmp) / helper)
            (high / "eval_level03_multi.sh").write_text('echo "$@"\n')
            runs = []
            for method in methods:
                with self.subTest(method=method):
                    key = method + "_limit_v4"
                    old = level02_flags(method + "_v4", "shapes")
                    args = level02_flags(key, "shapes")
                    self.assertIsNone(old.arm_limit_penalty)
                    self.assertEqual(args.shape_bank, V4)
                    self.assertEqual(vars(args), dict(vars(old), arm_limit_penalty=.1, arm_limit_start_deg=10.,
                                                     wandb_name=old.wandb_name.replace("_v4_", "_limit_v4_")))
                    run = Path(args.experiment_dir) / args.wandb_name
                    (high / run / "checkpoints").mkdir(parents=True)
                    (high / run / "checkpoints/agent_30000.pt").touch()
                    runs.append(run)
                    if method != "no_margin":
                        preview = subprocess.check_output(
                            ["bash", str(high / "level02.sh"), "angles", key, "--dry-run"], env=env, text=True)
                        self.assertEqual(preview.count(f"_launch {method} "), 4)
                        self.assertIn(f"--run_dir {high / run}", preview)
            out = subprocess.check_output(["bash", str(high / "level02.sh"), "eval", "--dry-run"],
                                          cwd=tmp, env=env, text=True)
            self.assertEqual(out.count("--run_dir "), len(runs))
            for run in runs:
                self.assertIn(f"--run_dir {run} --motion_level Level02 --checkpoint 30000", out)

    def test_level02_shapes45_eval_and_summary(self):
        # Isolate the real launcher from the user's checkpoints. A 26-object
        # partial evaluation must never suppress a full 45-object evaluation.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            high = root / ROOT.name
            high.mkdir()
            launcher = high / "level02.sh"
            shutil.copy2(ROOT / launcher.name, launcher)
            helper = Path("DQ_high-level/tools/level02/ablation.py")
            (root / helper.parent).mkdir(parents=True)
            shutil.copy2(ROOT.parent / helper, root / helper)
            name = "esra_aligned_v2_current_time_level02_shapes45_s44"
            run = high / "DQ_teacher/d1-piper-pick-shapes45-ekf" / name
            (run / "checkpoints").mkdir(parents=True)
            (run / "checkpoints/agent_30000.pt").touch()
            ev = run / "eval/level02_agent_30000_seed2026_001"
            ev.mkdir(parents=True)
            (ev / "summary.json").write_text(json.dumps({
                "checkpoint_step": 30000, "environment": {"task_level": "Level02"},
                "settings": {"seed": 2026, "episodes_per_object": 100, "envs_per_object": 20}}))
            names = config.load_cfg(SPEC.with_name("DQ_teacher_d1_piper_shapes.yaml"))["env"]["asset"]["asset_multi"]
            cmd = ["bash", str(launcher), "eval"]
            env = dict(os.environ, SEED="44", OBJECTS="shapes")
            for n in (26, 45):
                with (ev / "episodes.csv").open("w") as stream:
                    stream.write("object,success,closure_found,ever_lifted\n")
                    for obj in list(names)[:n]:
                        stream.write(f"{obj},True,True,True\n" * 100)
                if n == 26:
                    out = subprocess.check_output([*cmd, "--dry-run"], cwd=tmp, env=env, text=True)
                    self.assertIn(f"--run_dir DQ_teacher/d1-piper-pick-shapes45-ekf/{name}", out)
                else:
                    subprocess.check_output(cmd, cwd=tmp, env=env, text=True)
            result, = root.glob("level02_shapes45_*.csv")
            with result.open(encoding="utf-8-sig") as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(row["实验"], name)
            self.assertEqual(float(row["其余39"]), 100)
            self.assertTrue(set(names) <= row.keys())
            # A grip run shares the seed and bank, but uses its own summary and metrics.
            grip_name = name.replace("_level02_", "_stable_grip_level02_")
            grip_run = run.with_name(grip_name)
            shutil.copytree(run, grip_run)
            grip_ev = grip_run / ev.relative_to(run)
            metadata = json.loads((ev / "summary.json").read_text())
            metadata["environment"]["success_mode"] = "stable_grip"
            (grip_ev / "summary.json").write_text(json.dumps(metadata))
            with (grip_ev / "episodes.csv").open("w") as stream:
                stream.write("object,success,closure_found,ever_lifted,grip_best_s\n")
                for obj in names:
                    stream.write(f"{obj},True,True,False,1.5\n" * 100)
            subprocess.check_output([*cmd, "--stable_grip"], cwd=tmp, env=env, text=True)
            result, = root.glob("stable_grip_level02_shapes45_*.csv")
            with result.open(encoding="utf-8-sig") as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(row["实验"], grip_name)
            self.assertEqual(float(row["难6夹持离带"]), 100)

    def test_level02_v3_v4_eval_finds_matching_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            high = root / ROOT.name
            high.mkdir()
            helper = Path("DQ_high-level/tools/level02/ablation.py")
            (root / helper.parent).mkdir(parents=True)
            shutil.copy2(ROOT / "level02.sh", high)
            shutil.copy2(ROOT.parent / helper, root / helper)
            (high / "eval_level03_multi.sh").write_text('echo "$@"\n')
            env = dict(os.environ, SEED="44", OBJECTS="shapes")
            runs = []
            groups = [key + suffix for key in ("wide", "aligned_t", "no_rot", "dqnet")
                      for suffix in ("_v3", "_v3_tcp", "_v3_xdown", "_v4")]
            for key in [*groups, "wide_limit_v4", *FEEDBACK, *SINGLE, *WHEEL, *SPEED]:
                args = level02_flags(key, "shapes")
                run = Path(args.experiment_dir) / args.wandb_name
                (high / run / "checkpoints").mkdir(parents=True)
                (high / run / "checkpoints/agent_30000.pt").touch()
                runs.append(run)
            out = subprocess.check_output(["bash", str(high / "level02.sh"), "eval", "--dry-run"],
                                          cwd=tmp, env=env, text=True)
            for run in runs:
                self.assertIn(f"--run_dir {run} --motion_level Level02 --checkpoint 30000", out)
            self.assertEqual(out.count("--run_dir "), len(runs))

    def test_v4_angles_use_corresponding_run_and_ablation(self):
        env = dict(os.environ, OBJECTS="shapes", SEED="44")
        for method, variant in (("wide", "wide_v4"), ("nearest", "nearest"), ("aligned_t", "aligned_t")):
            with self.subTest(method=method):
                key = method + "_v4"
                args = level02_flags(key, "shapes")
                out = subprocess.check_output(
                    ["bash", str(ROOT / "level02.sh"), "angles", key, "--dry-run"], cwd="/tmp", env=env, text=True)
                self.assertIn(f"--run_dir {ROOT / args.experiment_dir / args.wandb_name}", out)
                self.assertEqual(out.count(f"_launch {variant} "), 4)

    def test_restore_and_verify_saved_bank(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            path = run / "alternate.npz"
            with np.load(ROOT / V1) as source:
                data = dict(source)
            poses = data["grasp/sugar_box"]
            poses[[0, 1]] = poses[[1, 0]]
            np.savez(path, **data)
            args = config.get_params(["--shape_bank", str(path)])
            cfg = config.configure_teacher_experiment(config.load_cfg(SPEC), args)
            config.validate_shape_bank(cfg["env"]["asset"])
            config.copy_cfg(SPEC, run, cfg=cfg)
            (run / "teacher_run.json").write_text(json.dumps({"config_file": SPEC.name}))
            ckpt = ["--checkpoint", str(run / "checkpoints/agent_24.pt")]
            for evaluation in (False, True):
                args = config.get_params(ckpt)
                source_yaml = run / SPEC.name if evaluation else SPEC
                saved = config.configure_teacher_experiment(config.load_cfg(source_yaml), args, is_eval=evaluation)
                asset = saved["env"]["asset"]
                self.assertEqual(asset["shapeBank"], str(path))
                config.validate_shape_bank(asset)
                features, loaded = load_shape_inputs(asset["shapeBank"], ["sugar_box"], 1)
                np.testing.assert_array_equal(features, data["feature/sugar_box"])
                np.testing.assert_array_equal(loaded[0].numpy(), poses)
            with self.assertRaisesRegex(ValueError, "shape_bank conflicts"):
                config.configure_teacher_experiment(config.load_cfg(SPEC), config.get_params(ckpt + ["--shape_bank", V1]))
            path.write_bytes((ROOT / V1).read_bytes())
            with self.assertRaisesRegex(ValueError, "differs"):
                config.validate_shape_bank(asset)
            path.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Missing shape bank"):
                config.validate_shape_bank(asset)

    def test_no_bank_option_for_original_nonshape_recipe(self):
        cfg = config.load_cfg(SPEC.with_name("DQ_teacher_d1_piper.yaml"))
        with self.assertRaisesRegex(ValueError, "requires"):
            config.configure_teacher_experiment(cfg, config.get_params(["--shape_bank", V2]))
