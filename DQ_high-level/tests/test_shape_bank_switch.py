"""The Wide v2 experiment changes only the bank and keeps it across replay."""
import json
import os
from pathlib import Path
import shlex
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


class ShapeBankSwitchTests(unittest.TestCase):
    def test_level02_v2_ablation_commands(self):
        def flags(key):
            text = subprocess.check_output(["bash", str(ROOT / "level02.sh"), key, "--dry-run"],
                                           cwd="/tmp", env=dict(os.environ, SEED="44"), text=True)
            line = next(line for line in text.splitlines() if "train_multistate_DQ_teacher.py" in line)
            return config.get_params(shlex.split(line.split("train_multistate_DQ_teacher.py", 1)[1]))

        names = set()
        for key in ("nearest", "no_pose", "current", "no_rot", "no_pos", "no_lock", "aligned_t",
                    "no_margin", "gfm_t", "gfm", "dqnet"):
            with self.subTest(key=key):
                old = vars(flags(key))
                new = vars(flags(key + "_v2"))
                self.assertIsNone(old.pop("shape_bank"))
                self.assertEqual(new.pop("shape_bank"), V2)
                run = new.pop("wandb_name")
                self.assertNotEqual(run, old.pop("wandb_name"))
                self.assertNotIn(run, names)
                names.add(run)
                self.assertEqual(new, old)
        old, repeat = vars(flags("wide")), vars(flags("wide_v1"))
        self.assertNotEqual(old.pop("wandb_name"), repeat.pop("wandb_name"))
        self.assertEqual(old, repeat)

    def test_level02_same_training_flags_different_bank(self):
        def flags(group):
            out = subprocess.check_output(["bash", str(ROOT / "level02.sh"), group, "--dry-run"],
                                          cwd="/tmp", env=dict(os.environ, SEED="44"), text=True)
            args = config.get_params(shlex.split(out.split("Command: ")[1])[2:])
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
