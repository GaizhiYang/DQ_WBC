"""Exercise the D1 Level01 launcher, velocity sampling and table control on CPU."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

import torch
import yaml

from test_level03_reset import environment
from test_sgs_env import SimSubmission, quat_from_euler_xyz, source_method
from utils import config
from utils.margin_task import InterceptionMarginMixin


HIGH = Path(__file__).resolve().parents[1]
SPEC = HIGH / "data/cfg/DQ_teacher_d1_piper_shapes.yaml"
command = source_method("b1z1_base.py", "B1Z1Base", "compute_table_command_level_01")
control = source_method("b1z1_base.py", "B1Z1Base", "floating_table_control")


class Level01TableTests(unittest.TestCase):
    def launch(self, group, level="level01"):
        out = subprocess.check_output(
            ["bash", str(HIGH / f"{level}.sh"), group, "--dry-run"], cwd="/tmp", text=True,
            env=dict(os.environ, OBJECTS="shapes", SEED="44", RUN_NAME=""))
        args = config.get_params(shlex.split(out.split("train_multistate_DQ_teacher.py ", 1)[1]))
        cfg = config.configure_teacher_experiment(config.load_cfg(HIGH / args.cfg_file), args)
        config.apply_margin_config(cfg, args)
        config.apply_esra_config(cfg, args)
        config.apply_action_scaling_config(cfg, args)
        hybrid = config.apply_hybrid_grasp_config(cfg, args)
        return args, cfg, hybrid

    def test_wide_launcher(self):
        args, cfg, hybrid = self.launch("wide")
        env = cfg["env"]
        self.assertEqual(env["D1_bench_task_level"], "Level01")
        self.assertEqual(env["level01Motion"], {"minSpeed": .3, "maxSpeed": .5, "objectYawLimitDeg": 180.})
        self.assertTrue(env["stableGrip"]["enabled"])
        self.assertEqual(len(env["asset"]["asset_multi"]), 45)
        self.assertEqual(Path(env["asset"]["shapeBank"]).name, "inputs_v4_45.npz")
        self.assertEqual((hybrid["actionHead"], hybrid["executionFeedback"], hybrid["speedMode"]),
                         ("single", "both", "off"))
        self.assertEqual(cfg["reward"]["scales"]["arm_limit"], -.1)
        self.assertFalse(cfg["reward"]["scales"].get("wheel_table"))
        self.assertEqual(args.stop_after, 30000)
        self.assertTrue(args.wandb_name.endswith("_level01_shapes45_s44"))

    def test_comparison_and_ablations_share_one_task_and_distinct_directories(self):
        choices = ("nearest", "no_pose", "no_pos", "no_rot", "current", "no_lock")
        feedback = {"no_feedback": "off", "rot_feedback": "rotation", "j5_feedback": "j5"}
        groups = ("wide", "esra", *choices, *feedback, "dual", "no_limit", "no_margin")
        names = set()
        _, baseline, _ = self.launch("wide")
        for group in groups:
            with self.subTest(group=group):
                args, cfg, hybrid = self.launch(group)
                names.add(args.wandb_name)
                self.assertEqual((args.seed, args.stop_after, args.motion_level), (44, 30000, "Level01"))
                self.assertEqual(hybrid["speedMode"], "off")
                self.assertEqual(hybrid["enabled"], group != "esra")
                self.assertEqual(hybrid["actionHead"], "dual" if group in ("esra", "dual") else "single")
                self.assertEqual(hybrid["executionFeedback"],
                                 "off" if group == "esra" else feedback.get(group, "both"))
                e = cfg["env"]
                self.assertEqual(config.ee_delta_limits(e), (.02, .06))
                self.assertEqual(e["stableGrip"], dict(config.STABLE_GRIP_DEFAULTS, enabled=True))
                self.assertTrue(e["esra"]["enabled"])
                self.assertEqual(e["asset"], baseline["env"]["asset"])
                variant = "aligned_t" if group == "esra" else group if group in choices else None
                self.assertEqual(e.get("graspAblation"), variant)
                scales = dict(baseline["reward"]["scales"])
                if group == "no_limit":
                    scales["arm_limit"] = 0.
                if group == "no_margin":
                    scales["margin_shaping"] = 0.
                self.assertEqual(cfg["reward"]["scales"], scales)
                # Both moving-table launchers use one recipe and distinct run names.
                args03, cfg03, hybrid03 = self.launch(group, "level03")
                name03 = args.wandb_name.replace("_level01_", "_level03_")
                self.assertEqual(vars(args03), dict(vars(args), motion_level="Level03", wandb_name=name03))
                self.assertEqual(cfg03["env"]["D1_bench_task_level"], "Level03")
                self.assertEqual(cfg03["env"]["stableGrip"], e["stableGrip"])
                self.assertEqual(hybrid03, hybrid)
                self.assertEqual(cfg03["reward"]["scales"], scales)
                names.add(args03.wandb_name)
        self.assertEqual(len(names), 2 * len(groups))

    def test_ablation_restored_from_saved_config_and_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "run.yaml"}))
            _, saved, _ = self.launch("no_pose")
            (run / "run.yaml").write_text(yaml.safe_dump(saved))
            checkpoint = ["--checkpoint", str(run / "checkpoints/agent_24.pt")]
            for extra in ([], ["--resume"]):
                args = config.get_params(checkpoint + extra)
                cfg = config.configure_teacher_experiment(config.load_cfg(SPEC), args, is_eval=not extra)
                self.assertEqual(cfg["env"]["graspAblation"], "no_pose")
                args.grasp_ablation = "nearest"
                with self.assertRaisesRegex(ValueError, "grasp_ablation"):
                    config.configure_teacher_experiment(config.load_cfg(SPEC), args, is_eval=not extra)

    def test_speed_settings_and_checkpoint_restore(self):
        for bad in (None, {"minSpeed": -.1}, {"maxSpeed": .2}, {"minSpeed": True},
                    {"maxSpeed": float("nan")}, {"yaw": 2}, {"objectYawLimitDeg": 181},
                    {"objectYawLimitDeg": -1}):
            with self.assertRaisesRegex(ValueError, "level01Motion"):
                config.level01_motion_config({"level01Motion": bad})
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            motion = {"minSpeed": .4, "maxSpeed": .4, "objectYawLimitDeg": 90.}
            env = {"level01Motion": motion, "D1_bench_task_level": "Level01",
                   "stableGrip": {"enabled": True}}
            (run / "teacher_run.json").write_text(json.dumps({"config_file": "run.yaml"}))
            (run / "run.yaml").write_text(yaml.safe_dump({"env": env}))
            for evaluation in (True, False):
                argv = ["--checkpoint", str(run / "checkpoints/agent_48.pt")]
                args = config.get_params(argv if evaluation else argv + ["--resume"])
                cfg = config.configure_teacher_experiment(config.load_cfg(SPEC), args, is_eval=evaluation)
                self.assertEqual(cfg["env"]["D1_bench_task_level"], "Level01")
                self.assertEqual(cfg["env"]["level01Motion"], motion)
                self.assertTrue(cfg["env"]["stableGrip"]["enabled"])

    def test_object_yaw_covers_full_circle_without_rotating_the_table(self):
        def span(low, high, shape, device):
            return torch.linspace(low, high, torch.Size(shape).numel(), device=device).reshape(shape)

        env = environment(count=9, level="Level01", random_sampler=span)
        env.level01_motion_cfg = config.level01_motion_config(config.load_cfg(SPEC)["env"])
        env._reset_actors(torch.arange(9))
        yaw = torch.linspace(-torch.pi, torch.pi, 9)
        # The fixture rests on its side. Apply world yaw while retaining the original roll.
        expected = quat_from_euler_xyz(torch.full_like(yaw, torch.pi / 2), torch.zeros_like(yaw), yaw)
        torch.testing.assert_close(env._cube_root_states[:, 3:7], expected)
        torch.testing.assert_close(env._table_root_states[:, 3:7], torch.tensor([[0., 0., 0., 1.]]).repeat(9, 1))

    def test_signed_speed_constant_after_partial_reset_and_matches_forecast(self):
        torch.manual_seed(44)
        n = 1024
        env = environment(count=n, level="Level01")
        env.level01_speed_range = (.3, .5)
        ids = torch.arange(n)
        env._reset_actors(ids)
        before = env.vel_line_forward_y.clone()
        env._reset_actors(ids[::2])
        v = env.vel_line_forward_y.clone()
        torch.testing.assert_close(v[1::2], before[1::2])
        self.assertFalse(torch.equal(v[::2], before[::2]))
        self.assertTrue(((v.abs() >= .3) & (v.abs() <= .5)).all())
        self.assertLess(float(v.abs().min()), .31)
        self.assertLess(float(v.min()), -.49)
        self.assertGreater(float(v.max()), .49)
        velocity, yaw = InterceptionMarginMixin._margin_table_twist(env, ids)
        torch.testing.assert_close(velocity[:, 1], v)
        self.assertFalse(velocity[:, 0].any() or yaw.any())
        env.num_steps_to_change_mode = torch.full_like(v, 239)
        env.rand_change_step = torch.full_like(ids, 40)
        env.increase_to_change_step = torch.ones_like(v)
        env.compute_table_command_level_01 = lambda: command(env)
        env._table_actor_ids = ids
        env._root_states = env._table_root_states.clone()
        env._root_states[:, 3:7] = torch.tensor([0., 0., 1., 0.])
        env.table_z_lower, env.table_z_upper = .2, .9
        env.sim, env.gym = object(), SimSubmission()
        for _ in range(3):
            control(env)
            roots = env.gym.root_payloads[-1]
            torch.testing.assert_close(roots[:, 8], v)
            self.assertFalse(roots[:, [7, 9, 10, 11, 12]].any())
            torch.testing.assert_close(roots[:, 6], torch.ones_like(v))
