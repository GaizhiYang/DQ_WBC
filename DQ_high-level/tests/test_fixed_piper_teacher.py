"""Resolve the fixed-arm launcher through the same config functions as training."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

from utils import config
from utils.conveyor import conveyor_speed_range, workbench_urdf


ROOT = Path(__file__).resolve().parents[1]
YAML = ROOT / "data/cfg/DQ_teacher_fixed_piper.yaml"


def launch(*argv):
    script = ROOT / "train_teacher_fixed_piper_ekf.sh"
    output = subprocess.check_output(
        ["bash", str(script), "--dry-run", "--no-wandb", *argv],
        env={"PATH": os.environ["PATH"]}, cwd=ROOT.parent, text=True)
    command = shlex.split(output.split("Command: ")[1])
    args = config.get_params(command[2:])
    cfg = config.load_cfg(ROOT / args.cfg_file)
    config.configure_teacher_experiment(cfg, args)
    config.apply_velocity_obs_config(cfg, args)
    config.apply_perception_config(cfg, args)
    config.apply_pose_prediction_config(cfg, args)
    config.apply_margin_config(cfg, args)
    config.validate_teacher_robot_config(cfg, args)
    config.apply_esra_config(cfg, args)
    return cfg, args


class FixedTeacherTests(unittest.TestCase):
    def test_fixed_covers_enclose_both_wrap_positions_without_extra_contacts(self):
        cfg = config.load_cfg(YAML)
        belt = cfg["env"]["conveyor"]
        height, thickness, period, dt = .55, .06, .10, cfg["sim"]["dt"]
        link = ET.fromstring(workbench_urdf(belt, height, thickness, period, dt)).find("link")
        self.assertEqual(len(link.findall("collision")), 1)
        bench, left, right = link.findall("visual")
        self.assertEqual(bench.find("origin").attrib, link.find("collision/origin").attrib)
        self.assertEqual(bench.find("geometry/box").attrib, link.find("collision/geometry/box").attrib)
        for side, cover in ((-1, left), (1, right)):
            x, y, z = map(float, cover.find("origin").get("xyz").split())
            w, length, h = map(float, cover.find("geometry/box").get("size").split())
            self.assertAlmostEqual(x, belt["centerX"])
            self.assertAlmostEqual(z, height - thickness / 2)
            self.assertGreater(w, belt["width"])
            self.assertGreater(h, thickness)
            self.assertLess(side * y - length / 2, belt["length"] / 2)
            self.assertGreater(side * y + length / 2,
                               belt["length"] / 2 + period + 2 * dt * max(belt["speedRange"]))

    def test_defaults_match_the_position_itg_experiment(self):
        cfg, args = launch()
        env = cfg["env"]
        self.assertEqual(ROOT / args.cfg_file, YAML)
        self.assertEqual((args.seed, args.num_envs, args.timesteps, args.object_name), (44, 8192, 120000, "all"))
        self.assertTrue(args.rand_control and args.roboinfo and args.headless and not args.wandb)
        self.assertEqual(args.experiment_dir, "DQ_teacher/fixed-piper-conveyor-multi-ekf")
        self.assertEqual(env["robotProfile"], "fixed_piper_l")
        self.assertNotIn("low_policy_path", env)
        self.assertEqual(env["conveyor"]["speedRange"], [.15, .5])
        self.assertEqual(env["conveyor"]["friction"], .5)
        self.assertTrue(env["criticRewardStateObs"] and args.critic_reward_state)
        self.assertIs(args.value_clip, False)
        self.assertIs(cfg["ppo"]["clipPredictedValues"], False)
        self.assertEqual(env["conveyor"]["yawRangeDeg"], [-180., 180.])
        mobile = config.load_cfg(ROOT / "data/cfg/DQ_teacher_d1_piper.yaml")["env"]
        self.assertEqual(list(env["asset"]["asset_multi"].items()), list(mobile["asset"]["asset_multi"].items()))
        for key in ("actorHistoryFrames", "criticHistoryFrames", "criticTimeObs", "noVelocityObs",
                    "gripperControl", "actionScaling",
                    "successMode", "holdSteps", "liftedSuccessThreshold", "controlFrequencyLow"):
            self.assertEqual(env[key], mobile[key], key)
        self.assertTrue(env["raisedArmStart"])
        self.assertTrue(env["perception"]["enabled"])
        self.assertIsNone(env["perception"]["frontCamera"])
        self.assertLess(env["eeDeltaPositionLimit"], mobile["eeDeltaPositionLimit"])
        self.assertLess(env["eeDeltaRotationLimit"], mobile["eeDeltaRotationLimit"])
        self.assertEqual((env["eeLinearSpeedLimit"], env["eeAngularSpeedLimit"]), (.28, .50))
        self.assertEqual(env["posePrediction"]["horizons"], [.3, .6, .9])
        self.assertTrue(env["esra"]["enabled"] and env["esra"]["privilegedCritic"])
        self.assertFalse(env["esra"]["supervision"] or env["esra"]["privilegedActor"])
        margin = env["margin"]
        self.assertTrue(margin["reward"] and margin["online"] and not margin["tokens"])
        self.assertEqual((margin["reachModel"], margin["reachGoal"], margin["potential"]),
                         ("new:mlp", "position", "intercept"))
        scales = cfg["reward"]["scales"]
        self.assertEqual(scales["margin_shaping"], 1.)
        self.assertEqual(scales["pick_hold_progress"], .5)
        self.assertEqual(scales["pick_up"], 50.)
        self.assertEqual(cfg["reward"]["fixedGrasp"]["liftDistance"], .12)
        for key in ("command_reward", "action_rate", "base_approaching", "grasp_base_height"):
            self.assertEqual(scales[key], 0.)

    def test_critic_overrides_and_saved_legacy_layout(self):
        cfg, args = launch("--value_clip", "--no_critic_reward_state")
        self.assertIs(args.value_clip, True)
        self.assertIs(cfg["ppo"]["clipPredictedValues"], True)
        self.assertFalse(cfg["env"]["criticRewardStateObs"])
        with tempfile.TemporaryDirectory() as run:
            path = Path(run)
            (path / "teacher_run.json").write_text(json.dumps({"config_file": YAML.name}))
            (path / YAML.name).write_text("env: {compactTeacherObs: true, criticRewardStateObs: false}")
            cfg, args = launch("--checkpoint", str(path / "checkpoints/agent_15000.pt"))
            self.assertFalse(cfg["env"]["criticRewardStateObs"])
            self.assertFalse(cfg["env"]["perception"]["enabled"])
            self.assertFalse(cfg["env"]["raisedArmStart"])
            self.assertNotIn("eeLinearSpeedLimit", cfg["env"])
            self.assertNotIn("eeAngularSpeedLimit", cfg["env"])
            self.assertIs(args.critic_reward_state, False)

    def test_wrist_camera_and_speed_validation(self):
        with self.assertRaisesRegex(ValueError, "noVelocityObs"):
            launch("--velocity_obs")
        cfg, args = launch()
        for key, value in (("eeLinearSpeedLimit", 0.), ("eeAngularSpeedLimit", float("inf")),
                           ("raisedArmStart", "true")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                bad = config.load_cfg(YAML)
                bad["env"][key] = value
                config.validate_teacher_robot_config(bad, args)

    def test_belt_ramp_uses_planned_steps_and_eval_is_always_full_range(self):
        belt = launch("--stop_after", "24")[0]["env"]["conveyor"]
        for step, cap in ((0, .25), (12000, .375), (24000, .5), (120000, .5)):
            self.assertEqual(conveyor_speed_range(belt, step, 120000, False), (.15, cap))
            self.assertEqual(conveyor_speed_range(belt, step, 120000, True), (.15, .5))
        for settings in (dict(belt, speedRampFraction=0), {"speedRange": [.15, .5]}):
            self.assertEqual(conveyor_speed_range(settings, 0, 120000, False), (.15, .5))

    def test_invalid_fixed_grasp_settings(self):
        _, args = launch()
        for key, value in (("liftDistance", 0), ("approachMinWeight", 1.1),
                           ("approachFullDistance", .30), ("approachFadeDistance", float("nan"))):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "fixedGrasp"):
                bad = config.load_cfg(YAML)
                bad["reward"]["fixedGrasp"][key] = value
                config.validate_teacher_robot_config(bad, args)

    def test_no_guidance_control_and_single_object(self):
        cfg, args = launch("--object_name", "sugar_box", "--no_margin_reward",
                           "--no_esra_privileged_critic", "--no_reach_online", "--reach_model", "")
        self.assertEqual(args.experiment_dir, "DQ_teacher/fixed-piper-conveyor-sugar-box-ekf")
        self.assertTrue(cfg["env"]["esra"]["enabled"])
        self.assertFalse(cfg["env"]["esra"]["privilegedCritic"])
        self.assertEqual(cfg["env"]["margin"]["reachModel"], "")
        self.assertEqual(cfg["reward"]["scales"]["margin_shaping"], 0.)

    def test_invalid_belt_geometry_and_mobile_overrides(self):
        for key, value in (("speedRange", [.5, .15]), ("speedRange", [0., .5]), ("centerX", .1),
                           ("speedRampFraction", 1.1), ("initialMaxSpeed", .6), ("friction", -.5),
                           ("yawRangeDeg", [180, -180]), ("yawRangeDeg", [0, float('nan')]),
                           ("width", float("nan")), ("startYRange", [-1.5, -.6]), ("xJitter", .5)):
            env = config.load_cfg(YAML)["env"]
            env["conveyor"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                config.validate_conveyor_config(env)
        with self.assertRaisesRegex(ValueError, "Conveyor"):
            launch("--motion_level", "Level03")


if __name__ == "__main__":
    unittest.main()
