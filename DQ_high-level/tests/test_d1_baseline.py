"""CPU checks for the DQ-Net teacher baseline on D1 + Piper-L (train_teacher_d1_piper_baseline.sh).

By default the baseline is the paper's teacher with one frame and no velocity
observations (its "DQ-Net w/o vel." variant); --velocity_obs adds them. It must
differ from train_teacher_d1_piper_ekf.sh only in what the teacher observes (one
history frame, EKF forecasts off, critic progress input off) and in the methods
switched off, so the two launchers make a controlled comparison. Isaac Gym
itself is not needed.
"""

import ast
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import torch
import yaml

from test_d1_piper_gripper import METHODS as D1_METHODS
from test_teacher_gfm import Policy, Value
from utils import config
from utils.camera_model import perception_config
from utils.d1_piper_robot import load_d1_piper_spec

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "train_teacher_d1_piper_baseline.sh"
METHOD = ROOT / "train_teacher_d1_piper_ekf.sh"
FEATURES, ACTIONS, CANDIDATE_OBS = 1024, 9, 180
ROBOT = 67  # Compact D1, excluding optional base/object velocities and world pose
BASELINE_FRAME = FEATURES + ROBOT + CANDIDATE_OBS + ACTIONS  # no velocities, no EKF, no time channel
VELOCITY_FRAME = BASELINE_FRAME + 5  # --velocity_obs: robot linear velocity 3 + object relative planar 2
EKF_FRAME = FEATURES + ROBOT + 1 + 13 + CANDIDATE_OBS + ACTIONS  # time channel, 2 EKF poses + validity
TEACHER_INPUTS = {"env.criticTimeObs", "env.posePrediction.enabled"}
FRAMES = {"env.actorHistoryFrames", "env.criticHistoryFrames"}


def dry_run(script, *argv, **environment):
    env = {key: value for key, value in os.environ.items()
           if key not in ("OBJECTS", "EXPERIMENT_DIR", "NUM_ENVS", "SEED", "TIMESTEPS")}
    env.update(environment)
    env.setdefault("RUN_NAME", "run")
    return subprocess.run(["bash", str(script), "--dry-run", "--no-wandb", *argv],
                          cwd="/tmp", text=True, capture_output=True, env=env)


def launcher_args(script, *argv, **environment):
    result = dry_run(script, *argv, **environment)
    if result.returncode:
        raise AssertionError(result.stderr)
    command = next(line[len("Command: "):] for line in result.stdout.splitlines()
                   if line.startswith("Command: "))
    return config.get_params(shlex.split(command)[2:])


def resolved_config(args):
    """The configuration steps of train_multistate_DQ_teacher.get_trainer, in its order."""
    cfg = config.load_cfg(ROOT / args.cfg_file)
    config.configure_teacher_experiment(cfg, args)
    config.apply_pose_prediction_config(cfg, args)
    config.apply_velocity_obs_config(cfg, args)
    if args.critic_time_obs is not None:
        cfg["env"]["criticTimeObs"] = args.critic_time_obs
    if args.critic_reward_state is not None:
        cfg["env"]["criticRewardStateObs"] = args.critic_reward_state
    config.apply_reward_options(cfg, args)
    config.apply_margin_config(cfg, args)
    config.validate_teacher_robot_config(cfg, args)
    config.apply_esra_config(cfg, args)
    cfg["env"]["asset"]["asset_multi"] = config.select_objects(cfg["env"]["asset"]["asset_multi"],
                                                               args.object_name)
    config.apply_action_scaling_config(cfg, args)
    return cfg


def flatten(tree, prefix=""):
    if not isinstance(tree, dict):
        return {prefix: tree}
    flat = {}
    for key, value in tree.items():
        flat.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    return flat


def differing_keys(left, right):
    left, right = flatten(left), flatten(right)
    missing = object()
    return {key for key in left.keys() | right.keys() if left.get(key, missing) != right.get(key, missing)}


class BaselineLauncherTests(unittest.TestCase):
    def test_level02_conveyor_on_both_launchers(self):
        for script in (BASELINE, METHOD):
            for flags in (("--motion_level", "Level02"), ("--motion_level=Level02",)):
                with self.subTest(script=script, flags=flags):
                    args = launcher_args(script, *flags, OBJECTS="shapes")
                    env = resolved_config(args)["env"]
                    self.assertEqual(env["D1_bench_task_level"], "Level02")
                    self.assertEqual(len(env["asset"]["asset_multi"]), 45)
                    self.assertEqual(env["level02Conveyor"], dict(
                        config.level02_conveyor_config({}), robotYawTowardMotionDeg=[15., 30.]))
                    self.assertEqual(config.ee_delta_limits(env), (.02, .06))
                    self.assertEqual(env["baseCommandVelocityLimit"], .8)
                    self.assertEqual(env["actionScaling"], "normalized")

    def test_defaults_are_one_frame_without_velocities_and_every_method_off(self):
        args = launcher_args(BASELINE)
        self.assertEqual((args.object_name, args.experiment_dir, args.wandb_name),
                         ("sugar_box", "DQ_teacher/d1-piper-pick-sugar-box-dqnet", "run"))
        self.assertEqual((args.num_envs, args.timesteps, args.seed, args.motion_level),
                         (8192, 120000, 44, "Level03"))
        self.assertEqual((args.robot_profile, args.action_scaling, args.success_mode, args.sgs_mode, args.hits),
                         ("d1_piper_l", "normalized", "hold", "disabled", "off"))
        self.assertEqual((args.actor_history_frames, args.critic_history_frames), (1, 1))
        self.assertTrue(args.no_velocity_obs)
        self.assertFalse(args.velocity_obs)
        for name in ("future_pose_obs", "critic_time_obs", "critic_reward_state", "reach_online",
                     "margin_reward", "margin_tokens", "esra", "esra_supervision",
                     "esra_privileged_critic", "esra_privileged_actor"):
            with self.subTest(flag=name):
                self.assertIs(getattr(args, name), False)
        self.assertEqual(args.reach_model, "")
        env = resolved_config(args)["env"]
        self.assertEqual((env["noVelocityObs"], env["criticTimeObs"], env["criticRewardStateObs"]),
                         (True, False, False))
        self.assertFalse(env["posePrediction"]["enabled"])
        self.assertEqual((env["margin"]["reachModel"], env["margin"]["online"], env["margin"]["reward"]),
                         ("", False, False))
        self.assertFalse(env["esra"]["enabled"] or env["esra"]["supervision"] or env["esra"]["privilegedCritic"])
        self.assertEqual((env["actorHistoryFrames"], env["criticHistoryFrames"]), (1, 1))

    def test_only_the_teacher_inputs_differ_from_the_method_launcher(self):
        for objects in ("sugar_box", "all"):
            with self.subTest(objects=objects):
                baseline = launcher_args(BASELINE, OBJECTS=objects)
                method = launcher_args(METHOD, OBJECTS=objects)
                self.assertEqual(differing_keys(resolved_config(method), resolved_config(baseline)),
                                 TEACHER_INPUTS | FRAMES)
                for name in ("cfg_file", "object_name", "num_envs", "timesteps", "seed", "motion_level",
                             "roboinfo", "small_value_set_zero", "rand_control", "action_scaling",
                             "success_mode", "robot_profile", "headless", "task", "no_velocity_obs"):
                    self.assertEqual(getattr(baseline, name), getattr(method, name), name)
                self.assertTrue(baseline.experiment_dir.endswith("-dqnet"))
                self.assertTrue(method.experiment_dir.endswith("-ekf"))
        # The variants: velocities on one or both sides, and the method's frames for the baseline.
        for baseline_argv, method_argv, expected in (
                (("--velocity_obs",), (), TEACHER_INPUTS | FRAMES | {"env.noVelocityObs"}),
                (("--velocity_obs",), ("--velocity_obs",), TEACHER_INPUTS | FRAMES),
                (("--actor_history_frames", "4", "--critic_history_frames", "4"), (), TEACHER_INPUTS)):
            with self.subTest(baseline=baseline_argv, method=method_argv):
                self.assertEqual(differing_keys(resolved_config(launcher_args(METHOD, *method_argv)),
                                                resolved_config(launcher_args(BASELINE, *baseline_argv))),
                                 expected)

    def test_methods_and_other_inputs_are_rejected(self):
        for argv in (("--esra",), ("--esra_supervision",), ("--reach_model", "new:mlp"), ("--reach_online",),
                     ("--reach_goal=pose",), ("--margin_reward",), ("--no_margin_keep_tracking",),
                     ("--hits", "replay"), ("--future_pose_obs",), ("--future_pose_horizons", "0.3"),
                     ("--ekf_q_scale", "1"), ("--critic_time_obs",), ("--critic_reward_state",),
                     ("--sgs_mode", "sgs"), ("--tsil",)):
            with self.subTest(argv=argv):
                result = dry_run(BASELINE, *argv)
                self.assertEqual(result.returncode, 2)
                self.assertIn("is not part of the DQ-Net baseline", result.stderr)
                self.assertNotIn("Command:", result.stdout)

    def test_objects_history_and_environment_overrides_pass_through(self):
        args = launcher_args(BASELINE, OBJECTS="all", NUM_ENVS="60", SEED="45")
        self.assertEqual((args.object_name, args.experiment_dir, args.num_envs, args.seed),
                         ("all", "DQ_teacher/d1-piper-pick-multi-dqnet", 60, 45))
        self.assertEqual(len(resolved_config(args)["env"]["asset"]["asset_multi"]), 30)
        # Frame counts given as teacher arguments come after the default single frame.
        args = launcher_args(BASELINE, "--object_name", "mug", "--actor_history_frames", "4",
                             "--critic_history_frames", "4", EXPERIMENT_DIR="DQ_teacher/custom")
        self.assertEqual((args.object_name, args.experiment_dir), ("mug", "DQ_teacher/custom"))
        env = resolved_config(args)["env"]
        self.assertEqual((env["actorHistoryFrames"], env["criticHistoryFrames"]), (4, 4))
        self.assertEqual(dry_run(BASELINE, "--object_name").returncode, 2)

    def test_a_custom_yaml_cannot_change_the_inputs_or_switch_the_methods_on(self):
        cfg = yaml.safe_load((ROOT / "data/cfg/DQ_teacher_d1_piper.yaml").read_text())
        env = cfg["env"]
        env.update(noVelocityObs=False, criticTimeObs=True, criticRewardStateObs=True,
                   actorHistoryFrames=4, criticHistoryFrames=4)
        env["posePrediction"]["enabled"] = True
        env["margin"].update(reachModel="new:mlp", online=True, reward=True)
        env["esra"].update(enabled=True, supervision=True, privilegedCritic=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "custom.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            resolved = resolved_config(launcher_args(BASELINE, "--cfg_file", str(path)))["env"]
        self.assertEqual((resolved["noVelocityObs"], resolved["criticTimeObs"], resolved["criticRewardStateObs"]),
                         (True, False, False))
        self.assertEqual((resolved["actorHistoryFrames"], resolved["criticHistoryFrames"]), (1, 1))
        self.assertFalse(resolved["posePrediction"]["enabled"])
        self.assertEqual((resolved["margin"]["reachModel"], resolved["margin"]["online"],
                          resolved["margin"]["reward"]), ("", False, False))
        self.assertFalse(resolved["esra"]["enabled"] or resolved["esra"]["supervision"]
                         or resolved["esra"]["privilegedCritic"])


class VelocityFlagTests(unittest.TestCase):
    def test_flags_override_the_yaml_and_contradict_each_other(self):
        for flags, expected in (({}, True), ({"velocity_obs": True}, False), ({"no_velocity_obs": True}, True)):
            with self.subTest(flags=flags):
                cfg = {"env": {"noVelocityObs": True}}
                args = SimpleNamespace(**dict({"velocity_obs": False, "no_velocity_obs": False}, **flags))
                self.assertEqual(config.apply_velocity_obs_config(cfg, args), not expected)
                self.assertEqual(cfg["env"]["noVelocityObs"], expected)
        self.assertTrue(config.apply_velocity_obs_config({"env": {}}, config.get_params([])))
        with self.assertRaisesRegex(ValueError, "contradict"):
            config.apply_velocity_obs_config({"env": {}}, config.get_params(["--velocity_obs", "--no_velocity_obs"]))

    def test_both_launchers_remove_velocities_unless_asked_to_keep_them(self):
        for script in (METHOD, BASELINE):
            with self.subTest(script=script.name):
                args = launcher_args(script)
                self.assertTrue(args.no_velocity_obs and not args.velocity_obs)
                self.assertTrue(resolved_config(args)["env"]["noVelocityObs"])
                args = launcher_args(script, "--velocity_obs")
                self.assertTrue(args.velocity_obs and not args.no_velocity_obs)
                self.assertFalse(resolved_config(args)["env"]["noVelocityObs"])
                # An explicit --no_velocity_obs repeats the default; with --velocity_obs it contradicts.
                self.assertTrue(resolved_config(launcher_args(script, "--no_velocity_obs"))["env"]["noVelocityObs"])
                with self.assertRaisesRegex(ValueError, "contradict"):
                    resolved_config(launcher_args(script, "--velocity_obs", "--no_velocity_obs"))

    def test_evaluation_restores_the_runs_velocity_and_frame_choices(self):
        path = ROOT / "train_multistate_DQ_teacher.py"
        node = next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "restore_eval_arguments")
        namespace = {"Path": Path, "json": json, "saved_history_frames": config.saved_history_frames}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
        # A --velocity_obs run with the method's frames, then a default baseline run;
        # the evaluation flags contradict each run and are replaced by its own.
        for velocity, frames, evaluation_flags in (
                (True, 4, ["--no_velocity_obs", "--critic_time_obs"]),
                (False, 1, ["--velocity_obs", "--critic_time_obs",
                            "--actor_history_frames", "4", "--critic_history_frames", "4"])):
            with self.subTest(velocity=velocity, frames=frames), tempfile.TemporaryDirectory() as directory:
                run = Path(directory)
                (run / "checkpoints").mkdir()
                checkpoint = run / "checkpoints/agent_24.pt"
                checkpoint.touch()
                (run / "teacher_run.json").write_text(json.dumps({"arguments": {
                    "velocity_obs": velocity, "no_velocity_obs": not velocity, "critic_time_obs": False,
                    "actor_history_frames": frames, "critic_history_frames": frames}}))
                args = config.get_params(["--checkpoint", str(checkpoint), *evaluation_flags])
                namespace["restore_eval_arguments"](args)
                self.assertEqual((args.velocity_obs, args.no_velocity_obs, args.critic_time_obs),
                                 (velocity, not velocity, False))
                self.assertEqual((args.actor_history_frames, args.critic_history_frames), (frames, frames))
                cfg = {"env": {"noVelocityObs": True}}
                self.assertEqual(config.apply_velocity_obs_config(cfg, args), velocity)


def observation_size_classes():
    """B1Z1Base -> B1Z1PickMulti -> D1PiperPickMulti, each with only its real
    _setup_obs_and_action_info (no Isaac Gym)."""
    def method(path, cls, name="_setup_obs_and_action_info"):
        tree = ast.parse((ROOT / path).read_text())
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
        return next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name)

    def class_def(name, base, body):
        bases = [ast.Name(id=base, ctx=ast.Load())] if base else []
        return ast.ClassDef(name=name, bases=bases, keywords=[], body=[body], decorator_list=[])

    module = ast.Module(body=[class_def("Base", None, method("envs/b1z1_base.py", "B1Z1Base")),
                              class_def("Pick", "Base", method("envs/b1z1_pickmulti.py", "B1Z1PickMulti")),
                              class_def("D1", "Pick", method("envs/d1_piper_pickmulti.py", "D1PiperPickMulti"))],
                        type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"CRITIC_REWARD_STATE_NAMES": (), "perception_config": perception_config}
    exec(compile(module, "observation_size_classes", "exec"), namespace)
    return namespace["D1"]


class BaselineObservationLayoutTests(unittest.TestCase):
    def frame_width(self, cfg):
        env = observation_size_classes()()
        env.cfg = {"env": dict(cfg["env"])}
        env.no_feature, env.num_features, env.use_roboinfo = False, FEATURES, True
        env.floating_base = env.pitch_control = env.enable_camera = False
        env.arm_orientation_representation = cfg["env"]["armOrientationRepresentation"]
        env._setup_obs_and_action_info()
        return env

    def test_environment_bookkeeping_matches_the_baseline_frame(self):
        for argv, width, velocities in (((), BASELINE_FRAME, 0), (("--velocity_obs",), VELOCITY_FRAME, 5)):
            with self.subTest(argv=argv):
                baseline = self.frame_width(resolved_config(launcher_args(BASELINE, *argv)))
                self.assertEqual(baseline.cfg["env"]["numObservations"], width)
                self.assertEqual(baseline.static_feature_size, FEATURES)
                self.assertEqual((baseline.num_velocity_obs, baseline.num_future_pose_obs), (velocities, 0))
                self.assertIsNone(baseline.critic_time_obs_index)
        method = self.frame_width(resolved_config(launcher_args(METHOD)))
        self.assertEqual(method.cfg["env"]["numObservations"], EKF_FRAME)
        old_cfg = resolved_config(launcher_args(METHOD))
        old_cfg["env"].pop("compactTeacherObs")
        legacy = self.frame_width(old_cfg)
        self.assertEqual(legacy.static_feature_size, 0)
        self.assertEqual(legacy.cfg["env"]["numObservations"], EKF_FRAME + 7)

    def test_d1_robot_observation_puts_the_velocities_before_the_world_pose(self):
        count = 2
        root = torch.zeros(count, 13)
        root[:, 6] = 1.
        root[:, 7:10] = torch.tensor([.3, -.1, .02])
        cube = root.clone()
        cube[:, 7:10] = torch.tensor([.5, .2, 0.])
        env = SimpleNamespace(num_envs=count, device="cpu", robot_spec=load_d1_piper_spec(),
                              arm_orientation_representation="rotation6d", compact_teacher_obs=True,
                              robot_joint_order=torch.arange(24), _dof_pos=torch.zeros(count, 24),
                              _dof_vel=torch.zeros(count, 24), _robot_root_states=root, _cube_root_states=cube,
                              ee_pos=torch.zeros(count, 3), ee_orn=root[:, 3:7].clone(),
                              commands=torch.zeros(count, 3), curr_ee_goal_cart=torch.zeros(count, 3),
                              curr_ee_goal_orn_quat=root[:, 3:7].clone(), base_yaw_quat=root[:, 3:7].clone(),
                              num_velocity_obs=5)
        obs = D1_METHODS["_compute_robot_obs"](env, torch.arange(count))
        self.assertEqual(obs.shape, (count, ROBOT + 5 + 6))
        torch.testing.assert_close(obs[:, -11:-8], root[:, 7:10])          # robot linear velocity
        torch.testing.assert_close(obs[:, -8:-6], torch.tensor([.2, .3]).expand(count, -1))  # object - robot, planar
        env.num_velocity_obs = 0
        self.assertEqual(D1_METHODS["_compute_robot_obs"](env, torch.arange(count)).shape, (count, ROBOT + 6))

    def test_gfm_actor_and_critic_accept_the_baseline_layouts(self):
        torch.manual_seed(0)
        batch = 5
        # The default, --velocity_obs, and the method's 4 frames.
        for frames, width in ((1, BASELINE_FRAME), (1, VELOCITY_FRAME), (4, BASELINE_FRAME)):
            with self.subTest(frames=frames, width=width):
                kwargs = dict(num_future_pose_obs=0, actor_history_frames=frames, critic_history_frames=frames,
                              static_feature_size=FEATURES)
                stacked = FEATURES + frames * (width - FEATURES)
                policy = Policy(stacked, ACTIONS, "cpu", FEATURES, 128, None, None, None,
                                action_scaling="normalized", **kwargs)
                critic = Value(stacked, ACTIONS, "cpu", FEATURES, 128, None, None, None, **kwargs)
                # DQ-Net's GFM query: object features (128) and the current object pose (6), Linear(134 -> 64).
                self.assertEqual((policy.query_proj.in_features, policy.query_proj.out_features), (134, 64))
                # One shared encoding with a separate GFM readout per frame.
                actor_frame = width - FEATURES - CANDIDATE_OBS + 6
                for model in (policy, critic):
                    self.assertEqual(model.net[0].in_features, frames * actor_frame + 128)
                states = torch.randn(batch, stacked)
                actions, _, _ = policy.compute({"states": states}, role="policy")
                values, _ = critic.compute({"states": states}, role="value")
                self.assertEqual((tuple(actions.shape), tuple(values.shape)), ((batch, ACTIONS), (batch, 1)))
                self.assertTrue(torch.isfinite(actions).all() and torch.isfinite(values).all())

    def test_shorter_network_reads_static_prefix_and_only_its_newest_frames(self):
        torch.manual_seed(44)
        width = BASELINE_FRAME - FEATURES
        states = torch.randn(2, 3, FEATURES + 4 * width)
        newest = torch.cat((states[..., :FEATURES], states[..., -width:]), dim=-1)
        for cls, role, counts in ((Policy, "policy", (1, 4)), (Value, "value", (4, 1))):
            model = cls(states.size(-1), ACTIONS, "cpu", FEATURES, 128, None, None, None,
                        actor_history_frames=counts[0], critic_history_frames=counts[1],
                        static_feature_size=FEATURES)
            reference = cls(newest.size(-1), ACTIONS, "cpu", FEATURES, 128, None, None, None,
                            static_feature_size=FEATURES)
            reference.load_state_dict(model.state_dict())
            torch.testing.assert_close(model.compute({"states": states}, role)[0],
                                       reference.compute({"states": newest}, role)[0])


if __name__ == "__main__":
    unittest.main()
