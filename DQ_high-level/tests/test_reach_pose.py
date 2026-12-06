"""6D T (env.margin.reachGoal = pose; doc ESRA-v2 section 4.1, second stage).

T(s, g) with g = the EE pose (position and 6D rotation in the query frame): the
floor adds the turning time, the hindsight labels use the EE pose reached later,
and the interception search queries each candidate's TCP rotation, either way
about its approach axis. Runs on CPU without Isaac Gym.
"""

import math
import tempfile
from pathlib import Path
import unittest

import torch
import yaml

from test_margin import FakeD1Env
from test_sgs_env import quat_from_euler_xyz
from modules import esra as E
from modules import reachability as R
from utils import config as config_utils

ROOT = Path(__file__).resolve().parents[1]
D1_STATE = R.reach_state_dim(2, "rotation6d")
D1_NAMES = R.reach_state_names("rotation6d")


def axis_rotation(axis, angle):
    """Rotation matrices [N, 3, 3] about a fixed axis ('x' or 'z')."""
    angle = torch.as_tensor(angle, dtype=torch.float32).reshape(-1)
    zero, one = torch.zeros_like(angle), torch.ones_like(angle)
    c, s = torch.cos(angle), torch.sin(angle)
    rows = ((one, zero, zero, zero, c, -s, zero, s, c) if axis == "x"
            else (c, -s, zero, s, c, zero, zero, zero, one))
    return torch.stack(rows, -1).reshape(-1, 3, 3)


def d1_limits(rotation=.1):
    return R.reach_limits_for(.05, rotation, base_speed=.8, arm_offset=.2, arm_reach=1.)


def pose_state(count, rotation=None):
    """D1 reach states with the EE at the query origin and the given EE rotation."""
    state = torch.zeros(count, D1_STATE)
    rotation = torch.eye(3).expand(count, 3, 3) if rotation is None else rotation
    state[:, 3:9] = R.matrix_to_6d(rotation)
    return state


def pose_goals(positions, rotations):
    return torch.cat((positions, R.matrix_to_6d(rotations)), dim=-1)


# ------------------------------------------------------------------------- core
class PoseCoreTests(unittest.TestCase):
    def test_rotation_angle_is_accurate_up_to_pi(self):
        for angle in (0., 1e-4, .5, math.pi / 2, math.pi - 1e-4, math.pi):
            for axis in ("x", "z"):
                with self.subTest(angle=angle, axis=axis):
                    self.assertAlmostEqual(R.rotation_angle(axis_rotation(axis, angle)).item(), angle, places=5)
        generator = torch.Generator().manual_seed(0)
        first, second = (R.matrix_from_6d(torch.randn(16, 6, generator=generator)) for _ in range(2))
        relative = first.transpose(-1, -2) @ second
        trace = relative.diagonal(dim1=-2, dim2=-1).sum(-1)
        torch.testing.assert_close(R.rotation_angle(relative), torch.acos(((trace - 1) / 2).clamp(-1, 1)),
                                   atol=1e-4, rtol=0)

    def test_wrist_speed_follows_the_rotation_increment_only_for_pose(self):
        self.assertAlmostEqual(R.reach_limits_for(.05).wrist_speed, R.ReachLimits.wrist_speed)
        self.assertAlmostEqual(R.reach_limits_for(.05, .1).wrist_speed, .75 * .1 / .06)
        self.assertAlmostEqual(R.reach_limits_for(.02, .06).wrist_speed, .75)
        # sqrt(3) axes x 0.06 rad per ~0.14 s step, like arm_speed's 0.02 m.
        self.assertAlmostEqual(R.ReachLimits.wrist_speed, math.sqrt(3) * .06 / .14, places=1)

    def test_floor_and_analytic_estimate_add_the_turning_time(self):
        limits = d1_limits()
        state = pose_state(1)
        # At the EE's position, turned by 90 deg about x; and 0.3 m ahead, not turned.
        goals = pose_goals(torch.tensor([[0., 0., 0.], [.3, 0., 0.]]),
                           torch.cat((axis_rotation("x", math.pi / 2), torch.eye(3)[None])))[None]
        model = R.TimeToReach(D1_STATE, kind="analytic", limits=limits, goal="pose")
        floor = model.lower_bound(state, goals)[0]
        turning = (math.pi / 2) / (limits.wrist_speed + limits.yaw_rate)
        self.assertAlmostEqual(floor[0].item(), turning, places=5)
        position_floor = R.physical_lower_bound(state[:, :3], goals[..., :3], limits)[0]
        self.assertAlmostEqual(floor[1].item(), position_floor[1].item(), places=6)
        estimate = model(state, goals)[0]
        self.assertAlmostEqual(estimate[0].item(), (math.pi / 2) / limits.wrist_speed, places=5)
        self.assertAlmostEqual(estimate[1].item(), .3 / limits.arm_speed, places=5)

    def test_learned_pose_models_respect_the_floor_and_the_goal_width(self):
        generator = torch.Generator().manual_seed(1)
        state = torch.randn(4, D1_STATE, generator=generator)
        goals = pose_goals(torch.randn(4, 5, 3, generator=generator),
                           R.matrix_from_6d(torch.randn(4, 5, 6, generator=generator)))
        for kind in ("mlp", "quasimetric"):
            with self.subTest(kind=kind):
                model = R.TimeToReach(D1_STATE, kind=kind, hidden=32, latent=16, limits=d1_limits(), goal="pose")
                times = model(state, goals)
                self.assertEqual(times.shape, (4, 5))
                self.assertTrue(bool((times >= model.lower_bound(state, goals) - 1e-6).all()))
                with self.assertRaisesRegex(ValueError, r"\[N, G, 9\]"):
                    model(state, goals[..., :3])
        with self.assertRaisesRegex(ValueError, r"\[N, G, 3\]"):
            R.TimeToReach(D1_STATE)(state, goals)
        with self.assertRaisesRegex(ValueError, "state_dim"):
            R.TimeToReach(6, goal="pose")
        with self.assertRaisesRegex(ValueError, "goal"):
            R.TimeToReach(D1_STATE, goal="orientation")

    def test_save_load_and_older_files_without_a_goal(self):
        model = R.TimeToReach(D1_STATE, hidden=32, latent=16, limits=d1_limits(), goal="pose")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.pt"
            R.save_reach_model(path, model, state_names=D1_NAMES)
            loaded, _ = R.load_reach_model(path, state_names=D1_NAMES)
            self.assertEqual(loaded.config(), model.config())
            self.assertEqual(loaded.goal, "pose")
            # A file saved before 6D T: no goal and no wrist_speed.
            old = R.TimeToReach(D1_STATE, hidden=32, latent=16, limits=d1_limits(None))
            R.save_reach_model(path, old, state_names=D1_NAMES)
            payload = torch.load(path, weights_only=True)
            del payload["config"]["goal"], payload["config"]["limits"]["wrist_speed"]
            torch.save(payload, path)
            loaded, _ = R.load_reach_model(path, state_names=D1_NAMES)
            self.assertEqual((loaded.goal, loaded.limits.wrist_speed), ("position", R.ReachLimits.wrist_speed))

    def test_learner_checkpoints_from_before_6d_t_still_load(self):
        """R-online runs saved before 6D T resume and evaluate with position goals."""
        def learner(goal="position", rotation=None):
            model = R.TimeToReach(D1_STATE, hidden=32, latent=16, limits=d1_limits(rotation), goal=goal)
            return R.ReachLearner(model, 4, "cpu", window=8, max_steps=4)

        state = learner().state_dict()
        del state["config"]["goal"], state["config"]["limits"]["wrist_speed"]
        learner().load_state_dict(state)
        with self.assertRaisesRegex(ValueError, "architecture"):
            learner("pose", .1).load_state_dict(state)


# -------------------------------------------------------------------- hindsight
class PoseHindsightTests(unittest.TestCase):
    def test_goal_rotation_is_the_later_ee_rotation_in_the_start_query_frame(self):
        buffer = R.HindsightBuffer(1, window=4, state_dim=D1_STATE, device="cpu", goal="pose")
        yaws = (.3, -.4, 1.1)
        quats = [quat_from_euler_xyz(torch.tensor([.2 * i]), torch.tensor([-.1 * i]), torch.tensor([.5 * i]))
                 for i in range(3)]
        with self.assertRaisesRegex(ValueError, "ee_quat"):
            buffer.push(pose_state(1), torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1), torch.zeros(1),
                        torch.zeros(1, dtype=torch.long))
        for step in range(3):
            state = pose_state(1)
            state[:, -1] = step
            buffer.push(state, torch.zeros(1, 3), torch.zeros(1, 3), torch.tensor([yaws[step]]),
                        torch.tensor([.15 * step]), torch.zeros(1, dtype=torch.long), quats[step])
        states, goals, labels, steps = buffer.sample(500, 2, torch.arange(1), torch.Generator().manual_seed(2))
        self.assertEqual(goals.shape[-1], 9)
        for start, step, goal in zip(states[:, -1].long().tolist(), steps.tolist(), goals):
            expected = R.yaw_matrix(torch.tensor(yaws[start])).T @ R.quat_to_matrix(quats[start + step])[0]
            torch.testing.assert_close(R.matrix_from_6d(goal[3:]), expected, atol=1e-5, rtol=0)

    def test_learner_learns_turning_time_and_beats_the_analytic_estimate(self):
        """The EE turns in place about z at 0.4 rad/s: T(s, g) = angle / 0.4."""
        torch.manual_seed(5)
        num, rate, dt = 64, .4, .15
        model = R.TimeToReach(D1_STATE, kind="mlp", hidden=64, latent=32, limits=d1_limits(), goal="pose")
        learner = R.ReachLearner(model, num, "cpu", window=24, max_steps=16, batch_size=1024,
                                 learning_rate=3e-3, expectile=.3, ema_decay=.9, validation_every=8)
        base = torch.randn(num, D1_STATE) * .1
        offset = torch.rand(num) * 2 * math.pi
        for step in range(24):
            rotation = axis_rotation("z", offset + rate * dt * step)
            state = base.clone()
            state[:, :3] = 0.
            state[:, 3:9] = R.matrix_to_6d(rotation)
            quat = quat_from_euler_xyz(torch.zeros(num), torch.zeros(num), offset + rate * dt * step)
            learner.observe(state, torch.zeros(num, 3), torch.zeros(num, 3), torch.zeros(num),
                            torch.full((num,), dt * step), torch.zeros(num, dtype=torch.long), ee_quat=quat)
        for _ in range(400):
            learner.update(1)
        quality = learner.validate(4096)
        self.assertLess(quality["learned_mae"], .25)
        self.assertLess(quality["learned_mae"], quality["analytic_mae"])
        self.assertGreater(quality["rotation_floor_fraction"], .9)  # turning is the only motion
        self.assertEqual(quality["rotation_floor_above_label_fraction"], 0.)


# ----------------------------------------------------------------- interception
def fake_env(goal, symmetric=True, esra=True, **margin):
    class Env(FakeD1Env):
        def _setup_margin_obs(self):
            if esra:
                self.cfg["env"]["esra"] = {"privilegedCritic": True}
            super()._setup_margin_obs()

    settings = {"tokens": False, "reachGoal": goal, "gripperSymmetric": symmetric}
    settings.update(margin)
    return Env(1, settings)


def place_candidates(env, rotation9):
    """Candidate 9 at the EE with rotation9; candidate 4 0.1 m ahead, aligned; the rest 0.4 m ahead."""
    grasps = env.margin_grasp_in_object
    grasps[:, :, :3, :3] = torch.eye(3)
    grasps[:, :, 0, 3] = .4
    grasps[:, 4, 0, 3] = .1
    grasps[:, 9, 0, 3] = 0.
    grasps[:, 9, :3, :3] = rotation9
    env.ee_pos[:] = env._cube_root_states[:, :3]


class PoseInterceptionTests(unittest.TestCase):
    def label(self, env):
        """(c*, tau*) of the privileged search; tau* rounded to 1e-5 s (float turn of pi + pi)."""
        env._update_margins()
        return (int(env.esra_obs_buf[0, E.ESRA_LABEL["candidate"]].item()),
                round(env.margin_priv_intercept[0].item(), 5))

    def test_turning_time_changes_the_interception_candidate(self):
        turned = axis_rotation("x", math.pi / 2)[0]
        position = fake_env("position")
        place_candidates(position, turned)
        self.assertEqual(self.label(position), (9, 0.))  # positions only: the closest candidate
        pose = fake_env("pose")
        place_candidates(pose, turned)
        self.assertEqual(pose.margin_model.goal, "pose")
        candidate, tau = self.label(pose)
        self.assertEqual(candidate, 4)  # 0.1 m away beats a 90 deg wrist turn
        self.assertAlmostEqual(tau, .1 / pose.margin_model.limits.arm_speed, places=4)

    def test_a_parallel_gripper_also_counts_turned_by_pi_about_its_approach_axis(self):
        flipped = axis_rotation("z", math.pi)[0]
        symmetric = fake_env("pose")
        place_candidates(symmetric, flipped)
        self.assertEqual(self.label(symmetric), (9, 0.))
        one_way = fake_env("pose", symmetric=False)
        place_candidates(one_way, flipped)
        self.assertEqual(self.label(one_way)[0], 4)

    def test_online_pose_t_records_the_ee_orientation(self):
        env = fake_env("pose", esra=False, reachModel="new:mlp", online=True, onlineInterval=1,
                       onlineUpdates=1, onlineBatch=64, window=8, maxPairSteps=4)
        env._reset_margin_state(torch.arange(1))
        for step in range(1, 5):
            env.global_step_counter = step
            env.progress_buf += 1
            env.ee_orn[:] = quat_from_euler_xyz(torch.zeros(1), torch.zeros(1), torch.tensor([.2 * step]))
            env._margin_step_update()
        buffer = env.margin_learner.buffer
        self.assertEqual(buffer.goal, "pose")
        torch.testing.assert_close(buffer.ee_quat[buffer._slot(0), 0], env.ee_orn[0])
        self.assertGreater(env.margin_learner.updates, 0)

    def test_a_model_file_must_match_the_goal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "position.pt"
            R.save_reach_model(path, R.TimeToReach(D1_STATE, limits=d1_limits(None)), state_names=D1_NAMES)
            with self.assertRaisesRegex(ValueError, "position goals"):
                fake_env("pose", esra=False, reachModel=str(path))


# ------------------------------------------------------------------ configuration
class PoseConfigurationTests(unittest.TestCase):
    def test_defaults_cli_and_unported_features(self):
        cfg = config_utils.load_cfg(ROOT / "data/cfg/DQ_teacher_d1_piper.yaml")
        self.assertEqual(cfg["env"]["margin"]["reachGoal"], "position")
        self.assertIs(cfg["env"]["margin"]["gripperSymmetric"], True)
        self.assertEqual(config_utils.validate_margin_config({})["reachGoal"], "position")
        settings = config_utils.apply_margin_config(
            cfg, config_utils.get_params(["--reach_model", "new:mlp", "--reach_online", "--reach_goal", "pose"]))
        self.assertEqual(settings["reachGoal"], "pose")
        for margin, message in (({"reachGoal": "pose", "hits": "log"}, "HITS"),
                                ({"reachGoal": "pose", "curriculum": "prior"}, "curriculum"),
                                ({"reachGoal": "orientation"}, "reachGoal"),
                                ({"gripperSymmetric": "yes"}, "gripperSymmetric")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                config_utils.validate_margin_config({"margin": dict(margin, reachModel="analytic")})

    def test_yaml_lists_every_margin_key(self):
        cfg = yaml.safe_load((ROOT / "data/cfg/DQ_teacher_d1_piper.yaml").read_text())
        self.assertEqual(set(cfg["env"]["margin"]) - set(config_utils.MARGIN_DEFAULTS), set())
        self.assertIn("reachGoal", cfg["env"]["margin"])


if __name__ == "__main__":
    unittest.main()
