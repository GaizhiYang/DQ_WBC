"""Simulated D435 perception (env.perception): settings, mounts, tracker and EKF bridging.

The settings, the default mounts' geometry and the command-line overrides need
neither torch nor Isaac Gym. The tracker, the EKF query-time offsets and the
critic-only true pose need torch (and skrl for the teacher models); those tests
are skipped without them.
"""

import contextlib
import importlib.util
import io
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tests"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from utils import camera_model as C  # noqa: E402
from utils.config import apply_perception_config, get_params  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_SKRL = HAS_TORCH and importlib.util.find_spec("skrl") is not None


def sees(camera, points, parent_position=(0., 0., 0.), parent_quaternion=(0., 0., 0., 1.)):
    """Visibility of points [n, 3] for a camera on a parent at the given world pose."""
    points = np.asarray(points, dtype=float)
    position = np.broadcast_to(np.asarray(parent_position, dtype=float), points.shape)
    quaternion = np.broadcast_to(np.asarray(parent_quaternion, dtype=float), points.shape[:-1] + (4,))
    return C.in_frustum(C.camera_coordinates(points, position, quaternion, camera), camera).tolist()


def config(**perception):
    return C.perception_config({"perception": perception})


class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        settings = C.perception_config({})
        self.assertFalse(settings["enabled"])
        self.assertTrue(settings["inHandTracking"] and settings["criticTruePose"])
        self.assertEqual((settings["lostTimeout"], settings["stalenessClip"], settings["startMarginDeg"]),
                         (1.5, 1.5, 2.))
        self.assertEqual(settings["frontCamera"], {"position": [.39, 0., .05], "rpyDeg": [0., -10., 0.],
                                                   "fovDeg": [69., 42.], "rangeM": [.3, 3.]})
        self.assertEqual(settings["wristCamera"], {"enabled": True, "position": [.065, 0., -.13],
                                                   "rpyDeg": [-90., -90., 0.], "fovDeg": [69., 42.],
                                                   "rangeM": [.18, 1.5]})
        self.assertEqual(C.perception_config({"perception": None}), settings)

    def test_partial_overrides_keep_the_other_defaults(self):
        settings = config(enabled=True, lostTimeout=1, frontCamera={"rpyDeg": [0, -5, 0]})
        self.assertTrue(settings["enabled"])
        self.assertIsInstance(settings["lostTimeout"], float)
        self.assertEqual(settings["lostTimeout"], 1.)
        self.assertEqual(settings["frontCamera"]["rpyDeg"], [0., -5., 0.])
        self.assertEqual(settings["frontCamera"]["position"], [.39, 0., .05])
        self.assertTrue(settings["wristCamera"]["enabled"])
        # Results never alias the module defaults.
        settings["frontCamera"]["position"][0] = 9.
        self.assertEqual(C.FRONT_CAMERA_DEFAULTS["position"][0], .39)
        self.assertEqual(C.perception_config({})["frontCamera"]["position"][0], .39)

    def test_invalid_settings(self):
        for perception in (["enabled"], {"fps": 30}, {"enabled": 1}, {"inHandTracking": "yes"},
                           {"lostTimeout": -1}, {"lostTimeout": float("nan")}, {"lostTimeout": True},
                           {"stalenessClip": 0}, {"startMarginDeg": 34.5}, {"frontCamera": {"fovDeg": [180, 42]}},
                           {"frontCamera": {"rangeM": [1., .5]}}, {"frontCamera": {"position": [0, 0]}},
                           {"frontCamera": {"enabled": False}}, {"wristCamera": {"enabled": "no"}},
                           {"wristCamera": []}, {"wristCamera": {"zoom": 2}}):
            with self.subTest(perception=perception), self.assertRaises(ValueError):
                C.perception_config({"perception": perception})

    def test_repository_yaml_matches_the_code_defaults(self):
        cfg = yaml.safe_load((ROOT / "data/cfg/DQ_teacher_d1_piper.yaml").read_text())
        self.assertEqual(C.perception_config(cfg["env"]), C.perception_config({}))
        self.assertEqual(cfg["reward"]["scales"]["object_invisible"], 0.)

    def test_fixed_wrist_rejects_bypasses(self):
        for override in ({"perception": {"wristCamera": {"enabled": False}}},
                         {"perception": {"inHandTracking": True}}, {"perception": {"criticTruePose": True}},
                         {"noVelocityObs": False}, {"esra": {"privilegedActor": True}}):
            cfg = {"env": {"robotProfile": "fixed_piper_l", **override}}
            with self.subTest(override=override), self.assertRaises(ValueError):
                apply_perception_config(cfg, get_params(["--perception"]))


class MountGeometryTests(unittest.TestCase):
    """Default D435 mounts; positions relative to the robot root or the TCP."""

    def setUp(self):
        self.front, self.wrist = C.cameras_from_perception(C.perception_config({}))

    def test_front_camera_covers_table_objects_from_about_0_8_m(self):
        # Object origins sit 0.05-0.28 m above the root (table top 0.5-0.6 m, root about 0.45 m).
        self.assertEqual(sees(self.front, [[.8, 0., .28], [.8, 0., .05], [2.5, 0., .15], [3.3, 0., .05]]),
                         [True] * 4)
        # Too close (and too high), too close, beyond 3 m depth, 59 deg off the axis.
        self.assertEqual(sees(self.front, [[.6, 0., .28], [.65, 0., .05], [3.6, 0., .05], [1., 1., .1]]),
                         [False] * 4)
        # Tilting up 10 deg is what keeps a high object in view near 1 m.
        level = C.make_camera("base", (.39, 0., .05), (0., 0., 0.), (69., 42.), (.3, 3.))
        self.assertEqual(sees(level, [[.8, 0., .28], [1.1, 0., .28]]), [False, True])

    def test_wrist_camera_sees_ahead_of_the_jaws_but_not_at_the_tcp(self):
        # TCP frame: +z approach, y jaw-closing axis; the camera is 0.065 m along x, 0.13 m behind.
        self.assertEqual(sees(self.wrist, [[0., 0., .10], [0., 0., 1.2], [0., .05, .10], [.10, 0., .10]]),
                         [True] * 4)
        # At the TCP and 4 cm ahead (inside the 0.18 m minimum depth), beyond 1.5 m, behind,
        # too far along the jaw axis (vertical FOV) or to the far side of x (horizontal FOV).
        self.assertEqual(sees(self.wrist, [[0., 0., 0.], [0., 0., .04], [0., 0., 1.5], [0., 0., -.3],
                                           [0., .12, .10], [-.15, 0., .10]]), [False] * 6)
        down = (1., 0., 0., 0.)  # pi about x: the approach axis points down
        self.assertEqual(sees(self.wrist, [[0., 0., .65], [0., 0., .78], [.3, 0., .2]], (0., 0., .8), down),
                         [True, False, True])

    def test_start_margin_shrinks_the_horizontal_fov(self):
        coordinates = (np.array([1.]), np.array([math.tan(math.radians(33.5))]), np.array([0.]))
        self.assertEqual(C.in_frustum(coordinates, self.front).tolist(), [True])
        self.assertEqual(C.in_frustum(coordinates, self.front, 2.).tolist(), [False])

    def test_disabled_wrist_camera(self):
        front, wrist = C.cameras_from_perception(config(wristCamera={"enabled": False}))
        self.assertIsNone(wrist)
        self.assertEqual(front["parent"], "base")

    def test_fixed_wrist_sees_incoming_belt_and_tcp_after_an_unseen_start(self):
        from utils.d1_piper_robot import load_fixed_piper_spec

        cfg = yaml.safe_load((ROOT / "data/cfg/DQ_teacher_fixed_piper.yaml").read_text())
        settings = apply_perception_config(cfg, get_params([]))
        self.assertTrue(settings["enabled"])
        self.assertEqual(settings["lostTimeout"], 0.)
        front, wrist = C.cameras_from_perception(settings)
        self.assertIsNone(front)
        self.assertEqual(wrist["fov_deg"], (69., 42.))
        self.assertEqual(sees(wrist, [[0., 0., 0.]]), [True])  # grasp at TCP, in working depth range
        env = cfg["env"]
        spec = load_fixed_piper_spec(raised_start=env["raisedArmStart"])
        tcp_rotation = C.rpy_matrix(np.degrees(spec.initial_ee_rpy))
        belt = env["conveyor"]
        heights = [asset["height"] for asset in env["asset"]["asset_multi"].values()]
        # The belt moves along +Y. Check both lateral extremes and both height extremes.
        for dx in (-belt["xJitter"], belt["xJitter"]):
            for height in (min(heights), max(heights)):
                ys = [*belt["startYRange"], -.5, 0., .5]
                points = np.array([[belt["centerX"] + dx, y, height] for y in ys])
                local = (points - spec.initial_ee_position) @ tcp_rotation
                with self.subTest(dx=dx, height=height):
                    self.assertEqual(sees(wrist, local), [False, False, True, True, False])


class CommandLineTests(unittest.TestCase):
    def test_flags_override_the_yaml_and_are_stored_back(self):
        cfg = {"env": {"robotProfile": "d1_piper_l", "perception": {"enabled": False, "lostTimeout": 1.5}},
               "reward": {"scales": {"object_invisible": 0.}}}
        args = get_params(["--perception", "--perception_lost_timeout", "1.0",
                           "--perception_invisible_penalty", "0.05"])
        settings = apply_perception_config(cfg, args)
        self.assertTrue(settings["enabled"])
        self.assertEqual(settings["lostTimeout"], 1.)
        self.assertEqual(cfg["env"]["perception"], settings)  # the run's saved YAML holds the result
        self.assertEqual(cfg["reward"]["scales"]["object_invisible"], -.05)

    def test_without_flags_the_yaml_decides(self):
        self.assertIsNone(get_params([]).perception)
        cfg = {"env": {"robotProfile": "d1_piper_l", "perception": {"enabled": True}},
               "reward": {"scales": {"object_invisible": -.1}}}
        self.assertTrue(apply_perception_config(cfg, get_params([]))["enabled"])
        self.assertEqual(cfg["reward"]["scales"]["object_invisible"], -.1)
        self.assertFalse(apply_perception_config(cfg, get_params(["--no_perception"]))["enabled"])
        # Older YAMLs without the block stay on ground truth.
        cfg = {"env": {"robotProfile": "b1z1"}, "reward": {"scales": {}}}
        self.assertFalse(apply_perception_config(cfg, get_params([]))["enabled"])

    def test_errors(self):
        for argv, profile in ((["--perception"], "b1z1"), (["--perception_invisible_penalty", "-1"], "d1_piper_l"),
                              (["--perception_lost_timeout", "-1"], "d1_piper_l")):
            cfg = {"env": {"robotProfile": profile}, "reward": {"scales": {}}}
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                apply_perception_config(cfg, get_params(argv))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            get_params(["--perception", "--no_perception"])


@unittest.skipUnless(HAS_TORCH, "the tracker needs torch")
class TrackerTests(unittest.TestCase):
    def setUp(self):
        import torch
        from utils.perception import PerceptionTracker

        self.torch, self.Tracker = torch, PerceptionTracker
        self.pose = torch.tensor([[.5, 0., .1, 0., 0., 0., 1.]]).repeat(3, 1)
        self.no = torch.zeros(3, dtype=torch.bool)

    def test_dropout_age_staleness_and_loss(self):
        torch = self.torch
        tracker = self.Tracker(3, "cpu", config(enabled=True, lostTimeout=.5, stalenessClip=1.))
        tracker.reset(torch.arange(3), self.pose, 10.)
        self.assertTrue(tracker.measured.all())
        front = torch.tensor([True, False, False])
        holding = torch.tensor([False, False, True])
        moved = self.pose.clone()
        moved[:, 0] += .1
        # Without an EKF the last measurement bridges the dropout.
        measured = tracker.update(10.2, moved, front, self.no, holding)
        self.assertEqual(measured.tolist(), [True, False, True])  # environment 2: in-hand tracking
        np.testing.assert_allclose(tracker.age.numpy(), [0., .2, 0.], atol=1e-6)
        np.testing.assert_allclose(tracker.estimate[:, 0].numpy(), [.6, .5, .6], atol=1e-6)
        np.testing.assert_allclose(tracker.staleness().squeeze(1).numpy(), [0., .2, 0.], atol=1e-6)
        np.testing.assert_allclose(tracker.staleness(torch.tensor([1])).numpy(), [[.2]], atol=1e-6)
        self.assertFalse(tracker.lost().any())
        tracker.update(10.8, moved, front, self.no, self.no)
        np.testing.assert_allclose(tracker.age.numpy(), [0., .8, .6], atol=1e-6)
        self.assertEqual(tracker.lost().tolist(), [False, True, True])
        tracker.update(11.5, moved, front, self.no, self.no)
        np.testing.assert_allclose(tracker.staleness().squeeze(1).numpy(), [0., 1., 1.], atol=1e-6)  # clipped
        # A new episode is acquired at its reset; the others keep their state.
        tracker.reset(torch.tensor([1]), self.pose[:1], 11.5)
        self.assertEqual(tracker.measured.tolist(), [True, True, False])
        self.assertEqual(tracker.age.tolist()[:2], [0., 0.])
        np.testing.assert_allclose(tracker.estimate[1].numpy(), self.pose[0].numpy())

    def test_in_hand_tracking_off_and_no_timeout(self):
        torch = self.torch
        tracker = self.Tracker(3, "cpu", config(enabled=True, inHandTracking=False, lostTimeout=0))
        tracker.reset(torch.arange(3), self.pose, 0.)
        tracker.update(5., self.pose, self.no, self.no, torch.ones(3, dtype=torch.bool))
        self.assertFalse(tracker.measured.any())
        self.assertFalse(tracker.lost().any())  # lostTimeout 0: never

    def test_visibility_uses_both_cameras(self):
        torch = self.torch
        tracker = self.Tracker(3, "cpu", config(enabled=True))
        identity = torch.tensor([[0., 0., 0., 1.]]).repeat(3, 1)
        down = torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1)  # the approach axis points down
        objects = torch.tensor([[1.5, 0., .1], [.5, 0., .15], [-1., 0., .1]])
        front, wrist = tracker.visibility(objects, torch.zeros(3, 3), identity,
                                          torch.tensor([[.5, 0., .3]]).repeat(3, 1), down)
        self.assertEqual(front.tolist(), [True, False, False])
        self.assertEqual(wrist.tolist(), [False, True, False])

    def test_fixed_wrist_reset_and_partial_reset_require_visibility(self):
        torch = self.torch
        settings = C.perception_config({"robotProfile": "fixed_piper_l", "perception": {"enabled": True}})
        tracker = self.Tracker(3, "cpu", settings)
        self.assertTrue(tracker.wrist_only)
        self.assertFalse(tracker.measured.any())
        identity = self.pose[:, 3:]
        tcp = self.pose[:, :3]
        objects = torch.tensor([[1.5, 0., .1], [.5, 0., .1], [.5, 0., -.5]])
        front, wrist = tracker.visibility(objects, torch.zeros_like(tcp), identity, tcp, identity)
        self.assertFalse(front.any())  # a chassis camera would see the first object
        self.assertEqual(wrist.tolist(), [False, True, False])
        with self.assertRaises(ValueError):
            tracker.reset(torch.arange(3), self.pose, 0.)
        tracker.reset(torch.arange(3), self.pose, 0., wrist=wrist)
        self.assertEqual(tracker.staleness().flatten().tolist(), [1., 0., 1.])
        empty = torch.tensor([0., 0., 0., 0., 0., 0., 1.])
        torch.testing.assert_close(tracker.estimate, torch.stack([empty, self.pose[1], empty]))
        # Neither a held object nor a stray front-camera flag can bypass a missing wrist detection.
        tracker.update(3., self.pose, ~wrist, wrist, ~wrist)
        self.assertEqual(tracker.measured.tolist(), [False, True, False])
        self.assertFalse(tracker.lost().any())
        tracker.reset(torch.tensor([2, 1]), self.pose[:2], 4., wrist=torch.tensor([True, False]))
        self.assertEqual(tracker.measured.tolist(), [False, False, True])
        self.assertEqual(tracker.age.tolist(), [3., 0., 0.])
        torch.testing.assert_close(tracker.estimate, torch.stack([empty, empty, self.pose[0]]))
        torch.testing.assert_close(tracker.last_measurement, tracker.estimate)

    def test_fixed_wrist_loss_and_invalid_pose_restart_only_affected_ekfs(self):
        torch = self.torch
        from modules.pose_prediction import RollingSE3Predictor

        settings = C.perception_config({"robotProfile": "fixed_piper_l", "perception": {"enabled": True}})
        tracker = self.Tracker(3, "cpu", settings)
        predictor = RollingSE3Predictor(3, "cpu", history=3)
        seen = ~self.no
        tracker.reset(torch.arange(3), self.pose, 0., wrist=self.no)
        for k in range(1, 4):
            self.pose[:, 1] += .02
            tracker.update(.1 * k, self.pose, self.no, seen, self.no, predictor)
        self.assertTrue(predictor.valid.all())
        invalid = self.pose.clone()
        invalid[1, 0] = float("nan")
        tracker.update(.4, invalid, self.no, torch.tensor([False, True, True]), seen, predictor)
        self.assertEqual(tracker.measured.tolist(), [False, False, True])
        self.assertEqual(predictor.count.tolist(), [0, 0, 3])
        self.assertEqual(predictor.valid.tolist(), [False, False, True])
        self.assertTrue(torch.isneginf(predictor.times[:2]).all())
        empty = torch.tensor([0., 0., 0., 0., 0., 0., 1.])
        for rows in (tracker.estimate, tracker.last_measurement, predictor.future_poses):
            torch.testing.assert_close(rows[:2], empty.expand_as(rows[:2]))
        # The first fresh sample must not extrapolate from the pre-loss velocity.
        fresh = self.pose.clone()
        fresh[0, 1] = -.2
        fresh[1, 3:] = 0.  # invalid rotation despite visible position
        tracker.update(.5, fresh, self.no, seen, self.no, predictor)
        self.assertEqual(tracker.measured.tolist(), [True, False, True])
        self.assertEqual(predictor.count.tolist(), [1, 0, 3])
        torch.testing.assert_close(predictor.future_poses[0], fresh[0].expand_as(predictor.future_poses[0]))
        tracker.update(.6, self.pose, self.no, seen, self.no, predictor)
        tracker.update(.7, self.pose, self.no, seen, self.no, predictor)
        self.assertEqual(predictor.valid.tolist(), [True, False, True])

    def test_ekf_bridges_a_dropout_from_the_current_time(self):
        torch = self.torch
        from modules.pose_prediction import RollingSE3Predictor

        def pose(t):  # 0.2 m/s along x
            return torch.tensor([[.5 + .2 * t, 0., .1, 0., 0., 0., 1.]])

        predictor = RollingSE3Predictor(1, "cpu", history=5, horizons=(.3, .6))
        tracker = self.Tracker(1, "cpu", config(enabled=True))
        ids, seen = torch.arange(1), torch.ones(1, dtype=torch.bool)
        # As the env's reset: the predictor is seeded with the reset pose, then the tracker acquires it.
        predictor.reset(ids)
        predictor.push(pose(0.), 0., ids)
        tracker.reset(ids, pose(0.), 0.)
        for k in range(1, 5):
            tracker.update(.1 * k, pose(.1 * k), seen, ~seen, ~seen, predictor)
        self.assertTrue(predictor.valid.all())
        for k in range(5, 8):  # a 0.3 s dropout
            tracker.update(.1 * k, pose(.1 * k), ~seen, ~seen, ~seen, predictor)
        self.assertAlmostEqual(tracker.age.item(), .3, places=5)
        torch.testing.assert_close(tracker.estimate, predictor.current_poses)
        self.assertAlmostEqual(tracker.estimate[0, 0].item(), pose(.7)[0, 0].item(), delta=5e-3)
        # Forecast horizons count from the current time, not from the last measurement.
        self.assertAlmostEqual(predictor.future_poses[0, 0, 0].item(), pose(1.)[0, 0].item(), delta=5e-3)
        self.assertAlmostEqual(predictor.future_poses[0, 1, 0].item(), pose(1.3)[0, 0].item(), delta=5e-3)
        # The history holds only measurements: no extrapolated pose was pushed.
        np.testing.assert_allclose(predictor.times[0].numpy(), [0., .1, .2, .3, .4], atol=1e-12)
        tracker.update(.8, pose(.8), seen, ~seen, ~seen, predictor)
        self.assertEqual(tracker.age.item(), 0.)
        torch.testing.assert_close(tracker.estimate, pose(.8))


@unittest.skipUnless(HAS_TORCH, "the EKF needs torch")
class QueryTimeTests(unittest.TestCase):
    def test_offsets_shift_the_estimate_and_the_horizons(self):
        import torch
        from modules.pose_prediction import RollingSE3Predictor

        predictor = RollingSE3Predictor(2, "cpu", history=5, horizons=(.3, .6), dtype=torch.float64)
        for k in range(5):
            t = .1 * k
            pose = torch.tensor([[.5 + .2 * t, .1 * t, .1, 0., 0., math.sin(.25 * t), math.cos(.25 * t)]],
                                dtype=torch.float64).repeat(2, 1)
            predictor.push(pose, t)
        plain, valid = predictor.predict()
        plain = plain.clone()
        self.assertTrue(valid.all())
        torch.testing.assert_close(predictor.current_poses, pose)  # without offsets: the last measurement
        predictor.predict(torch.tensor([0., .3], dtype=torch.float64))
        torch.testing.assert_close(predictor.future_poses[0], plain[0])
        # 0.3 s after the last measurement: the estimate is the 0.3 s forecast and the
        # first horizon (0.3 s from now) is the 0.6 s forecast.
        torch.testing.assert_close(predictor.current_poses[1], plain[1, 0], rtol=0, atol=1e-9)
        torch.testing.assert_close(predictor.future_poses[1, 0], plain[1, 1], rtol=0, atol=1e-9)

    def test_short_history_keeps_the_last_measurement(self):
        import torch
        from modules.pose_prediction import RollingSE3Predictor

        predictor = RollingSE3Predictor(1, "cpu", history=5)
        pose = torch.tensor([[.5, 0., .1, 0., 0., 0., 1.]])
        predictor.push(pose, 0.)
        predictor.push(pose + torch.tensor([[.02, 0., 0., 0., 0., 0., 0.]]), .1)
        _, valid = predictor.predict(torch.tensor([.5]))
        self.assertFalse(valid.any())
        torch.testing.assert_close(predictor.current_poses[0, 0], torch.tensor(.52))


@unittest.skipUnless(HAS_SKRL, "the teacher models need torch and skrl")
class CriticTruthTests(unittest.TestCase):
    """The true object pose (env.perception.criticTruePose) reaches the critic only."""

    features, body, future, temporal, actions, grasps = 16, 24, 13, 2, 9, 180

    def state(self, truth=None, batch=3):
        import torch

        generator = torch.Generator().manual_seed(7)
        parts = [torch.randn(batch, width, generator=generator) * .3 for width in (self.features, self.body)]
        if truth is not None:
            parts.append(torch.full((batch, 6), float(truth)))
        parts += [torch.randn(batch, width, generator=generator) * .3
                  for width in (self.future, self.temporal, self.grasps, self.actions)]
        return torch.cat(parts, dim=-1)

    def model(self, cls, width, truth=False):
        import torch

        torch.manual_seed(5)
        kwargs = {"num_future_pose_obs": self.future, "num_tsil_obs": self.temporal}
        if truth:
            kwargs.update(critic_truth_index=-(self.actions + self.grasps + self.temporal + self.future + 6),
                          critic_truth_width=6)
        return cls(width, self.actions, "cpu", self.features, 128, None, None, None, **kwargs)

    def test_actor_ignores_the_true_pose_and_the_critic_reads_it(self):
        import torch
        from test_teacher_gfm import Policy, Value

        reference = self.model(Policy, self.state().shape[-1])
        policy = self.model(Policy, self.state(0.).shape[-1], truth=True)
        self.assertEqual(policy.net[0].in_features, reference.net[0].in_features)
        policy.load_state_dict(reference.state_dict())
        expected = reference.compute({"states": self.state()}, role="policy")[0]
        for truth in (-1., 0., 2.):
            torch.testing.assert_close(policy.compute({"states": self.state(truth)}, role="policy")[0], expected)
        value = self.model(Value, self.state(0.).shape[-1], truth=True)
        low = value.compute({"states": self.state(-1.)}, role="value")[0]
        high = value.compute({"states": self.state(2.)}, role="value")[0]
        self.assertGreater((low - high).abs().max().item(), 1e-6)

    def test_index_outside_the_state_block_is_rejected(self):
        from test_teacher_gfm import Policy

        width = self.state(0.).shape[-1]
        with self.assertRaisesRegex(ValueError, "critic_truth_index"):
            Policy(width, self.actions, "cpu", self.features, 128, None, None, None,
                   num_future_pose_obs=self.future, num_tsil_obs=self.temporal,
                   critic_truth_index=-(self.actions + 3), critic_truth_width=6)


if __name__ == "__main__":
    unittest.main()
