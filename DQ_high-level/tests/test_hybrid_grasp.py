"""CPU tests for D1/Piper conditional grasp selection and its real PPO update."""
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
import yaml
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler

from modules import esra
from modules.hybrid_grasp import HybridGraspMixin, PACKED_WIDTH, align_jaws, decode_grasp
from modules.reachability import matrix_to_6d
from test_actor_history import FakeTask
from test_teacher_gfm import Policy, Value
from utils import config
from utils.hybrid_ppo import HybridPPO, RolloutScaler
from utils.wrapper import IsaacGymPreview3Wrapper

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = dict(config.HYBRID_GRASP_DEFAULTS, enabled=True)
LIMITS = dict(eeDeltaPositionLimit=.02, eeDeltaRotationLimit=.06)
LAYOUT = esra.validate_esra_layout(dict(
    frame_width=287, object_pose=0, ee_position=6, ee_rotation=9, arm_joints=27,
    gripper=[33, 1], commands=[56, 2], future_poses=79, future_valid=97,
    horizons=[.3, .6, .9], grasp_positions=98, grasp_rotations=188,
    num_candidates=30, last_action=[278, 9]))


class HybridPolicy(HybridGraspMixin, Policy):
    pass


def models(checkpoint=False, hybrid=SETTINGS, tcp_x_down=False):
    args = (2172, 9, "cpu", 1024, 128, None, None, None)
    settings = dict(config.ESRA_DEFAULTS, enabled=True, layout=LAYOUT,
                    privilegedCritic=True, checkpointTokens=checkpoint)
    kwargs = dict(num_future_pose_obs=19, critic_time_index=-209, esra_index=-220, esra_width=11,
                  static_feature_size=1024, actor_history_frames=4, critic_history_frames=4, esra=settings)
    pi = HybridPolicy(*args, **kwargs, hybrid_settings=hybrid, ee_limits=LIMITS,
                      action_scaling="normalized", tcp_x_down=tcp_x_down)
    pi.attach_state_scaler(RolloutScaler(2172, pi.stacked_geometry_channels(), device="cpu"))
    return pi, Value(*args, **kwargs)


def states(batch=8):
    x = torch.randn(batch, 2172) * .04
    f = x[:, -287:]
    f[:, 97] = 1.
    f[1:3, 97] = 0.
    for start in (9, 61):
        f[:, start:start + 6] = matrix_to_6d(esra.rpy_to_matrix(torch.randn(batch, 3) * .2))
    f[:, 188:278] = torch.randn(batch, 90)
    return x


class ConfigTests(unittest.TestCase):
    def test_wide_profile_and_legacy_lock(self):
        cfg = config.load_cfg(ROOT / "data/cfg/DQ_teacher_d1_piper_shapes26.yaml")
        cfg["env"].update(actionScaling="normalized")
        cfg["env"]["esra"]["enabled"] = True
        args = config.get_params(["--hybrid_grasp", "wide"])
        wide = config.apply_hybrid_grasp_config(cfg, args)
        self.assertEqual(wide, config.HYBRID_GRASP_WIDE)
        self.assertEqual(config.apply_hybrid_grasp_config(cfg, config.get_params([])), wide)
        legacy = config.validate_hybrid_grasp_config({"hybridGrasp": {"lockDistance": .16}})
        self.assertEqual(legacy["closeDistance"], .16)
        self.assertEqual(legacy["correctionStd"], .5)
        with self.assertRaisesRegex(ValueError, "correctionStd"):
            config.validate_hybrid_grasp_config({"hybridGrasp": {"correctionStd": 0}})

    def test_switch_legacy_and_rejected_combinations(self):
        cfg = config.load_cfg(ROOT / "data/cfg/DQ_teacher_d1_piper_shapes26.yaml")
        env = cfg["env"]
        self.assertFalse(config.apply_hybrid_grasp_config(cfg, config.get_params([]))["enabled"])
        on = config.get_params(["--hybrid_grasp", "on"])
        with self.assertRaisesRegex(ValueError, "requires --esra"):
            config.apply_hybrid_grasp_config(cfg, on)
        env.update(actionScaling="normalized")
        env["posePrediction"].update(enabled=True, horizons=[.3, .6, .9])
        env["esra"].update(enabled=True)
        self.assertEqual(config.apply_hybrid_grasp_config(cfg, on), SETTINGS)
        self.assertTrue(config.apply_hybrid_grasp_config(cfg, config.get_params([]))["enabled"])
        self.assertFalse(config.apply_hybrid_grasp_config(
            cfg, config.get_params(["--hybrid_grasp", "off"]))["enabled"])
        with self.assertRaisesRegex(ValueError, "positionLimit"):
            config.validate_hybrid_grasp_config(dict(env, hybridGrasp={"positionLimit": float("nan")}))
        with self.assertRaisesRegex(ValueError, "normalized"):
            config.validate_hybrid_grasp_config(dict(env, actionScaling="legacy"), True)

    def test_saved_architecture_and_limits_override_launcher_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "teacher_run.json").write_text(json.dumps({"config_file": "saved.yaml"}))
            saved = dict(SETTINGS, lockDistance=.13)
            (base / "saved.yaml").write_text(yaml.safe_dump(
                {"env": {"compactTeacherObs": True, "hybridGrasp": saved}}))
            args = config.get_params(["--checkpoint", str(base / "checkpoints/agent_24.pt")])
            cfg = config.load_cfg(ROOT / "data/cfg/DQ_teacher_d1_piper.yaml")
            config.configure_teacher_experiment(cfg, args)
            self.assertEqual(cfg["env"]["hybridGrasp"], saved)
            args.hybrid_grasp = False
            with self.assertRaisesRegex(ValueError, "architecture"):
                config.configure_teacher_experiment(cfg, args)
            args.hybrid_grasp = "wide"
            with self.assertRaisesRegex(ValueError, "saved grasp settings"):
                config.configure_teacher_experiment(cfg, args)


class GeometryTests(unittest.TestCase):
    def test_log_measured_arm_risk_by_phase_and_grasp_direction_by_event(self):
        # Two objects, three environments. One lock, one close and one POST sample.
        root = torch.zeros(3, 13)
        root[:, 6] = 1.
        q = torch.zeros(3, 8)
        q[0, 0], q[2, 5], q[:, 6:] = -.98, .98, 1.
        env = SimpleNamespace(obj_list=["a", "b"], _robot_root_states=root, _dof_pos=q,
                              arm_ids=torch.arange(6), dof_limits_lower=-torch.ones(8),
                              dof_limits_upper=torch.ones(8), ee_orn=torch.tensor([[1., 0., 0., 0.]] * 3))
        metrics = {}
        policy = SimpleNamespace(post_mode=31, mode=torch.tensor([1, 31, 31]))
        agent = SimpleNamespace(policy=policy, esra_env=env, _geometry_stats=None,
                                track_data=metrics.__setitem__)
        info = dict(mode=torch.tensor([0, 1, 31]), candidate_rotation=torch.eye(3).repeat(3, 1, 1),
                    target_rotation=torch.diag(torch.tensor([1., -1., -1.])).repeat(3, 1, 1))
        HybridPPO._observe_geometry(agent, info)
        HybridPPO._track_geometry(agent)
        for label, value in (("arm near/all", 2/3), ("arm near pre/all", 1/2), ("arm near post/all", 1.),
                             ("J1 near/a", .5), ("J6 near/a", .5), ("arm near/b", 0.),
                             ("candidate top at lock/a", 0.), ("target top at lock/a", 1.),
                             ("top at close/b", 1.)):
            self.assertEqual(metrics["Grasp geometry/" + label], value)
        self.assertNotIn("Grasp geometry/top at close/a", metrics)
        self.assertFalse(agent._geometry_stats.any())
        # The same phases in single-head mode retain the actual grasp ID.
        dual_metrics = metrics.copy()
        metrics.clear()
        policy.mode = torch.tensor([1, -1, -7])
        info["mode"] = torch.tensor([0, 1, -7])
        HybridPPO._observe_geometry(agent, info)
        HybridPPO._track_geometry(agent)
        self.assertEqual(metrics, dual_metrics)


class ExecutionFeedbackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(441)
        self.x = states(3)
        frame = self.x[:, -287:]
        frame[:, :6] = frame[:, 79:97] = frame[:, 188:278] = 0.
        frame[:, 6:9] = torch.tensor([.6, 0., 0.])
        frame[:, 61:67] = matrix_to_6d(torch.eye(3)[None])
        self.base = torch.tensor([[0., 0., 0., 1.]]).repeat(3, 1)
        self.tcp = self.base.clone()
        self.j5 = torch.tensor([[.2, 0.], [0., .3], [0., 0.]])

    def policy(self, mode):
        pi, _ = models(hybrid=dict(config.HYBRID_GRASP_WIDE, executionFeedback=mode), tcp_x_down=True)
        pi.feedback_source = lambda: (self.base, self.tcp, self.j5)
        pi.deterministic = True
        return pi

    @torch.no_grad()
    def test_same_initial_controls_no_new_random_draws_and_legacy_shape(self):
        torch.manual_seed(89)
        legacy, _ = models(hybrid={k: v for k, v in config.HYBRID_GRASP_WIDE.items()
                                    if k != "executionFeedback"}, tcp_x_down=True)
        rng = torch.random.get_rng_state()
        legacy.deterministic = True
        torch.manual_seed(89)
        pi = self.policy("both")
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.policy("off").load_state_dict(legacy.state_dict(), strict=True)
        self.assertEqual((legacy.packed_width, pi.packed_width), (12, 17))
        torch.testing.assert_close(pi.correction.weight[:, :128], legacy.correction.weight)
        self.assertEqual(pi.correction.weight[:, 128:].count_nonzero(), 0)
        for _ in range(2):
            a, p, out = legacy.act({"states": self.x})
            b, q, other = pi.act({"states": self.x})
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(p, q)
            torch.testing.assert_close(out["packed"], other["packed"][:, :12])

    @torch.no_grad()
    def test_full_target_in_current_arm_frame_and_resets(self):
        pi = self.policy("both")
        pi.correction.weight.zero_()
        pi.correction.bias.zero_()
        pi.correction.bias[5] = math.atanh(.5)  # Local +30 deg, larger than the per-step limit.
        self.base[:, 2:] = torch.tensor([math.sin(math.pi / 12), math.cos(math.pi / 12)])
        first = pi.act({"states": self.x})[2]
        self.assertEqual(first["feedback"][:, :3].count_nonzero(), 0)
        torch.testing.assert_close(first["feedback"][:, 3:], self.j5)
        # Previous world target +60 deg about Z. TCP has reached +15 deg.
        # After the base rolls +90 deg, the remaining +45 deg is along local Y.
        self.tcp[:, 2:] = torch.tensor([math.sin(math.pi / 24), math.cos(math.pi / 24)])
        self.base[:] = torch.tensor([2**-.5, 0., 0., 2**-.5])
        pi.clear(torch.tensor([True, False, False]))
        second = pi.act({"states": self.x})[2]["feedback"]
        torch.testing.assert_close(second[:, :3], torch.tensor([[0., 0., 0.], [0., math.pi/4, 0.],
                                                               [0., math.pi/4, 0.]]))
        torch.testing.assert_close(second[:, 3:], self.j5)
        # Close near the object, then reopen using the POST head.
        self.x[:, -287 + 6:-287 + 9] = 0.
        pi.correction.bias[7] = -1.
        pi.net[-1].weight.zero_()
        pi.net[-1].bias[6] = 1.
        pi.act({"states": self.x})
        self.assertTrue((pi.mode == pi.post_mode).all())
        post = pi.act({"states": self.x})[2]["feedback"]
        self.assertEqual(post.count_nonzero(), 0)
        self.assertTrue((pi.mode == 0).all())
        reopened = pi.act({"states": self.x})[2]["feedback"]
        self.assertEqual(reopened[:, :3].count_nonzero(), 0)
        torch.testing.assert_close(reopened[:, 3:], self.j5)
        pi.clear()
        self.assertIsNone(pi._target_world)
        self.assertIsNone(pi._target_valid)

    @torch.no_grad()
    def test_masks_and_shuffled_replay_need_no_live_measurements(self):
        for mode in ("rotation", "j5", "both"):
            with self.subTest(mode=mode):
                pi = self.policy(mode)
                pi.correction.weight[:, 128:].normal_(std=.1)
                pi.correction.bias[3] = .5
                pi.act({"states": self.x})
                pi.deterministic = False
                a, lp, out = pi.act({"states": self.x})
                f = out["feedback"]
                self.assertEqual(bool(f[:, :3].any()), mode != "j5")
                torch.testing.assert_close(f[:, 3:], self.j5 if mode != "rotation" else torch.zeros_like(self.j5))
                pi.clear()
                pi.feedback_source = None
                order = torch.tensor([2, 0, 1])
                saved = out["packed"][order]
                b, lp2, replay = pi.act({"states": self.x[order], "taken_actions": saved})
                torch.testing.assert_close(b, a[order])
                torch.testing.assert_close(lp2, lp[order])
                torch.testing.assert_close(replay["mean"], out["mean"][order])
                self.assertIsNone(pi._target_world)
                with self.assertRaisesRegex(ValueError, "17 columns"):
                    pi.act({"states": self.x, "taken_actions": saved[:, :12]})


class SingleHeadTests(unittest.TestCase):
    @torch.no_grad()
    def test_same_initial_policy_but_no_lift_parameters(self):
        torch.manual_seed(44)
        dual, old_value = models(hybrid=config.HYBRID_GRASP_WIDE)
        torch.manual_seed(44)
        single, value = models(hybrid=dict(config.HYBRID_GRASP_WIDE, actionHead="single"))
        torch.testing.assert_close(value.state_dict(), old_value.state_dict())
        self.assertEqual(set(dual.state_dict()) - set(single.state_dict()),
                         {"net.6.weight", "net.6.bias", "log_std_parameter"})
        with self.assertRaises(RuntimeError):
            single.load_state_dict(dual.state_dict(), strict=True)
        single.deterministic = dual.deterministic = True
        x = single._esra_scaler(states())
        a, lp, _ = single.act({"states": x})
        original, lp0, _ = dual.act({"states": x})
        torch.testing.assert_close(a, original)
        torch.testing.assert_close(lp, lp0)

    @torch.no_grad()
    def test_close_keeps_candidate_standoff_and_feedback_until_reopen(self):
        pi, _ = models(hybrid=dict(config.HYBRID_GRASP_WIDE, actionHead="single",
                                   executionFeedback="both"), tcp_x_down=True)
        pi.deterministic = True
        pi.mode = torch.tensor([7, 30, 0])
        x = states(3)
        f = x[:, -287:]
        f[:, :9] = f[:, 79:97] = f[:, 98:278] = 0.
        f[:, 61:67] = matrix_to_6d(torch.eye(3)[None])
        q = torch.tensor([[0., 0., 0., 1.]]).repeat(3, 1)
        j5 = torch.tensor([[0., .5]]).repeat(3, 1)
        pi.feedback_source = lambda: (q, q, j5)
        pi.correction.weight.zero_()
        pi.correction.bias.zero_()
        pi.correction.bias[5] = math.atanh(.5)
        pi.correction.bias[7] = -1.
        inputs = {"states": pi._esra_scaler(x)}
        _, _, first = pi.act(inputs)
        locked = -(first["choice"] % 30 + 1)
        torch.testing.assert_close(pi.mode, locked)
        self.assertEqual(locked[:2].tolist(), [-7, -30])
        _, _, out = pi.act(inputs)
        torch.testing.assert_close(out["choice"] % 30, -locked - 1)
        # Current and future choices still use the actual grasp, with forecast validity.
        self.assertEqual(out["probabilities"][0].nonzero().flatten().tolist(), [6, 36, 66, 96])
        self.assertEqual(out["probabilities"][1, 29], 1.)
        torch.testing.assert_close(out["feedback"][:, 2], torch.full((3,), math.pi/6))
        torch.testing.assert_close(out["feedback"][:, 3:], j5)
        torch.testing.assert_close(out["waypoint"][:, 2], torch.full((3,), -.04))
        pi.clear(torch.tensor([False, True, False]))
        self.assertEqual(pi.mode[:2].tolist(), [-7, 0])
        pi.correction.bias[7] = 1.
        _, _, reopen = pi.act(inputs)
        self.assertEqual(reopen["feedback"][1, :3].count_nonzero(), 0)
        self.assertEqual(pi.mode[[0, 2]].tolist(), [0, 0])
        _, _, free = pi.act(inputs)
        self.assertEqual(free["feedback"][[0, 2], :3].count_nonzero(), 0)
        self.assertEqual(free["probabilities"][0].count_nonzero(), 120)

    @torch.no_grad()
    def test_locked_grasp_follows_moving_object_without_freezing_at_closure(self):
        pi, _ = models(hybrid=dict(config.HYBRID_GRASP_WIDE, actionHead="single"), tcp_x_down=True)
        pi.deterministic = True
        pi.correction.weight.zero_()
        pi.correction.bias.zero_()
        pi.correction.bias[2] = math.atanh(.5)  # +3 cm relative to the moving candidate
        pi.correction.bias[6] = -10.
        pi.correction.bias[7] = -1.
        x = torch.zeros(1, 2172)
        f = x[:, -287:]
        f[:, 9:15] = f[:, 61:67] = matrix_to_6d(torch.eye(3)[None])
        for z in (0., .08, .21):
            f[:, 2] = f[:, 8] = f[:, 60] = z
            f[:, 100:188:3] = z
            u, _, out = pi.act({"states": pi._esra_scaler(x)})
            self.assertAlmostEqual(out["center"][0, 2].item(), z + .03, places=5)
            self.assertAlmostEqual(u[0, 2].item(), 1., places=5)
            self.assertLess(pi.mode.item(), 0)

    def test_closed_rows_use_all_ten_gaussian_slots_when_replayed(self):
        pi, _ = models(checkpoint=True, hybrid=dict(config.HYBRID_GRASP_WIDE, actionHead="single"))
        pi.mode = -torch.arange(1, 9)
        x = pi._esra_scaler(states())
        with torch.no_grad():
            a, lp, out = pi.act({"states": x})
        order = torch.randperm(8)
        saved = out["packed"][order]
        pi.clear()
        replay, logp, info = pi.act({"states": x[order], "taken_actions": saved})
        torch.testing.assert_close(replay, a[order])
        torch.testing.assert_close(logp, lp[order])
        self.assertIsNone(pi.mode)
        expected = torch.distributions.Normal(info["mean"], pi.pre_log_std.exp())
        torch.testing.assert_close(info["log_c"], expected.log_prob(saved[:, 2:]).sum(1))
        (-logp.mean()).backward()
        self.assertTrue((pi.correction.weight.grad.abs().sum(1) > 0).all())
        self.assertTrue((pi.pre_log_std.grad.abs() > 0).all())


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(441)
        self.pi, self.value = models()
        self.x = states()
        self.pi.mode = torch.tensor([0, 0, 7, 7, 31, 31, 3, 9])

    @torch.no_grad()
    def test_wide_preserves_x_down_jaw_order_in_selection_and_replay(self):
        frame = self.x[:, -287:]
        frame[:, 3:6] = frame[:, 79:97] = 0.
        rpy = torch.tensor([[0., math.pi / 4, 0.]])
        candidate = esra.rpy_to_matrix(rpy)
        flipped = candidate * torch.tensor([-1., -1., 1.])
        frame[:, 188:278] = rpy.repeat(1, 30)
        frame[:, 61:67] = matrix_to_6d(flipped)
        for fixed, expected in ((False, flipped), (True, candidate)):
            pi, _ = models(hybrid=config.HYBRID_GRASP_WIDE, tcp_x_down=fixed)
            pi.load_state_dict(self.pi.state_dict(), strict=True)
            pi.deterministic = True
            pi.correction.weight.zero_()
            pi.correction.bias.zero_()
            x = pi._esra_scaler(self.x)
            rotations = pi._encode_hybrid(x)[5]
            torch.testing.assert_close(rotations, expected.expand_as(rotations))
            actions, logp, info = pi.act({"states": x})
            torch.testing.assert_close(info["target_rotation"], expected.expand(len(x), 3, 3))
            replay, lp, _ = pi.act({"states": x, "taken_actions": info["packed"]})
            torch.testing.assert_close(replay, actions)
            torch.testing.assert_close(lp, logp)

    def test_joint_likelihood_masks_and_shuffled_replay(self):
        pi = self.pi
        x = pi._esra_scaler(self.x)
        actions, logp, out = pi.act({"states": x})
        self.assertEqual(actions.shape, (8, 9))
        self.assertEqual(out["packed"].shape, (8, 12))
        self.assertLessEqual(actions.abs().max().item(), 1.)
        prob = out["probabilities"]
        self.assertEqual(prob[1, 30:].sum(), 0)
        self.assertEqual(prob[2, 6], 1)
        self.assertEqual((prob[3] > 0).nonzero().flatten().tolist(), [6, 36, 66, 96])
        self.assertTrue((out["log_d"][[2, 4, 5]] == 0).all())
        torch.testing.assert_close(logp[:, 0], out["log_d"] + out["log_c"])
        pi.clear()
        order = torch.randperm(len(x))
        rng = torch.random.get_rng_state()
        replay = out["packed"][order]
        a, lp, _ = pi.act({"states": x[order], "taken_actions": replay})
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertIsNone(pi.mode)
        torch.testing.assert_close(lp, logp[order])
        torch.testing.assert_close(a, actions[order])
        # Critic-only labels and the padded slot can change without affecting PPO.
        x[:, 1024:].reshape(8, 4, 287)[:, :, 67:79] = 100.
        replay[replay[:, 0] == pi.post_mode, 8] = 1000.
        a, lp, _ = pi.act({"states": x[order], "taken_actions": replay})
        torch.testing.assert_close(lp, logp[order])
        torch.testing.assert_close(a, actions[order])

    def test_wide_locks_earlier_without_switching_to_lift(self):
        pi, _ = models(hybrid=config.HYBRID_GRASP_WIDE)
        pi.deterministic = True
        torch.testing.assert_close(pi.pre_log_std.exp(), torch.tensor([.15] * 6 + [.5] * 4))
        torch.testing.assert_close(pi.log_std_parameter.exp(), torch.full((9,), .5))
        x = self.x[:3]
        frame = x[:, -287:]
        frame[:, 6:9] = frame[:, :3]
        frame[:, 6] += torch.tensor([.32, .25, .18])
        with torch.no_grad():
            pi.correction.weight.zero_()
            pi.correction.bias[7] = -1.
            _, _, out = pi.act({"states": pi._esra_scaler(x)})
            self.assertEqual(pi.mode.tolist(), [0, int(out["choice"][1]) % 30 + 1, 31])

    def test_deterministic_lock_close_reopen_and_partial_reset(self):
        pi = self.pi
        pi.clear()
        pi.deterministic = True
        self.x[:, -287 + 6:-287 + 9] = self.x[:, -287:-287 + 3]
        inputs = {"states": pi._esra_scaler(self.x)}
        with torch.no_grad():
            pi.correction.weight.zero_()
            pi.correction.bias[7] = 1.
            a, _, info = pi.act(inputs)
            torch.testing.assert_close(info["mean_actions"], a)
            torch.testing.assert_close(pi.mode, info["choice"] % 30 + 1)
            pi.correction.bias[7] = -1.
            pi.act(inputs)
            self.assertTrue((pi.mode == pi.post_mode).all())
            pi.clear(torch.arange(8) % 2 == 0)
            self.assertTrue((pi.mode[::2] == 0).all() and (pi.mode[1::2] == 31).all())
            pi.net[-1].weight.zero_()
            pi.net[-1].bias[6] = 1.
            pi.act(inputs)
            self.assertTrue((pi.mode[1::2] == 0).all())

    def test_reset_callback_without_training_transition(self):
        for frames in (1, 4):
            raw = FakeTask()
            env = IsaacGymPreview3Wrapper(raw, actor_history_frames=frames)
            self.pi.clear()
            env.on_policy_reset = self.pi.clear
            env.reset()
            env.step(None)
            self.pi.mode = torch.tensor([2, 31])
            raw.reset_buf[0] = 1
            env.reset()
            self.assertEqual(self.pi.mode.tolist(), [0, 31])

    def test_geometry_in_local_frame_and_custom_command_limits(self):
        r = esra.rpy_to_matrix(torch.tensor([[0., 0., math.pi / 2]]))
        eye = torch.eye(3)[None]
        torch.testing.assert_close(align_jaws(r, eye), align_jaws(r * torch.tensor([-1., -1., 1.]), eye))
        sample = torch.zeros(1, 10)
        sample[:, 0] = math.atanh(.8)
        sample[:, 5] = math.atanh(.5)
        zero = torch.zeros(1, 3)
        limits = dict(LIMITS, eeDeltaPositionLimit=.08, eeDeltaRotationLimit=.2)
        action, center, angle, point = decode_grasp(sample, zero, r, zero, r, torch.tensor([False]),
                                                   SETTINGS, limits)
        torch.testing.assert_close(center, torch.tensor([[0., .008, 0.]]))
        torch.testing.assert_close(point, torch.tensor([[0., .008, -.04]]))
        torch.testing.assert_close(angle, esra.rpy_to_matrix(torch.tensor([[0., 0., math.radians(95.)]])))
        torch.testing.assert_close(action[0, :6], torch.tensor([0., .1, -.5, 0., 0., math.radians(5.) / .2]))

    def test_speed_is_applied_after_clipping_and_preserves_target_and_other_controls(self):
        # Saturated, unsaturated, and direct dual-head post-close motion.
        raw = torch.zeros(3, 10)
        raw[:, 7:] = torch.tensor([.35, -.7, .2])
        raw[2, :6] = torch.tensor([.5, -.3, .1, -.2, .3, .5])
        p = torch.tensor([[.2, -.12, .04], [.01, 0., .04], [0., 0., 0.]])
        r = esra.rpy_to_matrix(torch.tensor([[0., 0., .5], [0., 0., .03], [0., 0., 0.]]))
        geometry = (p, r, torch.zeros_like(p), torch.eye(3).expand_as(r), torch.tensor([False, False, True]))
        expected, *target = decode_grasp(raw, *geometry, SETTINGS, LIMITS)
        torch.testing.assert_close(expected[:2, 0], torch.tensor([1., .5]))
        torch.testing.assert_close(expected[:2, 5], torch.tensor([1., .5]))
        for mode, factors, xyz, rot in (("independent", [.25, .75], .25, .75), ("shared", [.4], .4, .4),
                                        ("position", [.4], .4, 1.), ("rotation", [.4], 1., .4)):
            logits = torch.tensor(factors).logit().expand(3, -1)
            a, *goal = decode_grasp(torch.cat((raw, logits), 1), *geometry, dict(SETTINGS, speedMode=mode), LIMITS)
            torch.testing.assert_close(goal, target)
            torch.testing.assert_close(a[:, :3], expected[:, :3] * xyz)
            torch.testing.assert_close(a[:, 3:6], expected[:, 3:6] * rot)
            torch.testing.assert_close(a[:, 6:], expected[:, 6:])

    @torch.no_grad()
    def test_speed_initialization_and_checkpoint_compatibility(self):
        base = dict(config.HYBRID_GRASP_WIDE, actionHead="single", executionFeedback="both")
        base.pop("speedMode")
        torch.manual_seed(44)
        old, old_v = models(hybrid=base)
        for mode, width in config.HYBRID_SPEED_WIDTHS.items():
            torch.manual_seed(44)
            pi, v = models(hybrid=dict(base, speedMode=mode))
            torch.testing.assert_close(v.state_dict(), old_v.state_dict())
            self.assertEqual(pi.packed_width, PACKED_WIDTH + width + 5)
            torch.testing.assert_close(pi.correction.weight[:10], old.correction.weight)
            if mode == "off":
                pi.load_state_dict(old.state_dict(), strict=True)
                self.assertEqual(pi.state_dict().keys(), old.state_dict().keys())
            else:
                self.assertEqual(pi.correction.weight[10:].count_nonzero(), 0)
                torch.testing.assert_close(pi.correction.bias[10:].sigmoid(), torch.full((width,), .9))
        # These have equal tensor sizes but different meanings.
        shared, _ = models(hybrid=dict(base, speedMode="shared"))
        position, _ = models(hybrid=dict(base, speedMode="position"))
        with self.assertRaisesRegex(RuntimeError, "speed_mode_shared"):
            position.load_state_dict(shared.state_dict(), strict=True)

    @torch.no_grad()
    def test_speed_probability_includes_each_raw_sample_even_after_close(self):
        for head in ("single", "dual"):
            pi, _ = models(hybrid=dict(config.HYBRID_GRASP_WIDE, actionHead=head, speedMode="independent"))
            pi.mode = self.pi.mode.clone()
            if pi.single_head:
                pi.mode[4:6] = -7
            x = pi._esra_scaler(self.x)
            a, lp, out = pi.act({"states": x})
            saved = out["packed"]
            self.assertEqual(saved.shape, (8, 14))
            for i in range(2):
                edited = saved.clone()
                col = PACKED_WIDTH + i
                edited[:, col] += .5
                b, lp2, out2 = pi.act({"states": x, "taken_actions": edited})
                dist = torch.distributions.Normal(out["mean"][:, 10 + i], pi.pre_log_std[10 + i].exp())
                delta = dist.log_prob(edited[:, col]) - dist.log_prob(saved[:, col])
                torch.testing.assert_close((lp2 - lp).flatten(), delta, atol=1.e-5, rtol=1.e-5)
                expected = a.clone()
                scale = edited[:, col].sigmoid() / saved[:, col].sigmoid()
                expected[:, 3 * i:3 * i + 3] *= scale[:, None]
                torch.testing.assert_close(b, expected)
                torch.testing.assert_close(out2["waypoint"], out["waypoint"])

    def test_checkpointed_selection_has_identical_gradients(self):
        pi = self.pi
        x = pi._esra_scaler(self.x)
        with torch.no_grad():
            replay = pi.act({"states": x})[2]["packed"]

        def gradients(enabled):
            pi.esra_selector.checkpoint_tokens = enabled
            pi.zero_grad()
            _, logp, _ = pi.act({"states": x, "taken_actions": replay})
            (-logp.mean()).backward()
            return {name: p.grad.clone() for name, p in pi.named_parameters() if p.grad is not None}

        actual = gradients(True)
        torch.testing.assert_close(actual, gradients(False))
        for key in ("esra_selector.score_out.weight", "correction.weight", "net.6.weight"):
            self.assertGreater(actual[key].abs().max(), 0)

    def test_real_ppo_buffer_and_update(self):
        self.assertEqual(self.pi.packed_width, PACKED_WIDTH)
        self.check_ppo_update(self.pi, self.value)

    def test_feedback_ppo_buffer_and_update(self):
        pi, value = models(hybrid=dict(config.HYBRID_GRASP_WIDE, executionFeedback="both"))
        pi.mode = self.pi.mode.clone()
        q = torch.tensor([[0., 0., 0., 1.]]).repeat(8, 1)
        pi.feedback_source = lambda: (q, q, torch.rand(8, 2))
        self.check_ppo_update(pi, value)
        self.assertTrue((pi.correction.weight[:6, -5:].abs().amax(dim=0) > 0).all())

    def test_single_head_ppo_buffer_and_update(self):
        pi, value = models(hybrid=dict(config.HYBRID_GRASP_WIDE, actionHead="single",
                                       executionFeedback="both"))
        pi.mode = torch.tensor([0, 0, 7, 7, -7, -30, 3, 9])
        q = torch.tensor([[0., 0., 0., 1.]]).repeat(8, 1)
        pi.feedback_source = lambda: (q, q, torch.rand(8, 2))
        self.check_ppo_update(pi, value)

    def test_speed_ppo_updates_and_feedback_replay(self):
        q = torch.tensor([[0., 0., 0., 1.]]).repeat(8, 1)
        for mode in ("independent", "shared", "position", "rotation"):
            with self.subTest(mode=mode):
                pi, value = models(hybrid=dict(config.HYBRID_GRASP_WIDE, actionHead="single",
                                               executionFeedback="both", speedMode=mode))
                pi.mode = torch.tensor([0, 0, 7, 7, -7, -30, 3, 9])
                pi.feedback_source = lambda: (q, q, torch.rand(8, 2))
                self.check_ppo_update(pi, value)
                self.assertTrue((pi.correction.weight[10:].abs().amax(dim=1) > 0).all())
                self.assertTrue((pi.pre_log_std[10:] != math.log(.5)).all())

    def check_ppo_update(self, pi, value):
        pi.esra_selector.checkpoint_tokens = True
        cfg = dict(rollouts=4, learning_epochs=2, mini_batches=2, learning_rate=1e-3, grad_norm_clip=1.,
                   clip_predicted_values=True, value_clip=.2, entropy_loss_scale=0.,
                   state_preprocessor=RolloutScaler,
                   state_preprocessor_kwargs=dict(size=2172, unclipped=pi.stacked_geometry_channels(), device="cpu"),
                   value_preprocessor=RunningStandardScaler, value_preprocessor_kwargs=dict(size=1, device="cpu"),
                   experiment=dict(write_interval=0, checkpoint_interval=0))
        env = SimpleNamespace(cfg={"env": {"esra": dict(config.ESRA_DEFAULTS, enabled=True)}})
        agent = HybridPPO(models={"policy": pi, "value": value}, memory=RandomMemory(4, 8, device="cpu"),
                          observation_space=2172, action_space=pi.packed_width, device="cpu", cfg=cfg, esra_env=env)
        agent.init()
        scale = agent._state_preprocessor
        for step in range(4):
            x = states()
            with torch.no_grad():
                a, _, out = agent.act(x, step, 4)
                done = torch.arange(8).view(-1, 1) == step
                agent.record_transition(x, a, torch.randn(8, 1), states(), done, torch.zeros_like(done), {}, step, 4)
                self.assertEqual(pi.mode[step], 0)
                torch.testing.assert_close(agent.memory.get_tensor_by_name("actions")[step], out["packed"])
            if step < 3:
                agent.post_interaction(step, 4)
        getter = agent.memory.get_tensor_by_name
        order = torch.randperm(32)
        with torch.no_grad():
            x = scale(getter("states").reshape(-1, 2172)[order], train=True)
            self.assertEqual(float(scale.current_count), 1.)
            saved = getter("actions").reshape(-1, pi.packed_width)[order]
            _, lp, _ = pi.act({"states": x, "taken_actions": saved})
            torch.testing.assert_close(lp, getter("log_prob").reshape(-1, 1)[order])
        heads = [pi.esra_selector.score_out.weight, pi.correction.weight,
                 pi.pre_log_std if pi.single_head else pi.net[-1].weight]
        before = [p.detach().clone() for p in heads]
        agent.post_interaction(3, 4)
        for p, old in zip(heads, before):
            self.assertGreater((p - old).abs().max(), 0)
        self.assertEqual(float(scale.current_count), 33.)
        for param in pi.parameters():
            self.assertTrue(torch.isfinite(param).all())
        self.assertIn("Hybrid grasp / locked fraction", agent.tracking_data)
        self.assertEqual("Hybrid grasp / post close translation mm" in agent.tracking_data, pi.single_head)
        self.assertEqual("Hybrid grasp / feedback pose mean shift" in agent.tracking_data,
                         pi.execution_feedback != "off")
        self.assertEqual("Hybrid grasp / policy scale gap" in agent.tracking_data, pi.speed_mode != "off")
        if pi.speed_mode != "off":
            gap = agent.tracking_data["Hybrid grasp / policy scale gap"][-1]
            self.assertAlmostEqual(gap, .1 if pi.speed_mode in ("position", "rotation") else 0., places=5)
            for phase in ("pre", "post"):
                p = agent.tracking_data[f"Hybrid grasp / {phase} close position scale"][-1]
                r = agent.tracking_data[f"Hybrid grasp / {phase} close rotation scale"][-1]
                self.assertTrue(0. < min(p, r) <= max(p, r) <= 1.)
                if pi.speed_mode == "shared":
                    self.assertEqual(p, r)
                if pi.speed_mode in ("position", "rotation"):
                    self.assertEqual(r if pi.speed_mode == "position" else p, 1.)
        # A singleton vectorized environment must not produce NaN variance.
        scale.observe_rollout(torch.zeros(4, 1, 2172))
        self.assertTrue(torch.isfinite(scale.running_variance).all())


if __name__ == "__main__":
    unittest.main()
