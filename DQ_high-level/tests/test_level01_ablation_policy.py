"""Check the Level01 single-head Wide ablations in rollout and shuffled PPO replay."""
import unittest
from unittest.mock import patch

import torch

import test_hybrid_grasp as fixture
from modules import hybrid_grasp
from modules.grasp_ablation import ablated_grasp
from tools.level02.ablation import install
from utils.config import HYBRID_GRASP_WIDE


def policy(variant):
    settings = dict(HYBRID_GRASP_WIDE, actionHead="single", executionFeedback="both", speedMode="off")
    with patch.object(fixture, "HybridPolicy", ablated_grasp(fixture.HybridPolicy, variant)):
        pi, _ = fixture.models(checkpoint=True, hybrid=settings, tcp_x_down=True)
    q = torch.tensor([[0., 0., 0., 1.]]).repeat(3, 1)
    pi.feedback_source = lambda: (q, q, torch.tensor([[.1, 0.], [0., .3], [.4, 0.]]))
    return pi


class Level01AblationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(44)
        self.x = fixture.states(3)
        frame = self.x[:, -287:]
        frame[:, :9] = frame[:, 79:97] = frame[:, 188:278] = 0.
        frame[:, 97] = torch.tensor([1., 1., 0.])
        # Candidate 4 is the closest to the TCP. All rotations are identity.
        frame[:, 98:188] = .1
        frame[:, 98 + 3 * 4:98 + 3 * 5] = 0.

    def check_replay(self, pi, x, rollout, removed=()):
        actions, logp, info = rollout
        self.assertEqual(info["packed"].shape, (3, 17))  # mode, choice, 10 samples, 5 feedback
        order = torch.tensor([2, 0, 1])
        saved = info["packed"][order].clone()
        # Disabled corrections must affect neither the decoded action nor the PPO ratio.
        for i in removed:
            saved[:, 2 + i] += 10.
        pi.clear()
        pi.feedback_source = None
        replay, lp, out = pi.act({"states": x[order], "taken_actions": saved})
        torch.testing.assert_close(replay, actions[order])
        torch.testing.assert_close(lp, logp[order])
        torch.testing.assert_close(out["probabilities"], info["probabilities"][order])
        keep = [i for i in range(10) if i not in removed]
        dist = torch.distributions.Normal(out["mean"], pi.pre_log_std.exp())
        log_c = dist.log_prob(saved[:, 2:12])[:, keep].sum(1)
        log_d = out["probabilities"].gather(1, saved[:, 1:2].long()).log()
        torch.testing.assert_close(lp, log_d + log_c[:, None])
        (-lp.mean()).backward()
        for grad in (pi.correction.weight.grad.abs().sum(1), pi.pre_log_std.grad.abs()):
            self.assertEqual(grad.nonzero().flatten().tolist(), keep)

    def test_position_rotation_and_combined_removal_even_after_closure(self):
        for name, removed in (("no_pos", range(3)), ("no_rot", range(3, 6)), ("no_pose", range(6))):
            with self.subTest(name=name):
                pi = policy(name)
                pi.mode = torch.tensor([0, 8, -3])
                x = pi._esra_scaler(self.x)
                with torch.no_grad():
                    rollout = pi.act({"states": x})
                info = rollout[2]
                if 0 in removed:
                    candidates = self.x[:, -287:][:, 98:188].reshape(3, 30, 3)
                    torch.testing.assert_close(info["center"], candidates[torch.arange(3), info["choice"] % 30])
                if 3 in removed:
                    torch.testing.assert_close(info["target_rotation"], torch.eye(3).expand(3, 3, 3))
                self.check_replay(pi, x, rollout, removed)

    def test_nearest_retains_time_choice_and_current_retains_grasp_choice(self):
        for name in ("nearest", "current"):
            with self.subTest(name=name):
                pi = policy(name)
                pi.mode = torch.tensor([0, -8, 0])
                x = pi._esra_scaler(self.x)
                with torch.no_grad():
                    rollout = pi.act({"states": x})
                allowed = [p.nonzero().flatten().tolist() for p in rollout[2]["probabilities"]]
                if name == "nearest":
                    self.assertEqual(allowed, [[4, 34, 64, 94], [7, 37, 67, 97], [4]])
                else:
                    self.assertEqual(allowed, [list(range(30)), [7], list(range(30))])
                self.check_replay(pi, x, rollout)

    def test_no_lock_allows_reselection_after_near_close(self):
        pi = policy("no_lock")
        x = pi._esra_scaler(self.x)
        with torch.no_grad():
            pi.correction.weight[7].zero_()
            for bias in (10., -10., -10.):
                pi.correction.bias[7] = bias
                rollout = pi.act({"states": x})
                self.assertTrue(((rollout[0][:, 6] < 0) == (bias < 0)).all())
                self.assertEqual(rollout[2]["probabilities"].count_nonzero(1).tolist(), [120, 120, 30])
        self.check_replay(pi, x, rollout)

    @torch.no_grad()
    def test_level02_installer_preserves_dual_post_head(self):
        # The old launcher replaces the mixin before importing the teacher.
        with patch.object(hybrid_grasp, "HybridGraspMixin", hybrid_grasp.HybridGraspMixin):
            install("no_pose")

            class LegacyPolicy(hybrid_grasp.HybridGraspMixin, fixture.Policy):
                pass

        with patch.object(fixture, "HybridPolicy", LegacyPolicy):
            pi, _ = fixture.models(hybrid=HYBRID_GRASP_WIDE, tcp_x_down=True)
        self.assertFalse(pi.single_head)
        pi.mode = torch.tensor([0, pi.post_mode, pi.post_mode])
        x = pi._esra_scaler(self.x)
        actions, logp, info = pi.act({"states": x})
        saved = info["packed"].clone()
        saved[:, 2:8] += .5
        other, lp, _ = pi.act({"states": x, "taken_actions": saved})
        torch.testing.assert_close(other[0], actions[0])
        torch.testing.assert_close(lp[0], logp[0])
        torch.testing.assert_close(other[1:, :6], saved[1:, 2:8].tanh())
        self.assertTrue((lp[1:] != logp[1:]).all())
