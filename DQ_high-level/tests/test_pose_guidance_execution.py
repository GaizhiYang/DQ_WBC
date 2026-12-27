"""CPU tests of the four execution probes and independent free-axis correction."""
import unittest
from unittest.mock import patch

import torch

from test_esra import latest, make_agent, run_rollout
from test_pose_guidance import collect
from test_pose_guidance_v3_integration import jaw_scene
from utils.d1_piper_ik import PiperIK, quat_to_matrix, rotation_vector
from utils.d1_piper_orientation import integrate_rotation_vector
from utils.esra_ppo import ESRAPPO
from utils.pose_guidance import _free_turn, direction_loss


class ProbeMap:
    """Encode position and axis-angle as stand-ins for joint targets."""
    def __init__(self):
        self.raw = []
        self.solved = []

    def solve(self, position, quaternion, previous):
        self.raw.append((position, quaternion, previous))
        return torch.cat((position, rotation_vector(quat_to_matrix(quaternion))), 1)

    def step_from_ik(self, position, quaternion, previous, budget, mode, raw):
        self.solved.append((position, quaternion, previous, budget, mode))
        return raw.clone()

    def forward(self, q):
        identity = q.new_tensor([0., 0., 0., 1.]).expand(len(q), -1)
        return q[:, :3], quat_to_matrix(integrate_rotation_vector(identity, q[:, 3:]))


def scene(control='bounded', mode='four', free=False):
    env = jaw_scene(mode)
    env.dt = .02
    env.cfg['env']['armStepControl'] = control
    env._piper_ik = ProbeMap()
    previous = torch.cat((env.ee_pos, rotation_vector(quat_to_matrix(env.ee_orn))), 1)
    env.arm_step_anchor = lambda: (previous, env.ee_pos.clone(), env.ee_orn.clone())
    guide = env.pose_prior.guidance
    guide.free_axes = free
    return env, guide


class ExecutionTests(unittest.TestCase):
    def test_four_options_one_ik_batch_two_budgets_and_guarded_D(self):
        env, guide = scene()
        env.curr_ee_goal_cart[:, 1] += .2
        env.curr_ee_goal_orn_quat[:] = torch.tensor([0., 0., 0., 1.])
        # Collected labels must ignore stale accumulated goals for both requests
        # and lead checks. Row 0 is outside the supervision window.
        env.ee_pos[0, 0] = 1.5
        env._contact_forces[1, 0, 1] = 1.
        env._dof_pos[2, 0] = .99
        env.pose_prior.pool.allowed = lambda ids, d: torch.arange(len(ids)) != 3
        collect(env)  # Establish a reference. A changed candidate must not give a label.
        guide.metrics()
        env._piper_ik = ProbeMap()
        prior = env.pose_prior
        D = prior.discriminator
        inputs = []
        def score(features, ids, poses):
            inputs.append(poses)
            return D(features, ids, poses)
        prior.discriminator = score
        labels = collect(env, torch.zeros(8, 9, requires_grad=True))
        self.assertFalse(labels.requires_grad)
        self.assertFalse(labels[:4, 6:8].any())
        self.assertTrue(labels[4:, 6:8].gt(0.).all())
        self.assertEqual(len(env._piper_ik.raw), 1)
        self.assertEqual(len(env._piper_ik.raw[0][0]), 6 + 5 * 3)
        p, q, previous, budget, mode = env._piper_ik.solved[0]
        self.assertEqual(mode, 'bounded')
        torch.testing.assert_close(budget, torch.tensor([.14, .16]).repeat(21))
        torch.testing.assert_close(p[:12], env.ee_pos[2:].repeat_interleave(2, 0))
        self.assertEqual(len(inputs), 1)
        self.assertEqual(inputs[0].shape, (4 * 4 * 2, 9))
        torch.testing.assert_close(inputs[0][:, :3].norm(dim=1), torch.ones(32))
        stats = guide.metrics()
        self.assertEqual(stats['Guidance/jaw tested/all'], 5)
        self.assertEqual(stats['Guidance/jaw improved/all'], 5)
        self.assertEqual(stats['Guidance/jaw improved 0.1deg/all'], 5)
        self.assertEqual(stats['Guidance/rotation labels/all'], 4)
        self.assertGreater(stats['Guidance/predicted jaw gain deg/all'], .1)
        self.assertAlmostEqual(stats['Guidance/jaw label coverage/all'], 4/6)
        self.assertFalse(guide.metrics())

    def test_piper_probes_match_actual_control_for_each_option_and_period(self):
        for ctrl in ('rebase', 'bounded'):
            env, guide = scene(ctrl)
            env._piper_ik = ik = PiperIK()
            env.cfg['env']['armMaxJointTargetVelocity'] = .4
            previous = torch.tensor([0., 1.2, -1.5, .3, .05, -.3]).expand(8, -1)
            p, q = ik.step_anchor(previous)
            old = torch.full((8, 2, 3), .45)
            delta = torch.zeros_like(old)
            delta[:, 0, 1], delta[:, 1, 0] = .1, -.1
            basis = torch.eye(3).expand(8, -1, -1)
            g = torch.zeros_like(p)
            rel = torch.tensor([.3, .04, .12]).expand_as(p)
            guide.goal_bounds = torch.tensor([[0., -.7, -.6], [.7, .7, .6]])
            with patch.object(ik, 'solve', wraps=ik.solve) as solve:
                poses, _, _ = guide._executed_probes(
                    env, ctrl, (previous, p, q), old, delta,
                    torch.ones(8, dtype=torch.bool), torch.ones(8, 2, dtype=torch.bool),
                    p, rel, g, basis, basis, basis, .02, .06)
                self.assertEqual(solve.call_count, 1)
            for opt in range(4):
                pos = (p + .02 * (old[:, 0] + (opt & 1) * delta[:, 0])).clamp(*guide.goal_bounds)
                quat = integrate_rotation_vector(q, .06 * (old[:, 1] + (opt >> 1) * delta[:, 1]))
                for k, period in enumerate((.14, .16)):
                    limited, _ = ik.step_target(pos, quat, previous, .4 * period, ctrl)
                    point, r = ik.forward(limited)
                    expected = torch.cat((torch.nn.functional.normalize(rel + (point - p)),
                                          r[:, :, 0], r[:, :, 1]), -1)
                    torch.testing.assert_close(poses[opt, :, k], expected, atol=2.e-5, rtol=0.)

    def test_one_duration_worse_blocks_turn_without_disabling_shift(self):
        env, guide = scene()
        collect(env)
        guide.metrics()
        def one_bad(position, quaternion, previous, budget, mode, raw):
            # A long-period step fully undoes the wrist change.
            return torch.where((budget > .15)[:, None], torch.cat((position, previous[:, 3:]), 1), raw)
        env._piper_ik.step_from_ik = one_bad
        labels = collect(env)
        self.assertTrue(labels[:, 6].gt(0.).all())
        self.assertFalse(labels[:, 7].any())
        self.assertFalse(labels[:, 15].any())
        stats = guide.metrics()
        self.assertEqual(stats['Guidance/jaw duration conflict/all'], 8)
        self.assertEqual(stats['Guidance/jaw improvement rate/all'], 0.)
        env.rand_control = False
        env.control_freq_low_init = 7
        self.assertTrue(collect(env)[:, 7].gt(0.).all())

    def test_invalid_joint_option_cannot_win_and_scores_average_before_support(self):
        env, guide = scene()
        collect(env)
        orig = env._piper_ik.step_from_ik
        def coupled(position, quaternion, previous, budget, mode, raw):
            result = orig(position, quaternion, previous, budget, mode, raw)
            # Sideways motion cancels the wrist correction on the combined step.
            result[:, 3:] = torch.where((position[:, 1] > .001)[:, None], previous[:, 3:], raw[:, 3:])
            return result
        env._piper_ik.step_from_ik = coupled
        def score(features, ids, poses):
            self.assertEqual(len(ids), 3 * 8 * 2)
            # Mean scores 0, -.5, .25. Per-duration support would back a shift.
            return torch.tensor([[0., 0.], [1., -2.], [.25, .25]])[:, None].expand(3, 8, 2).flatten()
        env.pose_prior.discriminator = score
        labels = collect(env)
        self.assertFalse(labels[:, 6].any())
        self.assertTrue(labels[:, 7].gt(0.).all())

    def test_free_axes_store_real_clipped_direction_and_loss_not_blocked_component(self):
        old = torch.tensor([[1., .99, 0.], [-1., 0., 0.], [1., 1., 1.]])
        spin = torch.tensor([[1., 1., -1.], [1., 0., 0.], [1., 1., 1.]])
        axes, norm, masked = _free_turn(old, spin, torch.full((3,), .1))
        self.assertEqual(masked.tolist(), [True, False, True])
        expected = torch.tensor([[0., .01, -.1 / 2**.5], [.1, 0., 0.], [0., 0., 0.]])
        torch.testing.assert_close(axes * norm[:, None], expected)
        for ctrl in ('legacy', 'bounded'):
            env, guide = scene(ctrl, 'geometry', True)
            collect(env)
            guide.metrics()
            mean = torch.zeros(8, 9)
            mean[:, 4] = 1.1
            labels = collect(env, mean)
            self.assertTrue(labels[:, 7].gt(0.).all())
            self.assertFalse(labels[:, 4].any())
            torch.testing.assert_close(labels[:, 15], torch.full((8,), .1))
            stats = guide.metrics()
            self.assertEqual(stats['Guidance/jaw freed/all'], 8)
            self.assertEqual(stats['Guidance/freed labels/all'], 8)
            loss, _ = direction_loss(mean.requires_grad_(), labels, .1)
            loss.backward()
            self.assertFalse(mean.grad[:, 4].any())
            self.assertTrue(mean.grad[:, [3, 5]].abs().sum() > 0.)
            env.pose_prior.guidance.free_axes = False
            self.assertFalse(collect(env, mean)[:, 7].any())

    def test_ppo_uses_frozen_labels_without_repeating_the_search(self):
        plain = run_rollout(make_agent(ESRAPPO))
        env, guide = scene(free=True)
        agent = run_rollout(make_agent(ESRAPPO, env=env), defer_update=True)
        memory = agent.memory.get_tensor_by_name
        labels = memory('guidance').clone()
        self.assertEqual(labels.shape, (4, 8, 17))
        self.assertTrue(labels[..., 7].gt(0.).any())
        self.assertTrue(torch.equal(labels[..., 7] > 0, labels[..., 15] > 0))
        guide.reset(slice(None))
        env.pose_prior.discriminator = env._piper_ik = None
        agent.post_interaction(3, 100)
        self.assertTrue(torch.equal(memory('guidance'), labels))
        for key in ('actions', 'log_prob', 'advantages', 'returns'):
            self.assertTrue(torch.equal(memory(key), plain.memory.get_tensor_by_name(key)))
        self.assertGreater(latest(agent, 'ESRA / guidance rotation loss'), 0.)
        self.assertGreater(latest(agent, 'ESRA / aux grad norm'), 0.)

    def test_rebased_wrist_lead_and_anchor_reset(self):
        env, guide = scene(mode='rotation')
        collect(env)
        previous, p, quat = env.arm_step_anchor()
        step = torch.tensor([[0., .15, -.08]]).expand(8, 3).clone()
        step[4:] = 0.
        env.arm_step_anchor = lambda: (previous, p, integrate_rotation_vector(quat, step))
        labels = collect(env)
        self.assertFalse(labels[:4, 7].any())
        self.assertTrue(labels[4:, 7].gt(0.).all())
        guide.reset(torch.tensor([4, 5]))
        labels = collect(env)
        self.assertFalse(labels[:6, 7].any())
        self.assertTrue(labels[6:, 7].gt(0.).all())

    def test_empty_window_no_solver_or_scores(self):
        env, guide = scene()
        env._grip.pinched.fill_(True)
        env.pose_prior.discriminator = None
        self.assertFalse(collect(env)[:, 6:8].any())
        self.assertEqual(len(env._piper_ik.raw), 0)
        self.assertEqual(guide.metrics()['Guidance/jaw improved/all'], 0)


if __name__ == '__main__':
    unittest.main()
