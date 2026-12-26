"""Pre-action four-point labels, guarded scoring, and the real skrl update on CPU."""
import math
from types import SimpleNamespace
import unittest

import torch

from test_esra import TinyEnv, make_agent, run_rollout
from test_guarded_pose_samples import feed, settings
from test_pose_prior import BANK, frame
from utils.esra_ppo import ESRAPPO
from utils.grasp_candidates import load_shape_inputs
from utils.pose_guidance import LABEL_WIDTH, PoseGuidance, direction_loss, four_support
from utils.pose_prior import PosePrior


def scene(mode='four', **opts):
    # A single identity grasp. The hand starts on +X and is yawed +60 degrees.
    # A lateral correction and a wrist correction both point along base -Z.
    env = TinyEnv({})
    env.cfg['reward'] = {}
    obj, env.ee_pos, env.ee_orn, flags, ids = frame([.50] * 8)
    env._cube_root_states = obj
    env._robot_root_states = obj.clone()
    obj[:, 2] = env.ee_pos[:, 2] = .2
    env.ee_orn[:, 2:] = torch.tensor([.5, math.sqrt(.75)])
    env.curr_ee_goal_cart = env.ee_pos.clone()
    env.curr_ee_goal_orn_quat = env.ee_orn.clone()
    env.arm_base = torch.zeros(8, 3)
    env.table_heights = torch.zeros(8)
    env.progress_buf = torch.ones_like(ids)
    env._grip = SimpleNamespace(pinched=flags, force=.5)
    env._grip_fingers = torch.arange(2)
    env._contact_forces = torch.zeros(8, 2, 3)
    env.arm_ids, env._dof_pos = torch.arange(6), torch.zeros(8, 6)
    env.dof_limits_lower, env.dof_limits_upper = -torch.ones(6), torch.ones(6)
    cfg = settings(jointApproach=True, guidance=mode, **opts)
    guide = PoseGuidance(cfg, torch.eye(4).repeat(8, 1, 1, 1), ids,
                         torch.ones(21, 1, 1, dtype=torch.bool), ['sugar_box'])
    env.pose_prior = SimpleNamespace(guidance=guide, stopped=flags.clone(), obj_ids=ids,
                                     features=torch.zeros(1, 1024), guarded=False,
                                     pool=SimpleNamespace(allowed=lambda i, d: d > 0.),
                                     discriminator=lambda f, i, p: p[:, 3] - p[:, 2],
                                     attach=lambda n: None, update=lambda: {})
    return env, guide


def collect(env, mean=None):
    return env.pose_prior.guidance.collect(env, env.pose_prior, torch.zeros(8, 9) if mean is None else mean)


class FourPointTests(unittest.TestCase):
    def test_support_and_one_sided_loss(self):
        scores = torch.tensor([[3., 1., 2., 0.], [0., 3., 1., 2.], [0., 1., 3., 2.],
                               [0., 1., 2., 4.], [2., 2., 2., 2.]])
        torch.testing.assert_close(four_support(scores), torch.tensor([[0., 0.], [2., 0.], [0., 2.],
                                                                      [2., 3.], [0., 0.]]))
        labels = torch.zeros(2, LABEL_WIDTH)
        labels[:, 0] = labels[:, 5] = labels[:, 6:8] = 1.
        labels.requires_grad_()
        mean = torch.zeros(2, 9)
        mean[0, 0] = .15
        mean[1, 5] = -.2
        loss, _ = direction_loss(mean.requires_grad_(), labels, .1)
        loss.backward()
        expected = torch.zeros_like(mean)
        expected[1, 0], expected[:, 5] = -.1, torch.tensor([-.1, -.3])
        torch.testing.assert_close(mean.grad, expected)
        self.assertIsNone(labels.grad)

    def test_equal_radius_frames_and_scale_warmup(self):
        env, guide = scene()
        queries = []
        def score(features, ids, pose):
            queries.append(pose.clone())
            return pose[:, 3] - pose[:, 2]
        env.pose_prior.discriminator = score
        cold = collect(env)
        self.assertFalse(cold[:, 6:8].any())
        self.assertEqual(len(queries), 1)
        q, qp, turn, both = queries[0].chunk(4)
        torch.testing.assert_close(queries[0][:, :3].norm(dim=1), torch.ones(32))
        torch.testing.assert_close(q[:, :3], turn[:, :3])
        torch.testing.assert_close(qp[:, 3:], q[:, 3:])
        torch.testing.assert_close(both[:, 3:], turn[:, 3:])
        torch.testing.assert_close(both[:, :3], qp[:, :3])
        self.assertAlmostEqual(float(qp[0, 2]), -math.sin(math.radians(10)), places=6)
        self.assertAlmostEqual(float(turn[0, 3]), math.cos(math.pi / 3 - .06), places=6)
        guide.finish_rollout()
        labels = collect(env)
        expected = torch.tensor([0., 0., -1., 0., 0., -1., 1., 1.])
        torch.testing.assert_close(labels[:, :8], expected.expand(8, -1))
        self.assertEqual(guide.metrics()['Guidance / both'], 1.)
        # Rotate the base frame. World -Z becomes base +X.
        env._robot_root_states[:, 4:7] = torch.tensor([.5 ** .5, 0., .5 ** .5])
        torch.testing.assert_close(collect(env)[0, :6], torch.tensor([1., 0., 0., 1., 0., 0.]))

    def test_no_joint_credit_when_a_correction_is_disabled(self):
        def synergy(features, ids, p):
            move, turn = (p[:, 2] < -.01).float(), (p[:, 3] > .52).float()
            return .6 - .5 * move - .2 * turn + move * turn
        for mode in ('position', 'rotation', 'four'):
            env, guide = scene(mode)
            env.pose_prior.discriminator = synergy
            guide.scale.fill_(.01)
            if mode == 'four':
                self.assertTrue(collect(env)[:, 6:8].all())
                guide.scale[1] = 0.  # no rotation scale yet
                self.assertFalse(collect(env)[:, 6:8].any())
                guide.scale[1] = .01
                env.curr_ee_goal_orn_quat[:, 2:] = torch.tensor([0., 1.])  # wrist goal already ahead
            self.assertFalse(collect(env)[:, 6:8].any())

    def test_gate_stop_partial_reset_and_crossings(self):
        env, guide = scene('geometry', guidanceEnd=.30)
        env.pose_prior.discriminator = None  # geometric control needs no extra D forwards
        env.pose_prior.pool.allowed = lambda i, d: torch.arange(len(i)) != 0
        env._contact_forces[1, 0, 2] = 1.
        env._dof_pos[2, 0] = .99
        env.curr_ee_goal_cart[3, 2] -= .05
        env.ee_pos[4, 0] = 1.25
        env.ee_pos[5, 0] = .26
        mean = torch.zeros(8, 9)
        mean[6, 5] = -2.
        weights = collect(env, mean)[:, 6:8]
        expected = torch.tensor([[0., 0.], [0., 0.], [0., 0.], [0., 1.],
                                 [0., 0.], [0., 0.], [1., 0.], [1., 1.]])
        torch.testing.assert_close(weights, expected)
        env._contact_forces.zero_()
        env.ee_pos[5, 0] = .19
        self.assertFalse(collect(env)[1, 6:8].any())
        env.ee_pos[5, 0] = .5
        guide.reset(torch.tensor([1]))
        weights = collect(env)[:, 6:8]
        self.assertTrue(weights[1].all())
        self.assertFalse(weights[5].any())
        stats = guide.metrics()
        for radius in ('40', '20'):
            self.assertEqual(stats[f'Guidance/crossings {radius}cm/sugar_box'], 1)
            self.assertAlmostEqual(stats[f'Guidance/wrist error {radius}cm deg/all'], 60., places=4)
        self.assertFalse(guide.metrics())

    def test_same_candidate_and_stable_progress(self):
        env, guide = scene('geometry')
        guide.bank = guide.bank.repeat(1, 2, 1, 1)
        guide.bank[:, 1, 0, 3] = -.6
        guide.entries = guide.bank[..., :3, 3] - .1 * guide.bank[..., :3, 2]
        guide.valid = guide.valid.repeat(1, 2)
        self.assertEqual(collect(env)[0, -1], 0)
        env.ee_pos[:, 0] = -.35
        env.arm_base[:, 0] = -.60
        for k in range(1, 3):
            env.ee_pos[:, 2] = .2 - k * .01
            env.curr_ee_goal_cart.copy_(env.ee_pos - env.arm_base)
            label = collect(env)
            self.assertEqual(label[0, -1], 0)
            self.assertEqual(label[0, 6], float(k == 1))
        guide.valid[0, 0] = False
        label = collect(env)
        self.assertEqual(label[0, -1], 1)
        self.assertEqual(label[1, -1], 0)
        self.assertTrue(label[0, 6])

    def test_rollout_labels_do_not_change_samples_but_update_actor(self):
        plain = run_rollout(make_agent(ESRAPPO))
        for coefficient in (0., .1):
            env, guide = scene(guidanceWeight=coefficient)
            guide.scale.fill_(.001)
            agent = run_rollout(make_agent(ESRAPPO, env=env), defer_update=True)
            labels = agent.memory.get_tensor_by_name('guidance').clone()
            self.assertEqual(tuple(labels.shape), (4, 8, LABEL_WIDTH))
            self.assertTrue(labels.isfinite().all())
            self.assertTrue(labels[:, :, 6:8].any())
            guide.reset(slice(None))
            env.pose_prior.discriminator = None  # PPO epochs must not query D again
            agent.post_interaction(3, 100)
            torch.testing.assert_close(agent.memory.get_tensor_by_name('guidance'), labels)
            for name in ('actions', 'log_prob', 'advantages', 'returns'):
                torch.testing.assert_close(agent.memory.get_tensor_by_name(name), plain.memory.get_tensor_by_name(name),
                                           rtol=0, atol=0)
            changed = any(not torch.equal(a, b) for a, b in zip(agent.policy.parameters(), plain.policy.parameters()))
            self.assertEqual(changed, bool(coefficient))
            self.assertEqual(agent.tracking_data['ESRA / guidance weighted loss'][-1] > 0, bool(coefficient))
            if coefficient:
                fraction = agent.tracking_data['ESRA / aux grad clip fraction'][-1]
                self.assertTrue(0. <= fraction <= 1.)

    def test_real_v4_uneven_batches_and_restore(self):
        features, bank = load_shape_inputs(BANK, ['sugar_box'], 20)
        def create(mode):
            cfg = settings(jointApproach=True, guidance=mode, batchSize=10, updates=2)
            return PosePrior(cfg, torch.as_tensor(features), bank, object_names=['sugar_box'], shape_bank=BANK)
        prior = create('four')
        feed(prior.pool, [.01] * 15)
        stats = prior.update()
        self.assertEqual(stats['updates this rollout'], 2)
        self.assertEqual(stats['pairs this rollout'], 15)
        self.assertEqual(stats['V4 references per update'], 7.5)
        prior.guidance.scale.fill_(.01)
        state = prior.state_dict()
        prior.guidance.choice.fill_(4)
        prior.guidance.scale.zero_()
        prior.load_state_dict(state)
        self.assertTrue(prior.guidance.choice.eq(-1).all())
        self.assertTrue(prior.guidance.scale.eq(.01).all())
        old = create('off')
        old.load_state_dict(state)
        self.assertIsNone(old.guidance)
        prior.load_state_dict(old.state_dict())
        self.assertFalse(prior.guidance.scale.any())
