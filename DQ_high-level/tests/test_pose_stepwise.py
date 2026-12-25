"""The stepwise reward, V4 reference builder and online PPO handoff."""
import math
import unittest

import numpy as np
import torch

from test_esra import TinyEnv, make_agent, run_rollout
from test_pose_prior import BANK, frame
from utils.config import pose_prior_config
from utils.esra_ppo import ESRAPPO
from utils.grasp_candidates import load_shape_inputs
from utils.pose_backoff import backoff_references
from utils.pose_prior import JointApproach, PosePrior, joint_pose_error
from utils.pose_samples import distance_bin


def learner(n, **options):
    settings = pose_prior_config({}, dict(mode='full', rewardMode='stepwise',
                                         useBackoff=False, **options))
    return PosePrior(settings, torch.zeros(1, 1024), torch.eye(4).repeat(n, 30, 1, 1),
                     object_names=['sugar_box'])


class StepwiseTests(unittest.TestCase):
    def test_same_candidate_rotation_progress_retreat_and_partial_reset(self):
        bank = torch.eye(4).repeat(2, 2, 1, 1)
        bank[:, 0, :2, :2] *= -1.
        bank[:, 1, 0, 3] = .25
        # Matching only the first candidate's position and the second one's
        # orientation would give zero, while the valid joint distance is .25.
        e = joint_pose_error(torch.zeros(2, 3), torch.eye(3).repeat(2, 1, 1), bank, .02/.06)
        torch.testing.assert_close(e, torch.full((2,), .25))
        data = frame([.25, .25])
        data[2][:, 2:] = torch.tensor([math.sin(.3), math.cos(.3)])
        app = JointApproach(bank, .02, .06)
        app.reset(slice(None), *data[:3])
        self.assertFalse(app.step(*data).any())
        data[2][:, 2:] = torch.tensor([math.sin(.27), math.cos(.27)])
        data[1][1, 0] += .01
        reward = app.step(*data)
        self.assertAlmostEqual(reward[0].item(), math.tanh(.2), places=5)
        self.assertGreater(reward[1].item(), 0)
        self.assertFalse(app.step(*data).any())
        data[3].fill_(True)
        data[2][:, 2:] = torch.tensor([0., 1.])
        self.assertFalse(app.step(*data).any())
        data[3].zero_()
        data[1][:, 0] = .35
        app.reset(torch.tensor([1]), *data[:3])
        data[1][:, 0] = .25
        torch.testing.assert_close(app.step(*data), torch.tensor([0., math.tanh(1.)]))

    def test_inclusive_full_weight_every_step_signed_cap_and_first_contact(self):
        prior = learner(7, episodeCap=.5)
        prior.updates = 1
        raw = .1
        prior.discriminator = lambda features, ids, pose: pose.new_full((len(ids),), raw)
        data = frame([0., .20, .30, .40, .40001, .39, .39])
        data[3][5] = True
        data[4][6] = 1
        expected = .5 * (1./(1. + 4.*math.exp(-1.)) - .2)
        for _ in range(2):
            torch.testing.assert_close(prior.step(*data, {}), torch.tensor([expected]*4 + [0.]*3))
            data[3].zero_()
        raw = 1.
        self.assertAlmostEqual(prior.step(*data, {})[0].item(), .5-2*expected, places=6)
        self.assertFalse(prior.step(*data, {}).any())
        raw = -.1
        self.assertLess(prior.step(*data, {})[3].item(), 0.)
        self.assertAlmostEqual(prior.paid[3].item(), .5)
        prior.reset(torch.tensor([5]))
        self.assertLess(prior.step(*data, {})[5].item(), 0.)

    def test_real_v4_references_use_nearest_position_and_tcp_minus_z(self):
        with np.load(BANK) as z:
            names = sorted(k[6:] for k in z if k.startswith('grasp/'))
        _, bank = load_shape_inputs(BANK, names, len(names))
        bank = bank.float()
        poses, groups = backoff_references(BANK, names, bank)
        self.assertTrue((torch.bincount(groups, minlength=45*15).view(-1, 15)[:, :10] > 0).all())
        p = poses[:, :3] / 10.
        target = bank[groups // 15]
        r = torch.stack([poses[:, 3:6], poses[:, 6:]], dim=-1)
        nearest = (p[:, None] - target[..., :3, 3]).norm(dim=-1).amin(1)
        self.assertTrue((distance_bin((nearest * 1e6).round() / 1e6) == groups % 15).all())
        self.assertTrue((nearest <= .200001).all())
        # Each retained pose belongs to a real V4 ray with unchanged rotation.
        offset = target[..., :3, 3] - p[:, None]
        depth = (offset * target[..., :3, 2]).sum(-1)
        matched = ((target[..., :3, :2] - r[:, None]).abs().amax((-1, -2)) < 1.e-5)
        matched &= (offset - depth[..., None] * target[..., :3, 2]).norm(dim=-1) < 1.e-5
        matched &= (depth >= -1.e-6) & (depth <= .200001)
        self.assertTrue(matched.any(1).all())
        self.assertEqual((nearest < 1.e-6).sum().item(), 1350)

    def test_ppo_updates_only_after_completed_success_and_resets_transient_data(self):
        env = TinyEnv({})
        env.pose_prior = prior = learner(8)
        agent = make_agent(ESRAPPO, env=env)
        data = frame([.1]*8)
        self.assertFalse(prior.step(*data, {}).any())
        run_rollout(agent)
        self.assertEqual(prior.updates, 0)
        prior.pool.finish(torch.arange(8), torch.arange(8) % 2 == 0)
        prior.reset(slice(None))
        before = prior.discriminator.score[-1].weight.detach().clone()
        run_rollout(agent, start=4)
        self.assertEqual(prior.updates, 4)
        self.assertFalse(torch.equal(before, prior.discriminator.score[-1].weight))
        self.assertFalse(prior.step(*data, {}).requires_grad)
        other = learner(8)
        other.load_state_dict(prior.state_dict())
        self.assertEqual(other.updates, 4)
        self.assertFalse(other.pool.history)
        torch.testing.assert_close(other.step(*data, {}), prior.step(*data, {}))

    def test_mixed_bank_updates_on_real_object_with_both_distance_bands(self):
        names = ['sugar_box']
        features, bank = load_shape_inputs(BANK, names, 4)
        settings = pose_prior_config({}, dict(mode='full', rewardMode='stepwise'))
        prior = PosePrior(settings, torch.as_tensor(features), bank, object_names=names, shape_bank=BANK)
        data = frame([0.]*4)
        data[1][:] = bank[:, 0, :3, 3]
        data[1][2:] += torch.tensor([.33, 0., 0.])
        prior.step(*data, {})
        prior.pool.finish(torch.arange(4), torch.tensor([True, False, True, False]))
        stats = prior.update()
        self.assertEqual(stats['eligible groups'], 2.)
        self.assertGreater(stats['V4 references per update'], 0)
        self.assertEqual(stats['V4 fraction within 20cm'], .4)
        self.assertTrue(math.isfinite(stats['loss']))
        self.assertEqual(prior.updates, 4)
        with self.assertRaisesRegex(ValueError, 'backoff'):
            learner(4).load_state_dict(prior.state_dict())
