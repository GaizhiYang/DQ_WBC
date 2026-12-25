"""The same-position discriminator comparison and its episode boundaries."""
import math
import unittest

import torch

from test_pose_prior import BANK, frame, prior
from utils.config import pose_prior_config
from utils.grasp_candidates import load_shape_inputs
from utils.pose_prior import PosePrior


def delta(**settings):
    defaults = dict(n=2, rewardMode='rotation_delta', weight=4., mapping='sigmoid')
    return prior(**{**defaults, **settings})


def turn(quats):
    quats[:, 2:4] = math.sqrt(.5)  # +90 degrees around Z, xyzw


class PoseRotationDeltaTests(unittest.TestCase):
    def test_all_v4_objects_at_their_reference_centers(self):
        import numpy as np
        from scipy.spatial.transform import Rotation

        with np.load(BANK, allow_pickle=False) as bank:
            names = [k.split('/', 1)[1] for k in bank.files if k.startswith('grasp/')]
        self.assertEqual(len(names), 45)
        n = len(names)
        features, bank = load_shape_inputs(BANK, names, n)
        target = bank[torch.arange(n), torch.arange(n) % bank.size(1)].numpy()
        initial = Rotation.from_matrix(target[:, :3, :3].copy())
        final = initial * Rotation.from_euler('z', np.linspace(-.8, .8, n))
        settings = pose_prior_config({}, dict(mode='full', rewardMode='rotation_delta'))
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            with self.subTest(device=device):
                model = PosePrior(settings, torch.as_tensor(features, device=device), bank.to(device))
                obj, pos, _, pinch, done = (x.to(device) for x in frame([0.] * n))
                pos.copy_(pos.new_tensor(target[:, :3, 3]))
                quat = pos.new_tensor(initial.as_quat())
                self.assertFalse(model.step(obj, pos, quat, pinch, done, {}).any())
                self.assertEqual(model.update()['samples'], n)
                pos[:, 0] += .035
                torch.testing.assert_close(model.step(obj, pos, quat, pinch, done, {}), pos.new_zeros(n))
                self.assertEqual(model.update()['samples'], n)
                pos[:, 0] -= .015
                result = model.step(obj, pos, pos.new_tensor(final.as_quat()), pinch, done, {})

                def direct(rot):
                    matrix = pos.new_tensor(rot.as_matrix())
                    x = torch.cat((10. * pos, matrix[:, :, 0], matrix[:, :, 1]), dim=1)
                    raw = model.discriminator(model.features, model.obj_ids, x)
                    return 1. / (1. + 4. * torch.exp(-10. * raw))

                with torch.no_grad():
                    expected = (4. * (direct(final) - direct(initial))).clamp(-.3, .3)
                torch.testing.assert_close(result, expected, atol=3e-6, rtol=1e-4)
                self.assertEqual(model.update()['samples'], n)

    def test_same_current_position_and_weights_only_executed_negatives(self):
        model = delta()
        calls = []

        def spy(features, ids, pose):
            calls.append((ids, pose))
            return .05 * pose[:, 0] + .02 * pose[:, 4] + bias

        model.discriminator = spy
        bias = .4
        data = frame([.08, .09])
        self.assertFalse(model.step(*data, {}).any())  # discriminator warm-up
        self.assertFalse(calls)
        model.updates = 1
        data[1][:, 0] = .07
        self.assertFalse(model.step(*data, {}).any())  # only the position changed
        bias = -.035  # emulate a PPO boundary with new discriminator weights
        turn(data[2][:1])
        data[2][1].neg_()  # opposite sign represents exactly the same orientation
        reward = model.step(*data, {})
        expected = 4. * (1. / (1. + 4. * math.exp(-.2)) - .2)
        torch.testing.assert_close(reward, torch.tensor([expected, 0.]))
        self.assertFalse(reward.requires_grad)
        self.assertEqual(len(calls), 2)
        ids, pose = calls[-1]
        self.assertEqual(ids.tolist(), [0, 1, 0, 1])
        torch.testing.assert_close(pose[:, 0], torch.full((4,), .7))
        torch.testing.assert_close(pose[:, 4], torch.tensor([1., 0., 0., 0.]))
        self.assertEqual(len(model.samples), 3)
        torch.testing.assert_close(model.samples[-1][1], pose[:2])

    def test_object_frame_and_gate_on_entry(self):
        model = delta(n=4)
        model.discriminator = lambda features, ids, pose: .02 * pose[:, 4]
        model.updates = 1
        data = frame([.3] * 4)
        model.step(*data, {})
        self.assertFalse(model.samples)
        data[1][:, 0] = torch.tensor([.20, .15, .10, .05])
        turn(data[2])
        turn(data[0][3:, 3:7])  # TCP and object co-rotate, relative rotation is unchanged
        result = model.step(*data, {})
        full = 4. * (1. / (1. + 4. * math.exp(-.2)) - .2)
        torch.testing.assert_close(result, torch.tensor([0., .5 * full, full, 0.]))

    def test_clipping_and_positive_budget_do_not_suppress_negative_rewards(self):
        model = delta(episodeCap=.4)
        model.discriminator = lambda features, ids, pose: .1 * pose[:, 4]
        model.updates = 1
        start, turned = frame([.05, .15]), frame([.05, .15])
        turn(turned[2])
        for data, amount in [(start, 0.), (turned, .3), (start, -.3), (turned, .1),
                             (start, -.3), (turned, 0.)]:
            # At 15 cm the weighted change exceeds .3 even after applying the .5 gate.
            torch.testing.assert_close(model.step(*data, {}), torch.full((2,), amount))
        torch.testing.assert_close(model.paid, torch.full((2,), .4))
        torch.testing.assert_close(model._rotation_gaps(), torch.tensor([-.1, -.3]))

    def test_pinch_done_and_independent_resets(self):
        model = delta(n=4, mode='unconditional', mapping='amp')
        model.updates = 1
        model.discriminator = lambda features, ids, pose: .1 * pose[:, 4]
        data = frame([.05] * 4)
        self.assertFalse(model.step(*data, {}).any())
        turn(data[2])
        data[3][0] = True
        data[4][1] = 1
        model.reset(torch.tensor([2]))
        # AMP(0.1) - AMP(0) = 0.0475
        torch.testing.assert_close(model.step(*data, {}), torch.tensor([0., 0., 0., .19]))
        back = frame([.05] * 4)
        torch.testing.assert_close(model.step(*back, {}), torch.tensor([0., 0., -.19, -.19]))
        model.reset(torch.tensor([0]))
        torch.testing.assert_close(model.step(*data[:3], *back[3:], {}), torch.tensor([0., .19, .19, .19]))
        torch.testing.assert_close(model.step(*back, {}), torch.full((4,), -.19))

    def test_learning_samples_match_absolute_and_checkpoint_starts_fresh(self):
        original, model = prior(mapping='sigmoid', n=2), delta()
        data = frame([.06, .12])
        for _ in range(2):
            for learner in (original, model):
                learner.step(*data, {})
            a, b = original.update(), model.update()
            self.assertEqual(a['samples'], 2)
            for key in ('samples', 'loss', 'reference score', 'policy score', 'gradient penalty'):
                self.assertEqual(a[key], b[key])
            turn(data[2])
        torch.testing.assert_close(original.discriminator.state_dict(), model.discriminator.state_dict(),
                                   atol=0, rtol=0)
        state = model.state_dict()
        self.assertEqual(state['rewardMode'], 'rotation_delta')
        with self.assertRaisesRegex(ValueError, 'reward modes'):
            original.load_state_dict(state)
        legacy = original.state_dict()
        legacy.pop('rewardMode')
        original.load_state_dict(legacy)
        with self.assertRaisesRegex(ValueError, 'reward modes'):
            model.load_state_dict(legacy)
        model.load_state_dict(state)
        self.assertFalse(model.has_previous.any() or model.paid.any())
        self.assertFalse(model.step(*frame([.05, .05]), {}).any())


if __name__ == '__main__':
    unittest.main()
