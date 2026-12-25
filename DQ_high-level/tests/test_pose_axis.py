"""Direct ESRA candidate scoring, independent of the simulator."""
import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from test_esra import TinyEnv, make_agent, run_rollout
from test_pose_prior import BANK, frame, prior
from utils.config import POSE_AXIS_MODES, POSE_PRIOR_DEFAULTS
from utils.esra_ppo import ESRAPPO
from utils.grasp_candidates import load_shape_inputs
from utils.pose_prior import PosePrior, axis_match, axis_reward


class AxisRewardTests(unittest.TestCase):
    def test_finite_approach_segment_and_sigma(self):
        # Retreat from the target, pass its backstop, overshoot, or move sideways.
        pos = torch.tensor([[0., 0., z] for z in (0., -.05, -.20, -.25, .05)] + [[.05, 0., -.1]])
        rot = torch.eye(3).repeat(len(pos), 1, 1)
        bank = torch.eye(4).repeat(len(pos), 1, 1, 1)
        expected = torch.tensor([1.] * 3 + [math.exp(-.5)] * 3)
        torch.testing.assert_close(axis_reward(pos, rot, bank), expected)
        torch.testing.assert_close(axis_reward(pos, rot, bank, length=.1, sigma=.1)[2], expected[3])
        torch.testing.assert_close(axis_reward(pos, rot, bank, sigma=.1)[-1], torch.tensor(math.exp(-.125)))

    def test_jaw_symmetry_signed_approach_and_ablations(self):
        pos = torch.tensor([[.05, 0., -.05]]).repeat(5, 1)
        rot = torch.tensor(Rotation.from_euler('zy', [[0, 0], [180, 0], [90, 0],
                                                       [0, 180], [60, 60]], degrees=True).as_matrix()).float()
        bank = torch.eye(4).repeat(5, 1, 1, 1)
        path = math.exp(-.5)
        # The last rotation has cosines 0.5 on both axes.
        support, closing = axis_match(pos, rot, bank)
        torch.testing.assert_close(support[:, 0], path * torch.tensor([1., 1., 1., 0., .25]))
        torch.testing.assert_close(closing[:, 0], torch.tensor([1., 1., 0., 1., .5]))
        expected = {
            'axis': path * torch.tensor([1., 1., 0., 0., .0625]),
            'axis_no_lateral': torch.tensor([1., 1., 0., 0., .0625]),
            'axis_no_approach': path * torch.tensor([1., 1., 0., 1., .25]),
            'axis_no_closing': path * torch.tensor([1., 1., 1., 0., .25]),
            'axis_endpoint': path**2 * torch.tensor([1., 1., 0., 0., .0625]),
        }
        self.assertCountEqual(expected, POSE_AXIS_MODES)
        for mode, values in expected.items():
            with self.subTest(mode=mode):
                torch.testing.assert_close(axis_reward(pos, rot, bank, mode=mode), values)

    def test_one_consistent_grasp_must_supply_all_terms(self):
        # Perfect center with a 90-degree jaw error, correct jaw at 5 cm to the side.
        bank = torch.eye(4).repeat(1, 2, 1, 1)
        bank[0, 0, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
        bank[0, 1, 0, 3] = .05
        for order in [bank, bank.flip(1)]:
            actual = axis_reward(torch.zeros(1, 3), torch.eye(3)[None], order)
            torch.testing.assert_close(actual, torch.tensor([math.exp(-.5)]))

    def test_all_modes_share_nearest_center_gate_cap_stop_and_reset(self):
        for mode in POSE_AXIS_MODES:
            with self.subTest(mode=mode):
                learner = prior(mode, n=6, episodeCap=.6)
                data = frame([0.] * 6)
                learner.candidates[:, 22, 2, 3] = torch.tensor([.20, .15, .10, 0., 0., 0.])
                learner.candidates[:, :22, 2, 3] = .4
                learner.candidates[:, 23:, 2, 3] = .4
                data[3][3] = True
                data[4][4] = 1
                first = learner.step(*data, {})
                expected = torch.tensor([0., .25, .5, 0., 0., .5])
                if mode == 'axis_endpoint':
                    expected[1:3] *= torch.tensor([math.exp(-4.5), math.exp(-2.)])
                torch.testing.assert_close(first, expected)
                self.assertFalse(first.requires_grad)
                data[3].zero_()
                torch.testing.assert_close(learner.step(*data, {})[3:], torch.tensor([0., 0., .1]))
                learner.reset(torch.tensor([3]))
                torch.testing.assert_close(learner.step(*data, {})[3:], torch.tensor([.5, 0., 0.]))

    def test_configured_sigma_and_weight_are_independent_of_discriminator_mapping(self):
        for mapping in ('amp', 'sigmoid'):
            learner = prior('axis', n=1, axisSigma=.025, weight=.3, mapping=mapping)
            reward = learner.step(*frame([.05]), {})
            torch.testing.assert_close(reward, torch.tensor([.3 * math.exp(-2.)]))

    def test_v4_all_objects_in_moving_world_frames(self):
        with np.load(BANK, allow_pickle=False) as bank:
            names = sorted(k[6:] for k in bank.files if k.startswith('grasp/'))
        self.assertEqual(len(names), 45)
        _, candidates, convention = load_shape_inputs(BANK, names, len(names), return_frame=True)
        self.assertEqual(convention, 'piper_tcp')
        target = candidates[torch.arange(45), torch.arange(45) % 30].numpy()
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            with self.subTest(device=device):
                learner = PosePrior(dict(POSE_PRIOR_DEFAULTS, mode='axis'), None, candidates.to(device))
                obj, _, _, pinch, done = (x.to(device) for x in frame([0.] * len(names)))
                for step in range(2):
                    world = Rotation.from_euler('z', np.linspace(-3., 3., len(names)) + .4 * step)
                    obj[:, 3:7] = obj.new_tensor(world.as_quat())
                    obj[:, 0] = .8 + .06 * step
                    tcp = target[:, :3, 3] - .08 * target[:, :3, 2]
                    pos = obj[:, :3] + obj.new_tensor(world.apply(tcp))
                    quat = obj.new_tensor((world * Rotation.from_matrix(target[:, :3, :3])).as_quat())
                    reward = learner.step(obj, pos, quat, pinch, done, {})
                    torch.testing.assert_close(reward, torch.full_like(reward, .5))

    def test_analytic_prior_has_no_discriminator_or_ppo_state(self):
        env = TinyEnv({})
        for mode in ('geometry', *POSE_AXIS_MODES):
            learner = prior(mode)
            self.assertIsNone(learner.discriminator)
            self.assertFalse(hasattr(learner, 'optimizer'))
        env.pose_prior = prior('axis')
        agent = run_rollout(make_agent(ESRAPPO, env=env))
        self.assertNotIn('pose_prior', agent.checkpoint_modules)
        self.assertEqual(env.pose_prior.updates, 0)


if __name__ == '__main__':
    unittest.main()
