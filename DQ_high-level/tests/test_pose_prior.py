"""CPU coverage of the object-frame V4 pose reward and the learner's PPO lifecycle."""
import math
from pathlib import Path
import tempfile
import unittest

import torch
from test_esra import TinyEnv, make_agent, run_rollout
from utils.config import POSE_PRIOR_DEFAULTS
from utils.esra_ppo import ESRAPPO
from utils.pose_prior import PosePrior, object_tcp_pose, pose_vector, style_reward
from utils.grasp_candidates import load_shape_inputs

BANK = Path(__file__).resolve().parents[1] / 'data/asset/d1_shapes/inputs_v4_45.npz'


def prior(mode='full', n=8, **settings):
    f = torch.arange(2048, dtype=torch.float32).reshape(2, -1)
    f[1] = f[1].flip(0)
    return PosePrior(dict(POSE_PRIOR_DEFAULTS, mode=mode, **settings), f, torch.eye(4).repeat(n, 30, 1, 1))


def frame(distances):
    n = len(distances)
    obj = torch.zeros(n, 13)
    obj[:, 6] = 1.
    pos = torch.zeros(n, 3)
    pos[:, 0] = torch.as_tensor(distances)
    return obj, pos, obj[:, 3:7].clone(), torch.zeros(n, dtype=torch.bool), torch.zeros(n, dtype=torch.long)


class PosePriorTests(unittest.TestCase):
    def test_style_mappings_and_legacy_default(self):
        self.assertEqual(POSE_PRIOR_DEFAULTS['mapping'], 'amp')
        scores = torch.tensor([-1., 0., .2, 1., 3.])
        original = torch.tensor([0., .75, .84, 1., 0.])
        torch.testing.assert_close(style_reward(scores), original)
        torch.testing.assert_close(style_reward(scores, 'amp'), original)
        # Closed form independent of the implementation's shifted sigmoid.
        expected = torch.tensor([1. / (1. + 4. * math.exp(-10. * x)) for x in scores.tolist()])
        torch.testing.assert_close(style_reward(scores, 'sigmoid'), expected)
        extremes = style_reward(torch.tensor([-1.e6, 1.e6]), 'sigmoid')
        torch.testing.assert_close(extremes, torch.tensor([0., 1.]))
        with self.assertRaises(ValueError):
            style_reward(scores, 'unknown')

    def test_rotation_diagnostic_uses_mapped_reward_and_ignores_cap(self):
        # The identity frame scores .2, a quarter turn around local Z scores 0.
        sigmoid_gap = .5 * (1. / (1. + 4. * math.exp(-2.)) - .2)
        for mapping, gap in [('amp', .045), ('sigmoid', sigmoid_gap)]:
            with self.subTest(mapping=mapping):
                learner = prior(n=2, mapping=mapping)
                learner.discriminator = lambda features, objects, pose: .2 * pose[:, 3]
                learner.updates = 1
                data = frame([0., 0.])
                data[2][1, 2:4] = math.sqrt(.5)
                actual = learner.step(*data, {})
                self.assertAlmostEqual((actual[0] - actual[1]).item(), gap, places=6)
                learner.paid.fill_(learner.cfg['episodeCap'])
                self.assertFalse(learner.step(*data, {}).any())
                torch.testing.assert_close(learner._rotation_gaps(), torch.tensor([.2, gap]))

    def test_mapping_applies_before_distance_weight_and_episode_cap(self):
        for mapping, zero_reward in [('amp', .375), ('sigmoid', .1)]:
            with self.subTest(mapping=mapping):
                learner = prior(n=4, mapping=mapping, episodeCap=.4)
                learner.updates = 1
                with torch.no_grad():
                    learner.discriminator.score[-1].weight.zero_()
                    learner.discriminator.score[-1].bias.zero_()
                data = frame([.20, .15, .10, .03])
                data[3][3] = True
                expected = torch.tensor([0., .5 * zero_reward, zero_reward, 0.])
                first = learner.step(*data, {})
                torch.testing.assert_close(first, expected)
                self.assertFalse(first.requires_grad)
                data[3].zero_()
                for _ in range(9):
                    learner.step(*data, {})
                torch.testing.assert_close(learner.paid, torch.tensor([0., .4, .4, 0.]))
                torch.testing.assert_close(learner.step(*data, {}), torch.zeros(4))
                learner.reset(torch.tensor([2, 3]))
                torch.testing.assert_close(learner.step(*data, {}), torch.tensor([0., 0., zero_reward, zero_reward]))

    def test_mapping_does_not_change_discriminator_updates_for_identical_samples(self):
        amp = prior(mapping='amp')
        sigmoid = prior(mapping='sigmoid')
        data = frame([.04, .09, .12, .15, .08, .18, .21, .30])
        for step in range(2):
            a, b = amp.step(*data, {}), sigmoid.step(*data, {})
            if step == 0:
                self.assertFalse(a.any() or b.any())
            else:
                self.assertFalse(torch.allclose(a, b))
            metrics_a, metrics_b = amp.update(), sigmoid.update()
            for key in ('loss', 'samples', 'reference score', 'policy score', 'gradient penalty', 'rotation gap 90 deg'):
                self.assertEqual(metrics_a[key], metrics_b[key])
            torch.testing.assert_close(amp.discriminator.state_dict(), sigmoid.discriminator.state_dict(),
                                       atol=0, rtol=0)

    def test_mapping_checkpoint_compatibility(self):
        amp = prior(mapping='amp')
        sigmoid = prior(mapping='sigmoid')
        for model, other, name in [(amp, sigmoid, 'amp'), (sigmoid, amp, 'sigmoid')]:
            state = model.state_dict()
            self.assertEqual(state['mapping'], name)
            prior(mapping=name).load_state_dict(state)
            with self.assertRaises(ValueError):
                other.load_state_dict(state)
        legacy = amp.state_dict()
        del legacy['mapping']
        prior().load_state_dict(legacy)
        with self.assertRaises(ValueError):
            sigmoid.load_state_dict(legacy)

    def test_v4_actual_frame_and_rotation_column_order(self):
        features, grasps = load_shape_inputs(BANK, ['sugar_box', 'can'], 5)
        obj, pos, quat, *_ = frame([0.]*5)
        obj[:, :3] = torch.tensor([1., 2., 3.])
        obj[:, 5:7] = math.sqrt(.5)
        pos[:] = obj[:, :3] + torch.tensor([0., .1, 0.])
        p, r = object_tcp_pose(obj, pos, -quat)
        torch.testing.assert_close(p, torch.tensor([[.1, 0., 0.]]).expand(5, 3))
        torch.testing.assert_close(pose_vector(p, r), torch.tensor(
            [[1., 0., 0., 0., -1., 0., 1., 0., 0.]]).expand(5, 9))
        learner = PosePrior(dict(POSE_PRIOR_DEFAULTS, mode='full'), torch.from_numpy(features), grasps)
        self.assertEqual(learner.obj_ids.tolist(), [0, 1, 0, 1, 0])
        torch.testing.assert_close(learner.candidates[2], grasps[0])

    def test_gate_nearest_candidate_weight_cap_and_latched_grip(self):
        learner = prior(n=6, episodeCap=.65)
        learner.updates = 1
        # Force the maximum style reward, independent of the neural network's initialization.
        with torch.no_grad():
            learner.discriminator.score[-1].weight.zero_()
            learner.discriminator.score[-1].bias.fill_(1.)
        data = frame([.20, .15, .1, .5, .04, .03])
        learner.candidates[3, 22, 0, 3] = .47
        data[3][4] = True
        data[4][5] = 1
        rew = learner.step(*data, {})
        torch.testing.assert_close(rew, torch.tensor([0., .25, .5, .5, 0., 0.]))
        self.assertEqual(learner.samples[0][0].tolist(), [1, 2, 3])
        data[3].zero_()
        data[4].zero_()
        second = learner.step(*data, {})
        torch.testing.assert_close(second, torch.tensor([0., .25, .15, .15, 0., .5]))
        learner.reset(torch.tensor([3, 4]))
        third = learner.step(*data, {})
        torch.testing.assert_close(third, torch.tensor([0., .15, 0., .5, .5, .15]))
        self.assertFalse(third.requires_grad)
        self.assertLessEqual(learner.paid.max().item(), .650001)

    def test_all_v4_objects_with_moving_world_frames(self):
        import numpy as np
        from scipy.spatial.transform import Rotation

        with np.load(BANK, allow_pickle=False) as bank:
            names = [k.split('/', 1)[1] for k in bank.files if k.startswith('grasp/')]
        self.assertEqual(len(names), 45)
        features, grasps = load_shape_inputs(BANK, names, len(names))
        # Place one TCP per object at a known reference, then translate and rotate both together.
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            with self.subTest(device=device):
                learner = PosePrior(dict(POSE_PRIOR_DEFAULTS, mode='full'),
                                    torch.as_tensor(features, device=device), grasps.to(device))
                obj, _, _, pinch, done = (x.to(device) for x in frame([0.] * len(names)))
                target = grasps[torch.arange(len(names)), torch.arange(len(names)) % 30].float()
                expected = pose_vector(target[:, :3, 3], target[:, :3, :3]).to(device)
                for step in range(2):
                    world = Rotation.from_euler('z', np.linspace(-3., 3., len(names)) + .4 * step)
                    obj[:, 3:7] = obj.new_tensor(world.as_quat())
                    obj[:, 0] = .8 + .06 * step
                    pos = obj[:, :3] + obj.new_tensor(world.apply(target[:, :3, 3].numpy()))
                    quat = obj.new_tensor((world * Rotation.from_matrix(target[:, :3, :3].numpy())).as_quat())
                    reward = learner.step(obj, pos, quat, pinch, done, {})
                    torch.testing.assert_close(learner.samples[0][1], expected, rtol=1.e-4, atol=2.e-5)
                    self.assertTrue(torch.isfinite(reward).all())
                    self.assertEqual(reward.gt(0.).sum().item(), step * len(names))
                    self.assertEqual(learner.update()['samples'], len(names))
                self.assertEqual(learner.updates, 8)

    def test_same_object_source_pairs_and_no_far_samples(self):
        learner = prior(n=5)
        learner.candidates[1::2, :, 1, 3] = .02
        data = frame([.01, .3, .22, .04, .8])
        self.assertFalse(learner.step(*data, {}).any())  # first rollout is collection only
        ids, poses = learner.samples[0]
        self.assertEqual(ids.tolist(), [0, 3])
        # Simulate an environment reset overwriting physical state.
        data[1].fill_(10.)
        torch.testing.assert_close(poses[:, 0], torch.tensor([.1, .4]))
        inputs = []
        handle = learner.discriminator.register_forward_pre_hook(lambda m, args: inputs.append(args))
        learner._loss(ids, poses)
        handle.remove()
        _, obj_ids, pair = inputs[0]
        self.assertEqual(obj_ids.tolist(), [0, 1, 0, 1])
        torch.testing.assert_close(pair[:2, 1], torch.tensor([0., .2]))
        torch.testing.assert_close(pair[2:], poses)
        self.assertEqual(learner.update()['samples'], 2)
        self.assertEqual(learner.updates, 4)
        self.assertFalse(learner.step(*data, {}).any())
        self.assertEqual(learner.update(), {'samples': 0})
        self.assertEqual(learner.updates, 4)

    def test_ablation_gradients_and_input_independence(self):
        torch.testing.assert_close(style_reward(torch.tensor([-1., 0., 1., 3.])),
                                   torch.tensor([0., .75, 1., 0.]))
        for mode in ('position', 'unconditional', 'full'):
            with self.subTest(mode=mode):
                learner = prior(mode, n=2)
                torch.manual_seed(43)
                data = frame([.03,.02])
                learner.step(*data, {})
                metrics = learner.update()
                self.assertTrue(all(math.isfinite(x) for x in metrics.values()))
                a = torch.rand(2, 9)
                ids = learner.obj_ids
                f = learner.features
                y = learner.discriminator(f, ids, a)
                if mode == 'position':
                    self.assertAlmostEqual(metrics['rotation gap 90 deg'], 0., places=6)
                    self.assertAlmostEqual(metrics['rotation reward gap 90 deg'], 0., places=6)
                    a[:, 3:] = 50.
                    torch.testing.assert_close(y, learner.discriminator(f, ids, a))
                if mode == 'unconditional':
                    torch.testing.assert_close(y, learner.discriminator(f.flip(0), ids, a))

    def test_geometry_matches_one_complete_pose(self):
        learner = prior('geometry', n=2)
        data = frame([0., 0.])
        data[2][1] = torch.tensor([0., 0., 1., 0.])
        learner.candidates[1, 0, :2, :2] *= -1.
        learner.candidates[1, 0, 0, 3] = .16
        # The matching rotation at a different centre cannot give a perfect score.
        out = learner.step(*data, {})
        self.assertIsNone(learner.discriminator)
        torch.testing.assert_close(out, torch.tensor([.5, .5/math.e]))

    def test_esra_ppo_independent_update_rng_and_checkpoint(self):
        def agent():
            env = TinyEnv({})
            env.pose_prior = prior()
            return make_agent(ESRAPPO, env=env)

        rng = torch.get_rng_state()
        learner = prior()
        learner.step(*frame([.07]*8), {})
        learner.update()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        plain = run_rollout(make_agent(ESRAPPO))
        self.assertNotIn('pose_prior', plain.checkpoint_modules)
        active = agent()
        model = active.esra_env.pose_prior
        model.step(*frame([.05]*8), {})
        before = model.discriminator.score[-1].weight.detach().clone()
        run_rollout(active)
        self.assertEqual(model.updates, 4)
        self.assertFalse(torch.equal(before, model.discriminator.score[-1].weight))
        # The prior has no direct gradients or optimizer parameters in the actor.
        torch.testing.assert_close(plain.policy.state_dict(), active.policy.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(plain.value.state_dict(), active.value.state_dict(), rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp)/'agent_4.pt')
            active.save(path)
            restored = agent()
            restored.load(path)
        other = restored.esra_env.pose_prior
        self.assertEqual(model.updates, other.updates)
        self.assertFalse(other.paid.any())
        self.assertFalse(other.samples)
        for item in (model, other):
            item.step(*frame([.08]*8), {})
            item.update()
        torch.testing.assert_close(model.discriminator.state_dict(), other.discriminator.state_dict(),
                                   atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
