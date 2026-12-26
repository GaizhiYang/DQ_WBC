"""Whole-approach ray distance, candidate continuity and pre-action labels."""
import math
import unittest

import torch

from test_pose_guidance import collect, scene
from test_pose_prior import BANK, frame
from utils.config import pose_prior_config
from utils.grasp_candidates import load_shape_inputs
from utils.pose_prior import JointApproach, PosePrior
from utils.pose_ray import RayApproach, ray_errors


def make_ray_case(beta=1., n=2, k=1, names=('sugar_box',)):
    cfg = pose_prior_config({}, dict(jointApproach=True, rayApproach=True, rayBeta=beta))
    bank = torch.eye(4).repeat(n, k, 1, 1)
    if k == 2:
        bank[:, 1, 0, 3] = .4
    support = torch.ones(21, len(names), k, dtype=torch.bool)
    ray = RayApproach(bank, .02, .06, settings=cfg, names=names, support=support)
    data = frame([.1] * n)
    data[1][:, 2] = -.60
    table = torch.full((n,), -1.)
    ray.reset(slice(None), *data[:3], table_heights=table)
    return ray, data, table


class RayTests(unittest.TestCase):
    def test_negative_z_ray_and_wrist_cost(self):
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            xyz = torch.tensor([[.03, .04, -.12], [0., 0., .12], [.03, .04, .12], [0., 0., 0.]], device=device)
            ref = torch.eye(4, device=device).repeat(4, 1, 1)
            ref[:, 0, 3] = .2
            rot = ref[:, :3, :3].clone()
            rot[3, :2, :2] *= -1.
            joint, lateral, phi, _, along = ray_errors(xyz + ref[:, :3, 3], rot, ref, 1. / 3.)
            torch.testing.assert_close(lateral.cpu(), torch.tensor([.05, .12, .13, 0.]))
            torch.testing.assert_close(joint.cpu(), torch.tensor([.13, .12, .13, math.pi / 3.]))
            self.assertAlmostEqual(phi[-1].item(), math.pi, places=5)
            self.assertTrue(along[0] > 0 and along[1] < 0)

    def test_side_progress_whole_approach_and_beta_control(self):
        for beta in (0., 1.):
            ray, data, table = make_ray_case(beta, n=4)
            data[1][:, 2] = torch.tensor([-1.20, -.60, -.30, -.06])
            ray.reset(slice(None), *data[:3], table_heights=table)
            old = JointApproach(ray.bank, .02, .06)
            old.reset(slice(None), *data[:3])
            data[1][:, 0] = .08
            reward = ray.step(*data, table_heights=table)
            expected = [math.tanh(10 * (math.hypot(.1, z) - math.hypot(.08, z) + .02 * beta))
                        for z in (1.2, .6, .3, .06)]
            torch.testing.assert_close(reward, torch.tensor(expected))
            self.assertAlmostEqual(float(reward[1]) * .5, .11286 if beta else .01483, delta=.0001)
            if not beta:
                torch.testing.assert_close(reward, old.step(*data))
            for x in (.1, .08):
                data[1][:, 0] = x
                self.assertFalse(ray.step(*data, table_heights=table).any())

    def test_pose_is_object_relative_and_axial_motion_unchanged(self):
        ray, data, table = make_ray_case()
        obj, pos, quat = data[:3]
        # Rotate object and TCP together, keeping the same relative pose.
        obj[:, 3:7] = quat[:] = torch.tensor([0., 0., 2**-.5, 2**-.5])
        obj[:, 0] = 1.2
        pos[:, 0], pos[:, 1] = 1.2, .1
        self.assertTrue((ray.step(*data, table_heights=table) < 1.e-5).all())
        pos[:, 2] += .02
        gain = math.hypot(.1, .6) - math.hypot(.1, .58)
        torch.testing.assert_close(ray.step(*data, table_heights=table), torch.full((2,), math.tanh(10 * gain)))

    def test_invalid_reference_switch_no_bonus_and_no_replay(self):
        ray, data, table = make_ray_case(k=2)
        pos = data[1]
        self.assertEqual(ray.choice.tolist(), [0, 0])
        pos[:, 0] = .05
        self.assertTrue(ray.step(*data, table_heights=table).gt(0).all())
        pos[:, 0] = .38
        ray.valid[0, 0] = False
        self.assertFalse(ray.step(*data, table_heights=table).any())
        self.assertEqual(ray.choice.tolist(), [1, 0])
        ray.valid[0] = False
        self.assertFalse(ray.step(*data, table_heights=table).any())
        self.assertEqual(ray.choice.tolist(), [-1, 0])
        ray.valid[0, 0] = True
        pos[:, 0] = .1
        self.assertFalse(ray.step(*data, table_heights=table).any())
        pos[:, 0] = .05
        self.assertFalse(ray.step(*data, table_heights=table).any())
        pos[:, 0] = .04
        self.assertTrue(ray.step(*data, table_heights=table).gt(0).all())

    def test_partial_reset_and_threshold_metrics(self):
        ray, data, table = make_ray_case(n=3, names=('sugar_box', 'poker_1'))
        data[1][:, 2] = -.3
        ray.step(*data, table_heights=table)
        data[1][:, 2] = -.1
        ray.step(*data, table_heights=table)
        data[3][0] = True
        data[4][1] = 1
        data[1][:, 0] = .09
        self.assertEqual(ray.step(*data, table_heights=table).gt(0).tolist(), [False, False, True])
        data[3].zero_()
        data[4].zero_()
        ray.reset(torch.tensor([1]), *data[:3], table_heights=table)
        data[1][:, 0] = .08
        self.assertEqual(ray.step(*data, table_heights=table).gt(0).tolist(), [False, True, True])
        info = ray.metrics()
        self.assertEqual(info['Ray/crossings 20cm/all'], 4)
        self.assertEqual(info['Ray/crossings 40cm/sugar_box'], 2)
        self.assertAlmostEqual(info['Ray/lateral error 20cm (cm)/poker_1'], 9., places=4)
        self.assertEqual(info['Ray/reward share both worse/all'], 0.)
        self.assertFalse(ray.metrics())

    def test_reward_share_for_worsening_direction_and_wrist(self):
        ray, data, table = make_ray_case()
        data[1][:, 2] = -.3
        data[2][:, 2:] = torch.tensor([math.sin(.1), math.cos(.1)])
        self.assertTrue(ray.step(*data, table_heights=table).gt(0).all())
        self.assertAlmostEqual(ray.metrics()['Ray/reward share both worse/all'], 1.)

    def test_same_candidate_in_actor_even_before_guidance_start(self):
        env, guide = scene(rayApproach=True)
        ray, _, _ = make_ray_case(n=8, k=2)
        env.joint_approach = ray
        guide.bank, guide.entries, guide.valid = ray.bank, ray.entries, ray.valid
        env.ee_pos[:, 0] = 1.6
        obj = env._cube_root_states
        ray.reset(slice(None), obj, env.ee_pos, env.ee_orn, table_heights=env.table_heights)
        self.assertTrue(ray.choice.eq(1).all())
        labels = collect(env)
        self.assertTrue(labels[:, -1].eq(1).all())
        self.assertFalse(labels[:, 6:8].any())
        # Candidate zero is now closer. The reward and D still see candidate one.
        env.ee_pos[:, 0] = -.3
        ray.step(obj, env.ee_pos, env.ee_orn, env._grip.pinched, torch.zeros(8),
                 table_heights=env.table_heights)
        self.assertTrue(collect(env)[:, -1].eq(1).all())
        ray.valid[2, 1] = False
        before = collect(env).clone()
        reward = ray.step(obj, env.ee_pos, env.ee_orn, env._grip.pinched, torch.zeros(8),
                          table_heights=env.table_heights)
        self.assertEqual(reward[2], 0.)
        self.assertEqual(before[2, -1], 1.)
        self.assertEqual(collect(env)[2, -1], 0.)

    def test_real_v4_shared_support_without_discriminator(self):
        names = ['sugar_box', 'toothpaste_1']
        features, bank = load_shape_inputs(BANK, names, 5)
        cfg = pose_prior_config({}, dict(mode='full', jointApproach=True, rewardMode='stepwise',
                                         guardedStep=True, rayApproach=True, guidance='four'))
        prior = PosePrior(cfg, torch.as_tensor(features), bank, object_names=names, shape_bank=BANK)
        control = RayApproach(bank, .02, .06, settings=cfg, names=names, shape_bank=BANK)
        self.assertTrue(control.valid.any(1).all())
        torch.testing.assert_close(control.valid, prior.guidance.valid)
        torch.testing.assert_close(control.entries, prior.guidance.entries)
