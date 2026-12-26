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


def make_ray_case(beta=1., n=2, k=1, names=('sugar_box',), version='v1', guidance='off'):
    options = dict(jointApproach=True, rayApproach=True, rayBeta=beta, rayVersion=version)
    if guidance != 'off':
        options.update(mode='full', rewardMode='stepwise', guardedStep=True, guidance=guidance)
    cfg = pose_prior_config({}, options)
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


class RayV2Tests(unittest.TestCase):
    def test_score_progress_direction_bound_backside_and_beta(self):
        for beta in (0., 1.):
            ray, data, table = make_ray_case(beta, n=4, version='v2')
            pos = data[1]
            pos[:] = torch.tensor([[0., 0., -.6], [.6, 0., 0.], [0., 0., .6], [.1, 0., -.6]])
            ray.reset(slice(None), *data[:3], table_heights=table)
            pos[:3] *= .58 / .60
            pos[3, 0] = .08
            def score(r, lateral):
                return 4. / (.4 + r + beta * .10 * lateral**2 / (r*r + .01))
            side = score(.58, .58) - score(.60, .60)
            expected = [score(.58, 0) - score(.60, 0), side, side,
                        score(math.hypot(.60, .08), .08) - score(math.hypot(.60, .10), .10)]
            actual = .5 * ray.step(*data, table_heights=table)
            torch.testing.assert_close(actual, torch.tensor(expected))
            self.assertLessEqual(actual[1], actual[0])

    def test_same_complete_pose_and_zero_distance(self):
        ray, data, table = make_ray_case(k=2, version='v2')
        data[1].zero_()
        # The nearest pose has a 180 degree wrist error. Do not combine its
        # position with the perfect rotation of the other pose.
        ray.bank[:, 0, :2, :2] *= -1.
        ray.valid[1, 1] = False
        ray.reset(slice(None), *data[:3], table_heights=table)
        self.assertEqual(ray.choice.tolist(), [1, 0])
        torch.testing.assert_close(ray.best, torch.tensor([.4 + .1*.16/.17, math.pi/3]))
        data[2][:] = torch.tensor([0., 0., 1., 0.])
        reward = .5 * ray.step(*data, table_heights=table)
        self.assertEqual(ray.choice.tolist(), [0, 0])
        torch.testing.assert_close(reward, 10. - 4. / (.4 + torch.tensor([.4 + .1*.16/.17, math.pi/3])))

    def test_global_progress_switches_and_never_replays(self):
        ray, data, table = make_ray_case(k=2, version='v2')
        pos = data[1]
        pos[:, 0] = 0.
        pos[:, 2] = -1.6
        ray.reset(slice(None), *data[:3], table_heights=table)
        total = torch.zeros(2)
        for i in range(1, 11):
            # One direct jump vs ten small steps ending at the other grasp.
            pos[0] = torch.tensor([.4, 0., 0.])
            pos[1, 2] = -1.6 * (1 - i / 10)
            total += .5 * ray.step(*data, table_heights=table)
        torch.testing.assert_close(total, torch.full((2,), 8.))
        self.assertEqual(ray.choice.tolist(), [1, 0])
        pos[:, 0] = torch.tensor([0., .4])
        self.assertFalse(ray.step(*data, table_heights=table).any())
        info = ray.metrics()
        self.assertAlmostEqual(info['Ray/reward share on switch/all'], .5, places=5)
        self.assertAlmostEqual(info['Ray/reward share before 20cm/all'], (4/.72 - 2.)/16, places=5)

    def test_missing_entry_and_reacquisition_do_not_pay_or_erase_progress(self):
        ray, data, table = make_ray_case(version='v2')
        pos = data[1]
        pos[:, 0] = 0.
        pos[:, 2] = -.4  # initial score 5
        ray.reset(slice(None), *data[:3], table_heights=table)
        table.fill_(0.)  # entry at -10 cm now fails the live table test
        self.assertFalse(ray.step(*data, table_heights=table).any())
        self.assertEqual(ray.choice.tolist(), [-1, -1])
        table.fill_(-1.)
        for scores, expected in (([4., 6.], 0.), ([5., 6.], 0.), ([6., 7.], 1.)):
            pos[:, 2] = .4 - 4. / torch.tensor(scores)
            got = .5 * ray.step(*data, table_heights=table)
            torch.testing.assert_close(got, torch.full((2,), expected))
        ray.valid.zero_()
        ray.reset(slice(None), *data[:3], table_heights=table)
        self.assertFalse(ray.step(*data, table_heights=table).any())
        ray.valid.fill_(True)
        self.assertFalse(ray.step(*data, table_heights=table).any())

    def test_bilateral_contact_and_done_stop_until_individual_reset(self):
        ray, data, table = make_ray_case(n=3, version='v2')
        data[3][0] = True
        data[4][1] = 1
        data[1][:, 2] = -.35
        self.assertEqual(ray.step(*data, table_heights=table).gt(0).tolist(), [False, False, True])
        data[3].zero_()
        data[4].zero_()
        data[1][1, 2] = -.22
        ray.reset(torch.tensor([1]), *data[:3], table_heights=table)
        self.assertFalse(ray.step(*data, table_heights=table).any())
        data[1][:, 2] = -.1
        self.assertEqual(ray.step(*data, table_heights=table).gt(0).tolist(), [False, True, True])

    def test_v2_does_not_retarget_four_point_supervision(self):
        env, guide = scene(rayApproach=True, rayVersion='v2')
        ray, _, _ = make_ray_case(n=8, k=2, version='v2', guidance='four')
        env.joint_approach = ray
        guide.bank, guide.entries, guide.valid = ray.bank, ray.entries, ray.valid
        obj = env._cube_root_states
        env.ee_pos[:, 0] = 1.6
        ray.reset(slice(None), obj, env.ee_pos, env.ee_orn, table_heights=env.table_heights)
        self.assertTrue(collect(env)[:, -1].eq(1).all())
        env.ee_pos[:, 0] = -.3
        ray.step(obj, env.ee_pos, env.ee_orn, env._grip.pinched, torch.zeros(8),
                 table_heights=env.table_heights)
        self.assertTrue(ray.reward_choice.eq(0).all())
        self.assertTrue(collect(env)[:, -1].eq(1).all())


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
