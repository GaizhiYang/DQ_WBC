"""Four V2 command probes, limits, rejection gates and label statistics."""
import math
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F

from test_pose_guidance import collect, scene
from utils.d1_piper_ik import quat_to_matrix
from utils.d1_piper_orientation import integrate_rotation_vector
from utils.pose_guidance import LABEL_WIDTH_V2, direction_loss
from utils.pose_prior import pose_vector


def horizontal(mode='four', version='v2'):
    env, guide = scene(mode, rayApproach=True, rayVersion='v2', guidanceVersion=version)
    # Grasp Rx(90 deg), measured hand Rz(60 deg) Rx(90 deg), outward +Y.
    guide.bank[:, 0, :3, :3] = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    env.ee_orn[:] = torch.tensor([math.sqrt(.375), math.sqrt(.125), math.sqrt(.125), math.sqrt(.375)])
    env.curr_ee_goal_orn_quat.copy_(env.ee_orn)
    env.joint_approach = SimpleNamespace(choice=torch.full((8,), -1), reward_choice=torch.zeros(8).long())
    guide.scale.fill_(1.e-4)
    env.pose_prior.discriminator = lambda f, ids, p: p[:, 1] + p[:, 3]
    collect(env)
    return env, guide


class CommandProbeTests(unittest.TestCase):
    def test_four_queries_reconstruct_clipped_mean_and_scored_increments(self):
        env, guide = horizontal()
        queries = []

        def score(features, ids, poses):
            queries.append(poses)
            return poses[:, 1] + poses[:, 3]

        env.pose_prior.discriminator = score
        env.curr_ee_goal_cart[:, 1] -= .01
        env.curr_ee_goal_orn_quat[:] = integrate_rotation_vector(
            env.ee_orn, torch.tensor([[0., 0., .017]]).expand(8, -1))
        mean = torch.tensor([[-1.4, -.2, -.5, .04, .02, .3, .8, -.6, 1.]]).repeat(8, 1)
        before = [v.clone() for v in (env.curr_ee_goal_cart, env.curr_ee_goal_orn_quat, mean)]
        labels = collect(env, mean.requires_grad_())
        self.assertEqual(labels.shape, (8, LABEL_WIDTH_V2))
        self.assertFalse(labels.requires_grad)
        self.assertTrue(labels[:, 6:8].gt(0).all())
        self.assertEqual(len(queries), 1)
        old = before[2][:, :6].clamp(-1., 1.)
        torch.testing.assert_close(labels[:, 8:14], old)
        for (shift, turn), probe in zip(((0, 0), (1, 0), (0, 1), (1, 1)), queries[0].chunk(4)):
            pos = before[0] + .02 * (old[:, :3] + shift * labels[:, :3] * labels[:, 14:15])
            wrist = before[1]
            rot = integrate_rotation_vector(wrist, .06 * (old[:, 3:] + turn * labels[:, 3:6] * labels[:, 15:16]))
            point = .1 * F.normalize(pos - env._cube_root_states[:, :3], dim=1)
            torch.testing.assert_close(probe, pose_vector(point, quat_to_matrix(rot)), atol=2.e-6, rtol=0.)
        for value, saved in zip((env.curr_ee_goal_cart, env.curr_ee_goal_orn_quat, mean), before):
            torch.testing.assert_close(value, saved, atol=0., rtol=0.)
        # A saturated +X command leaves no room along this oblique tangent.
        # Do not clip only X and teach a different direction.
        before[2][:, 0] = 1.4
        saturated = collect(env, before[2])
        self.assertTrue(saturated[:, 0].gt(0.).all())
        self.assertFalse(saturated[:, 6].any())
        self.assertTrue(saturated[:, 7].gt(0).all())

    def test_one_scalar_respects_command_and_workspace_and_only_trains_tested_amount(self):
        env, _ = horizontal('geometry')
        env.arm_base[:2, 1] = torch.tensor([-.699, -.70])
        env.curr_ee_goal_cart.copy_(env.ee_pos - env.arm_base)
        mean = torch.zeros(8, 9)
        # Old command +0.96 is cancelled by the unexecuted previous target.
        env.curr_ee_goal_cart[2:4, 1] = -.02
        mean[2:4, 1] = torch.tensor([.96, 1.])
        mean[4, 1] = .05
        labels = collect(env, mean)
        torch.testing.assert_close(labels[:5, 14], torch.tensor([.05, 0., .04, 0., .05]), atol=1.e-5, rtol=0.)
        self.assertTrue(labels[:, 7].gt(0).all())
        axis = labels[:, :6].reshape(-1, 2, 3)
        mean[:, :6] += (axis * labels[:, 14:16, None]).flatten(1)
        loss, _ = direction_loss(mean, labels, .1)
        self.assertLess(float(loss), 1.e-12)
        mean[0, 1] -= .02
        loss, _ = direction_loss(mean.requires_grad_(), labels, .1)
        loss.backward()
        self.assertLess(float(mean.grad[0, 1]), 0.)
        self.assertFalse(mean.grad[:, 6:].any())

    def test_world_horizontal_under_base_roll_preserves_descent(self):
        env, guide = horizontal('position')
        env.ee_pos[:, 2] += .09
        roll = math.pi / 4
        env._robot_root_states[:, 3:7] = torch.tensor([math.sin(roll/2), 0., 0., math.cos(roll/2)])
        base = quat_to_matrix(env._robot_root_states[:, 3:7])
        env.curr_ee_goal_cart[:] = (base.transpose(1, 2) @ env.ee_pos[..., None]).squeeze(2)
        mean = torch.zeros(8, 9)
        mean[:, :3] = -.6 * base[:, 2, :]
        labels = collect(env, mean)
        self.assertTrue(labels[:, 6].gt(0).all())
        self.assertFalse(labels[:, 7].any())
        world = (base @ labels[:, :3, None]).squeeze(2)
        torch.testing.assert_close(world, torch.tensor([[0., 1., 0.]]).expand_as(world))
        stats = guide.metrics()
        self.assertEqual(stats['Guidance/downward labels/all'], 8)
        self.assertEqual(stats['Guidance/downward conflict rate/sugar_box'], 0.)
        self.assertEqual(stats['Guidance/conflict given downward/all'], 0.)

    def test_vertical_or_invalid_reference_and_d_rejection(self):
        env, guide = horizontal()
        guide.bank[0, 0] = torch.eye(4)  # vertical approach, still permit wrist corrections
        env.joint_approach.reward_choice[1] = -1
        env._dof_pos[2, 0] = .99
        env._contact_forces[3, 0, 0] = .7
        env.pose_prior.pool.allowed = lambda ids, dist: torch.arange(8) != 4
        env.ee_pos[5, 0] = .18
        env.ee_pos[6, 0] = 1.02
        labels = collect(env)
        self.assertEqual(labels[0, 6], 0.)
        self.assertGreater(labels[0, 7], 0.)
        self.assertEqual(labels[1, -1], -1)
        self.assertFalse(labels[1:7, 6:8].any())
        self.assertTrue(labels[7, 6:8].gt(0).all())
        env.pose_prior.discriminator = lambda f, ids, p: -p[:, 1] - p[:, 3]
        self.assertFalse(collect(env)[:, 6:8].any())

    def test_out_of_bin_shift_cannot_gain_credit_or_suppress_a_valid_turn(self):
        env, guide = horizontal()
        guide.bank = guide.bank.repeat(1, 2, 1, 1)
        # The old command maps 7.99 cm from grasp 1. Adding the proposed
        # shift crosses the 8 cm bin boundary, while rotating stays in place.
        guide.bank[:, 1, :3, 3] = torch.tensor([.1, -.0799, 0.])
        labels = collect(env)
        self.assertFalse(labels[:, 6].any())
        self.assertTrue(labels[:, 7].gt(0).all())

    def test_legacy_conflict_rate_over_active_position_labels(self):
        env, guide = horizontal('geometry', version='v1')
        env.joint_approach.choice.zero_()
        guide.bank[:, 0, :3, :3] = torch.diag(torch.tensor([1., -1., -1.]))
        env.ee_pos[:, 2] += .1
        env.curr_ee_goal_cart.copy_(env.ee_pos)
        mean = torch.zeros(8, 9)
        mean[:6, 2] = -.6
        labels = collect(env, mean)
        self.assertTrue(labels[:, 6].gt(0).all())
        stats = guide.metrics()
        self.assertEqual(stats['Guidance/downward conflict rate/all'], .75)
        self.assertEqual(stats['Guidance/conflict given downward/sugar_box'], 1.)
        self.assertFalse(guide.metrics())
