"""Four V3 jaw-axis geometry, moving frames, supervision window and diagnostics."""
import math
from types import SimpleNamespace
import unittest

import torch

from test_pose_guidance import collect, scene
from utils.d1_piper_ik import quat_to_matrix
from utils.d1_piper_orientation import integrate_rotation_vector


def jaw_scene(version='v3', mode='geometry'):
    env, guide = scene(mode, rayApproach=True, rayVersion='v2', guidanceVersion=version)
    env.rand_control = True
    env.control_freq_low_init, env.control_freq_low = 8, 7
    env.joint_approach = SimpleNamespace(reward_choice=torch.zeros(8, dtype=torch.long))
    guide.scale.fill_(.001)
    return env, guide


def yaw(degrees):
    angle = torch.as_tensor(degrees).float().expand(8).deg2rad() / 2
    zero = torch.zeros_like(angle)
    return torch.stack((zero, zero, angle.sin(), angle.cos()), 1)


def set_wrist(env, degrees):
    env.curr_ee_goal_orn_quat.copy_(yaw(degrees))
    env.ee_orn.copy_(env.curr_ee_goal_orn_quat)


class JawGuidanceTests(unittest.TestCase):
    def test_unsigned_y_axis_and_exact_right_angle_have_valid_shortest_turns(self):
        env, guide = jaw_scene()
        set_wrist(env, [0, 180, 15, -15, 90, 120, 60, -60])
        # A pure twist around Y has a large full wrist error but no jaw error.
        env.ee_orn[0] = torch.tensor([0., .8, 0., .6])
        env.curr_ee_goal_orn_quat[0] = env.ee_orn[0]
        self.assertFalse(collect(env)[:, 7].any())
        labels = collect(env)
        self.assertTrue(labels.isfinite().all())
        self.assertEqual(labels[:, 7].tolist(), [0.] * 4 + [1.] * 4)
        torch.testing.assert_close(labels[4:, 5], torch.tensor([-1., 1., -1., 1.]))
        self.assertTrue((labels[4:, 3:5] == 0.).all())
        self.assertEqual(guide.metrics()['Guidance/rotation labels/all'], 4)

    def test_threshold_uses_predicted_wrist_and_respects_normalized_room(self):
        env, _ = jaw_scene()
        set_wrist(env, [14, 16, 30, 45, 60, 60, 60, 60])
        collect(env)
        mean = torch.zeros(8, 9)
        mean[:, 5] = torch.tensor([1., -1., -.96, -1., -.3, -.3, 0., 0.])
        env._dof_pos[5, 0] = .99  # near a joint limit
        env.curr_ee_goal_orn_quat[6] = yaw(40)[6]  # wrist command already far ahead
        env._contact_forces[7, 0, 0] = .6
        labels = collect(env, mean)
        torch.testing.assert_close(labels[:, 15], torch.tensor([.1, 0., .04, 0., .1, 0., 0., 0.]))
        self.assertTrue(torch.equal(labels[:, 7] > 0, labels[:, 15] > 0))
        env._contact_forces.zero_()
        self.assertFalse(collect(env)[7, 7])

    def test_only_turns_continue_after_two_small_improvements(self):
        for version in ('v3', 'v3_gated'):
            env, guide = jaw_scene(version)
            for step in range(3):
                set_wrist(env, 60 - step)
                env.ee_pos[:, 2] = .20 - .01 * step
                env.curr_ee_goal_cart.copy_(env.ee_pos)
                labels = collect(env)
            self.assertFalse(labels[:, 6].any())
            self.assertEqual(bool(labels[:, 7].all()), version == 'v3')
            stats = guide.metrics()
            self.assertEqual(stats['Guidance/continued turns/all'], 8 if version == 'v3' else 0)

    def test_wrist_ablation_changes_direction_but_keeps_jaw_stop(self):
        turns = {}
        for version in ('v3', 'v3_wrist'):
            env, guide = jaw_scene(version)
            # Change candidate pitch without changing its Y axis.
            guide.bank[:, 0, :3, :3] = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
            collect(env)
            labels = collect(env)
            self.assertTrue(labels[:, 7].gt(0.).all())
            turns[version] = labels[0, 3:6]
            set_wrist(env, 10.)
            self.assertFalse(collect(env)[:, 7].any())
        torch.testing.assert_close(turns['v3'], torch.tensor([0., 0., -1.]))
        self.assertGreater(turns['v3_wrist'][1], .5)

    def test_base_yaw_extrapolates_world_about_up_and_wraps_across_pi(self):
        env, guide = jaw_scene(mode='rotation')
        # Nonzero chassis roll and non-identity object rotation expose wrong
        # multiplication order. Jump from +179 to -179 is a positive 2 deg yaw.
        roll = torch.tensor([[.20, 0., 0., math.sqrt(.96)]]).repeat(8, 1)
        world_z = torch.tensor([[0., 0., 1.]]).expand(8, -1)
        def base(angle):
            return integrate_rotation_vector(roll, world_z * math.radians(angle))
        env._cube_root_states[:, 3:7] = yaw(100)
        env._robot_root_states[:, 3:7] = base(179.)
        collect(env)
        env._robot_root_states[:, 3:7] = base(-179.)
        frames = []
        def score(_features, _ids, poses):
            frames.append(poses)
            return poses[:, 7].abs()  # Either sign of object-frame Y is aligned.
        env.pose_prior.discriminator = score
        labels = collect(env)
        self.assertTrue(labels[:, 7].gt(0).all())
        expected_base = quat_to_matrix(base(-179. + 2 * 7.5 / 7))
        obj_inv = quat_to_matrix(yaw(100)).transpose(1, 2)
        for turn, poses in zip((0, 0, 1, 1), frames[0].chunk(4)):
            corrected = labels[:, 11:14] + turn * labels[:, 3:6] * labels[:, 15:16]
            command = integrate_rotation_vector(env.curr_ee_goal_orn_quat, .06 * corrected)
            r = obj_inv @ expected_base @ quat_to_matrix(command)
            torch.testing.assert_close(poses[:, 3:6], r[:, :, 0], atol=2.e-6, rtol=0.)
            torch.testing.assert_close(poses[:, 6:9], r[:, :, 1], atol=2.e-6, rtol=0.)
        # A partial reset must drop both the old angular velocity and its validation pair.
        guide.reset(torch.tensor([0, 1]))
        env._robot_root_states[:, 3:7] = base(-179. + 2 * 7.5 / 7)
        env._robot_root_states[:2, 3:7] = base(30.)[:2]
        self.assertFalse(collect(env)[:2, 7].any())
        self.assertFalse(guide.expected_turn[:2].any())
        stats = guide.metrics()
        self.assertEqual(stats['Guidance/yaw forecasts/all'], 6)
        self.assertLess(stats['Guidance/base yaw MAE deg/all'], .0001)

    def test_rotation_statistics_distinguish_room_pool_and_d_rejection(self):
        env, guide = jaw_scene(mode='four')
        collect(env)
        guide.metrics()
        env._dof_pos[0, 0] = .99
        env.pose_prior.pool.allowed = lambda i, d: torch.arange(len(i)) != 1
        def score(_features, _ids, poses):
            # Candidate Y aligns with +Y. Reject one feasible turn and
            # prefer the rest. Only six rows should reach D.
            return poses[:, 7] * torch.tensor([-1., 1., 1., 1., 1., 1.]).repeat(4)
        env.pose_prior.discriminator = score
        labels = collect(env)
        self.assertEqual(labels[:, 7].tolist(), [0.] * 3 + [1.] * 5)
        stats = guide.metrics()
        for name in ('all', 'sugar_box'):
            for key, value in (('jaw needed', 8), ('jaw feasible', 7), ('jaw eligible', 6),
                               ('rotation labels', 5), ('rotation label rate', 5 / 6)):
                self.assertAlmostEqual(stats[f'Guidance/{key}/{name}'], value)
        self.assertFalse(guide.metrics())

    def test_no_labels_past_stop_but_keep_first_alignment_at_10cm(self):
        env, guide = jaw_scene()
        collect(env)
        for d in (.39, .19, .09, .08, .5):
            env.ee_pos[:, 0] = d
            env.curr_ee_goal_cart.copy_(env.ee_pos)
            if d == .09:
                set_wrist(env, [10] * 4 + [50] * 4)
            labels = collect(env)
            self.assertEqual(bool(labels[:, 7].any()), d == .39)
        stats = guide.metrics()
        self.assertEqual(stats['Guidance/crossings 10cm/all'], 8.)
        self.assertEqual(stats['Guidance/jaw aligned 10cm/all'], .5)
        self.assertAlmostEqual(stats['Guidance/jaw error 10cm deg/all'], 30., places=4)
