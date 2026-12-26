"""Crossings, timing, reward allocation and yaw cohorts for the stepwise prior."""
import unittest

import torch

from utils.pose_metrics import GraspPoseMetrics


def frame(t, distance, degrees, pinched, reward=None, *, step_seconds=.16):
    obj = torch.zeros(len(distance), 13)
    obj[:, 6] = 1.
    tcp = obj[:, :3].clone()
    tcp[:, 2] = -torch.tensor(distance)
    quaternion = obj[:, 3:7].clone()
    half = torch.tensor(degrees).deg2rad() * .5
    quaternion[:, 2], quaternion[:, 3] = half.sin(), half.cos()
    t.begin_step(obj[:, 3:7])
    t.observe(obj, tcp, quaternion, torch.tensor(pinched).bool(), step_seconds=step_seconds)
    if reward is not None:
        t.record_reward(torch.tensor(reward))


class StepwiseMetricsTests(unittest.TestCase):
    def test_conversion_elapsed_seconds_and_window_denominators(self):
        t = GraspPoseMetrics(torch.eye(4).repeat(4, 1, 1, 1), ['can', 'sugar_box'], 4)
        total = 'Grasp pose / total / '
        can = 'Grasp pose / can / '
        sugar = 'Grasp pose / sugar_box / '
        rate = 'conversion rate 20cm to 5cm'
        time = 'seconds 20cm to 5cm'
        aligned = 'joint alignment rate 5cm 20deg'
        # 0 leaves the 20 cm radius and returns at the first pinch, 1 crosses
        # both at once, 2 only reaches 5 cm after a slip, 3 never enters.
        frame(t, [.20, .04, .18, .3], [0, 19.99, 0, 0], [0, 1, 0, 0])
        frame(t, [.21, .03, .09, .3], [0]*4, [0, 0, 1, 0], step_seconds=.14)
        frame(t, [.05, .03, .04, .3], [0]*4, [1, 0, 0, 0], step_seconds=.16)
        self.assertNotIn(total + rate, t.metrics())
        failures = torch.zeros(4, dtype=torch.bool)
        t.finish(torch.arange(4), failures)
        data = t.metrics()
        self.assertAlmostEqual(data[total + rate], 2/3)
        self.assertAlmostEqual(data[total + time], .15)
        self.assertAlmostEqual(data[can + rate], .5)
        self.assertAlmostEqual(data[can + time], .30)
        self.assertEqual(data[sugar + rate], 1.)
        self.assertEqual(data[sugar + time], 0.)
        # Exact 5 cm counts for entry but not for strict pose alignment.
        self.assertEqual(data[total + aligned], .25)
        self.assertEqual(data[sugar + aligned], .5)
        # Replace the two converted episodes by two failures.
        ids = torch.tensor([1, 2])
        t.reset(ids)
        frame(t, [.04, .22, .10, .3], [0]*4, [0]*4)
        t.finish(ids, failures)
        data = t.metrics()
        self.assertEqual(data[total + rate], 0.)
        self.assertNotIn(total + time, data)
        self.assertNotIn(sugar + rate, data)
        self.assertEqual(data[total + aligned], 0.)

    def test_alignment_requires_one_pose_one_frame_and_full_rotation(self):
        bank = torch.eye(4).repeat(5, 2, 1, 1)
        bank[:, 1, :2, :2] *= -1.  # second grasp rotated 180 degrees
        bank[:, 1, 2, 3] = -.08
        t = GraspPoseMetrics(bank, ['can'], 5, track_stepwise=True)
        # 0 is close to A but aligned to B, then moves away and aligns to A.
        # 1 matches B although A is closer. 2 turns only after reaching 5 cm.
        # 3 is exactly on the 20 degree boundary. 4 pinches before alignment.
        frame(t, [.01, .035, .01, .01, .01], [180, 180, 30, 20, 45], [0, 0, 0, 0, 1])
        frame(t, [.30, .035, .01, .01, .01], [0, 180, 0, 20, 0], [0, 0, 1, 0, 0])
        self.assertEqual(t.ever_aligned.tolist(), [False, True, True, False, False])
        t.finish(torch.arange(5), torch.tensor([False, False, True, False, False]))
        data = t.metrics()
        self.assertEqual(data['Grasp pose / total / joint alignments 5cm 20deg'], 2)
        self.assertEqual(data['Grasp pose / total / joint alignment rate 5cm 20deg'], .4)

    def test_alignment_uses_object_relative_tcp(self):
        bank = torch.eye(4).repeat(2, 1, 1, 1)
        bank[:, 0, 0, 3] = .10
        t = GraspPoseMetrics(bank, ['can'], 2)
        # The object's +X points along world +Y. Only the first TCP turns with it.
        obj = torch.tensor([[.5, -.2, .4, 0., 0., .5**.5, .5**.5]]).repeat(2, 1)
        pos = obj[:, :3] + torch.tensor([0., .10, 0.])
        quat = obj[:, 3:7].clone()
        quat[1] = torch.tensor([0., 0., 0., 1.])
        t.begin_step(quat)
        t.observe(obj, pos, quat, torch.tensor([True, True]), step_seconds=.14)
        self.assertEqual(t.ever_aligned.tolist(), [True, False])

    def test_entries_and_same_episode_conversion_for_all_modes(self):
        t = GraspPoseMetrics(torch.eye(4).repeat(4, 1, 1, 1), ['can', 'sugar_box'], 4)
        prefix = 'Grasp pose / total / '
        self.assertNotIn(prefix + 'entry rate 5cm', t.metrics())
        frame(t, [.20, .05, .41, .10], [45, 60, 0, 90], [0, 1, 0, 0])
        frame(t, [.08, .09, .40, .05], [30, 0, 0, 0], [1, 0, 0, 1])
        # A slip after first pinch must not create a new 5 cm entry for can.
        frame(t, [.03, .20, .35, .05], [0, 30, 0, 30], [0, 1, 0, 1])
        t.finish(torch.arange(4), torch.tensor([True, True, False, False]))
        data = t.metrics()
        self.assertEqual(t.angles.shape, (4, 2))
        for radius, count in ((40, 4), (20, 3), (10, 3), (5, 2)):
            self.assertEqual(data[prefix + f'entries {radius}cm'], count)
            self.assertEqual(data[prefix + f'entry rate {radius}cm'], count / 4)
        self.assertAlmostEqual(data[prefix + 'jaw error 20cm (deg)'], 65., places=4)
        self.assertEqual(data[prefix + 'successes after 5cm'], 1)
        self.assertEqual(data[prefix + 'success after 5cm'], .5)
        self.assertEqual(data['Grasp pose / can / entry rate 5cm'], 0.)
        self.assertNotIn('Grasp pose / can / success after 5cm', data)
        self.assertNotIn(prefix + 'positive reward before 20cm', data)
        self.assertNotIn(prefix + 'steps 40cm to pinch', data)

    def test_elapsed_actions_and_positive_spend_exclude_nonentries(self):
        t = GraspPoseMetrics(torch.eye(4).repeat(4, 1, 1, 1), ['can', 'sugar_box'], 4,
                             track_stepwise=True)
        # Episode 0 pinches 3 actions after first entering. Episode 1 pinches on
        # entry. Episode 2 never reaches 20 cm. Episode 3 pinches outside 40 cm.
        frame(t, [.40, .45, .32, .50], [0]*4, [0, 0, 0, 1], [.2, 0., .3, 0.])
        frame(t, [.35, .18, .30, .04], [0]*4, [0, 1, 0, 0], [-.1, 0., .2, 0.])
        frame(t, [.20, .05, .45, .04], [0]*4, [0, 0, 0, 0], [.25, 0., 0., 0.])
        frame(t, [.05, .04, .30, .04], [0]*4, [1, 0, 0, 0], [0., 0., 0., 0.])
        frame(t, [.04, .04, .30, .04], [0]*4, [0]*4, [0.]*4)
        t.finish(torch.arange(4), torch.tensor([True, False, False, False]))
        data = t.metrics()
        prefix = 'Grasp pose / total / '
        self.assertEqual(data[prefix + 'pinches after 40cm'], 2)
        self.assertEqual(data[prefix + 'steps 40cm to pinch'], 1.5)
        self.assertAlmostEqual(data[prefix + 'positive reward before 20cm'], .1)
        self.assertAlmostEqual(data[prefix + 'positive stepwise reward per episode'], .95 / 4)
        self.assertAlmostEqual(data[prefix + 'negative stepwise reward per episode'], -.1 / 4)
        self.assertEqual(data['Grasp pose / sugar_box / steps 40cm to pinch'], 0.)
        t.reset(torch.tensor([0, 1]))
        self.assertTrue(t.steps_from_40[:2].isnan().all())
        self.assertTrue(t.positive_before_20[:2].eq(0.).all())
        self.assertAlmostEqual(t.positive_before_20[2].item(), .5)
        t.finish(torch.tensor([0, 1]), torch.zeros(4, dtype=torch.bool))
        updated = t.metrics()
        self.assertNotIn(prefix + 'positive reward before 20cm', updated)
        self.assertNotIn(prefix + 'steps 40cm to pinch', updated)

    def test_reset_yaw_relative_to_rest_grouped_by_object_and_window(self):
        # A rest rotation of +90 degrees about Y makes world Euler yaw ambiguous.
        # Compose Rz(yaw) @ Ry(90) as the object loader does at reset.
        rest = torch.tensor([0., .707, 0., .707]).repeat(6, 1)
        t = GraspPoseMetrics(torch.eye(4).repeat(6, 1, 1, 1), ['can', 'sugar_box'], 6,
                             init_quat=rest)
        obj = torch.zeros(6, 13)
        half = torch.tensor([10., 20., 20., 30., 20., -100.]).deg2rad() * .5
        obj[:, 3:7] = torch.stack((-half.sin(), half.cos(), half.sin(), half.cos()), 1) * .707
        obj[3, 3:7].neg_()
        t.set_initial_pose(torch.arange(6), obj)
        frame(t, [.05, .05, .05, .10, .05, .06], [0]*6, [1]*6)
        wins = torch.tensor([False, True, False, False, False, True])
        t.finish(torch.arange(6), wins)
        data = t.metrics()
        first = 'Grasp pose / sugar_box / initial yaw [0,45) deg / '
        second = 'Grasp pose / sugar_box / initial yaw [-135,-90) deg / '
        self.assertEqual(data[first + 'episodes'], 2)
        self.assertEqual(data[first + 'success rate'], .5)
        self.assertEqual(data[first + 'entries 5cm'], 1)
        self.assertEqual(data[first + 'success after 5cm'], 1.)
        self.assertEqual(data[second + 'success rate'], 1.)
        self.assertNotIn(second + 'success after 5cm', data)
        ids = torch.tensor([1])
        t.reset(ids)
        obj[1] = obj[5]
        t.set_initial_pose(ids, obj)
        frame(t, [.05]*6, [0]*6, [1]*6)
        t.finish(torch.tensor([0, 1]), torch.zeros(6, dtype=torch.bool))
        updated = t.metrics()
        self.assertEqual(updated[first + 'episodes'], 1)
        self.assertNotIn(first + 'success after 5cm', updated)
        self.assertEqual(updated[second + 'episodes'], 2)
        self.assertEqual(updated[second + 'success rate'], .5)
        self.assertEqual(updated[second + 'success after 5cm'], 0.)


if __name__ == '__main__':
    unittest.main()
