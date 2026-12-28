"""CPU checks for the Level02 angle and episode counters."""
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.pose_metrics import GraspPoseMetrics
from utils.yaw_metrics import YawMetrics


def yaw(degrees):
    half = torch.as_tensor(degrees, dtype=torch.float32) * (math.pi / 360.)
    zero = torch.zeros_like(half)
    return torch.stack((zero, zero, half.sin(), half.cos()), 1)


def scene(names, object_angles, speed, roles=None, rest=None):
    n = len(object_angles)
    zeros = torch.zeros(n)
    bank = torch.eye(4).repeat(n, 1, 1, 1)
    position = torch.zeros(n, 3)
    obj = torch.cat((position, yaw(object_angles)), 1)
    state = SimpleNamespace(
        ee_orn=yaw(zeros), _robot_root_states=torch.cat((position, yaw(zeros)), 1),
        _cube_root_states=obj, curr_ee_goal_orn_quat=yaw(zeros),
        _grip=SimpleNamespace(valid=torch.zeros(n, dtype=torch.bool)))
    pose = GraspPoseMetrics(bank, names, 20, init_quat=yaw(zeros if rest is None else rest))
    metric = YawMetrics(pose)
    metric.reset(torch.arange(n), obj, torch.tensor(speed), None if roles is None else torch.as_tensor(roles))
    return metric, state


def step(m, state, distances, actual, pinched=None, clear=None):
    pos = torch.zeros(len(distances), 3)
    pos[:, 2] = torch.tensor(distances)
    state.ee_orn = yaw(actual)
    state._grip.valid[:] = False if clear is None else torch.tensor(clear).bool()
    flags = state._grip.valid if pinched is None else torch.tensor(pinched).bool()
    m.pose.observe(state._cube_root_states, pos, state.ee_orn, flags)
    m.observe(state)


class YawMetricsTests(unittest.TestCase):
    def test_fixed_eval_corrects_rest_axis_and_preserves_other_objects(self):
        names = ['sugar_box', 'lipton_tea', 'toothpaste_1', 'apple']
        speed = torch.tensor([1., -1., -1., 1.] * 2)
        ids = torch.arange(8)
        m, s = scene(names, [21.] * 8, speed.tolist(), rest=[40., 10., -50., 0.] * 2)
        other = s._cube_root_states[[3, 7]].clone()
        for direction, angle in [('toward', -45.), ('away', 45.)]:
            m.set_eval_orientation(ids, s._cube_root_states, speed, direction)
            m.reset(ids, s._cube_root_states, speed)
            torch.testing.assert_close(m.start_yaw[m.slots], torch.full((6,), angle), atol=5e-5, rtol=0)
            torch.testing.assert_close(s._cube_root_states[[3, 7]], other)
            q = s._cube_root_states[:, 3:7]
            self.assertTrue(((q[:3] * q[4:7]).sum(1).abs() < .00001).all())  # alternate the leading end

    def test_fixed_eval_reports_only_valid_long_box_trials(self):
        from eval_level03_multi import summarize_long_boxes
        rows = [dict(object="sugar_box", success=won, box_valid=valid, belt_vy_mps=vy,
                     ever_pinched=True, box_clear=won, box_jaw_20cm_deg=err)
                for won, valid, vy, err in [(True, True, .4, 10), (False, True, -.4, 20),
                                            (False, False, .3, 80), (False, None, .4, 90)]]
        data = summarize_long_boxes(rows, "toward")
        self.assertEqual((data["episodes"], data["successes"], data["invalid"]), (2, 1, 1))
        self.assertEqual(data['by_object_and_belt']['sugar_box']['+Y']['success_rate'], 1)
        self.assertEqual(data['median_deg']['box_jaw_20cm_deg'], 15)
        self.assertEqual(data['clear_rate'], .5)

    def test_angle_is_relative_to_belt_and_corrects_mesh_resting_rotation(self):
        m, state = scene(['sugar_box', 'lipton_tea', 'toothpaste_1', 'apple'],
                         [45, 225, 35, 45, 30, 60, 1, -40], [1, -1, 1, 1, 1, 1, -1, 1],
                         rest=[0, 0, 45, 0, 0, 0, 45, 0])
        # Identical long-axis directions modulo 180 degrees reverse label with belt sign.
        # A spin after reset must leave the original grouping intact.
        state._cube_root_states[:, 3:7] = yaw([0] * 8)
        step(m, state, [.08] * 8, [0] * 8)
        m.finish(torch.arange(8), torch.ones(8, dtype=torch.bool))
        data = m.metrics()
        self.assertEqual(data['Yaw/random/all/episodes'], 6)
        self.assertEqual(data['Yaw/random/away/episodes'], 4)
        self.assertEqual(data['Yaw/random/other/episodes'], 1)
        self.assertEqual(data['Yaw/random/toward/lipton_tea/-Y/episodes'], 1)
        self.assertEqual(data['Yaw/random/away/toothpaste_1/-Y/episodes'], 1)
        self.assertAlmostEqual(data['Yaw/random/other/jaw error 20cm (deg)'],
                               45 + 180 - math.degrees(3.1202622962310693), places=3)
        self.assertEqual(m.metrics()['Yaw/random/all/episodes'], 0)

    def test_first_entries_target_rotation_and_denominators(self):
        m, s = scene(['sugar_box'], [0, 0, 0, 0], [1, 1, 1, -1])
        s._robot_root_states[:, 3:7] = yaw([30, 30, 30, 30])
        s.curr_ee_goal_orn_quat[:] = yaw([15, 15, 15, 15])
        step(m, s, [.3, .8, .7, .5], [30, 60, 0, 0])
        # Slot 1 crosses all radii on the pinch step. Slot 2 pinches outside
        # 40 cm and subsequent motion must not create any new entries.
        step(m, s, [.15, .02, .7, .6], [60, 240, 0, 0],
             pinched=[0, 1, 1, 0], clear=[0, 1, 0, 0])
        step(m, s, [.04, .04, .04, .6], [15, 0, 0, 0])
        m.finish(torch.arange(4), torch.tensor([False, True, False, False]))
        data = m.metrics()
        prefix = 'Yaw/random/all/'
        self.assertEqual(data[prefix + 'success rate'], .25)
        self.assertEqual(data[prefix + 'pinched episodes'], 2)
        self.assertEqual(data[prefix + 'clear episodes'], 1)
        self.assertEqual(data[prefix + 'entries 5cm'], 2)
        for distance, angle in [(40, 45.), (20, 60.), (10, 37.5)]:
            self.assertEqual(data[prefix + f'entries {distance}cm'], 2)
            self.assertAlmostEqual(data[prefix + f'jaw error {distance}cm (deg)'], angle, places=3)
        self.assertAlmostEqual(data[prefix + 'target error 20cm (deg)'], 45., places=3)
        self.assertAlmostEqual(data[prefix + 'tracking error 20cm (deg)'], 15., places=3)

    def test_subset_resets_roles_and_open_episodes_across_writes(self):
        roles = torch.tensor([0, 1, 2, 3])
        m, state = scene(['sugar_box'], [0] * 4, [1] * 4, roles)
        roles.zero_()
        step(m, state, [.3] * 4, [0, 10, 20, 30])
        m.finish(torch.tensor([0, 2]), torch.tensor([True, False, False, True]))
        a = m.metrics()
        self.assertEqual(a['Yaw/random/all/successes'], 1)
        self.assertEqual(a['Yaw/neighbor/all/episodes'], 1)
        self.assertNotIn('Yaw/original/all/success rate', a)
        self.assertNotIn('Yaw/neighbor/all/jaw error 20cm (deg)', a)
        ids = torch.tensor([0, 2])
        m.pose.reset(ids)
        m.reset(ids, state._cube_root_states, torch.ones(4), roles)
        step(m, state, [.3] * 4, [45, 45, 45, 45])
        m.finish(torch.arange(4), torch.tensor([False, False, True, True]))
        b = m.metrics()
        self.assertEqual(b['Yaw/random/all/success rate'], .5)
        self.assertAlmostEqual(b['Yaw/random/all/jaw error 40cm (deg)'], 45., places=3)
        self.assertAlmostEqual(b['Yaw/original/all/jaw error 40cm (deg)'], 10., places=3)
        self.assertAlmostEqual(b['Yaw/midpoint/all/jaw error 40cm (deg)'], 30., places=3)


if __name__ == '__main__':
    unittest.main()
