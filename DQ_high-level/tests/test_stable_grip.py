"""D1/Piper simultaneous grip/clearance and non-repeatable progress rewards."""
import unittest

import torch

from utils.config import STABLE_GRIP_DEFAULTS
from utils.stable_grip import StableGrip


class StableGripTests(unittest.TestCase):
    def setUp(self):
        self.grip = StableGrip(1, "cpu", STABLE_GRIP_DEFAULTS, .02)

    def step(self, force=(-1., 1.), height=.02, ticks=8):
        no = torch.tensor([False])
        return self.grip.update(torch.tensor([force]), torch.tensor([height]), ticks, no, no).item()

    def test_first_sample_zero_and_real_time_independent_of_number_of_samples(self):
        for ticks, valid_intervals in ((7, 11), (8, 10)):
            self.grip.reset([0])
            self.assertFalse(self.step(ticks=ticks))
            self.assertEqual(self.grip.hold_seconds.item(), 0.)
            self.assertEqual(self.grip.lift_gain.item(), 0.)
            for i in range(valid_intervals):
                self.assertEqual(self.step(ticks=ticks), i == valid_intervals - 1)
            self.assertAlmostEqual(self.grip.hold_seconds.item(), ticks * valid_intervals * .02, places=6)

    def test_mixed_controller_periods_reach_exactly_one_and_a_half_seconds(self):
        self.assertFalse(self.step())  # first valid measurement starts the clock
        for ticks in [7, 8] * 4 + [7]:
            self.assertFalse(self.step(ticks=ticks))
        self.assertTrue(self.step(ticks=8))
        self.assertAlmostEqual(self.grip.hold_seconds.item(), 1.5)

    def test_exact_custom_threshold_counts_controller_ticks(self):
        self.grip = StableGrip(1, "cpu", dict(STABLE_GRIP_DEFAULTS, holdSeconds=1.6),
                               low_dt=.019999999552965164)
        for i in range(11):
            self.assertEqual(self.step(), i == 10)

    def test_finger_loss_resets_both_clocks_even_at_force_threshold(self):
        for force in ((-.5, 1.), (-1., .5), (1., -1.), (-1., 0.)):
            for _ in range(10):
                self.assertFalse(self.step())
            self.assertFalse(self.step(force=force))
            self.assertFalse(self.grip.pinched.item())
            self.assertEqual(self.grip.pinch_ticks.item(), 0)
            self.assertEqual(self.grip.hold_seconds.item(), 0.)
            self.assertAlmostEqual(self.grip.best_seconds.item(), 1.44, places=6)

    def test_losing_clearance_only_resets_success_time_and_records_do_not_repay(self):
        for _ in range(10):
            self.assertFalse(self.step())
        self.assertFalse(self.step(height=.019))
        self.assertEqual(self.grip.hold_seconds.item(), 0.)
        self.assertEqual(self.grip.best_grip.item(), 1.)
        self.assertEqual(self.grip.best_lift.item(), 1.)
        self.assertFalse(self.step(force=(0., 0.)))
        for i in range(11):
            self.assertEqual(self.step(height=.30), i == 10)
            self.assertEqual(self.grip.grip_gain.item(), 0.)
            self.assertEqual(self.grip.lift_gain.item(), 0.)

    def test_lifting_pays_for_new_clearance_only_during_sustained_pinch(self):
        for height, expected in ((.020, 0.), (.005, .25), (.003, 0.), (.015, .5), (.2, .25)):
            self.step(height=height)
            self.assertAlmostEqual(self.grip.lift_gain.item(), expected)
        self.grip.reset([0])
        self.assertFalse(self.grip.pinched.item())
        self.assertEqual(self.grip.best_seconds.item(), 0.)
        self.assertEqual(self.grip.best_grip.item(), 0.)
        self.assertEqual(self.grip.best_lift.item(), 0.)
