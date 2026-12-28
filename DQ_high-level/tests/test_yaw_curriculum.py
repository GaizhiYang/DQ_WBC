"""Deterministic tests of the Level02 sampler using tiny, asynchronous fake environments."""
from collections import Counter
import random
from types import SimpleNamespace
import unittest

import torch

from utils.yaw_curriculum import _Lesson, YawCurriculum, ORIGINAL, NEIGHBOR, MIDPOINT, RANDOM
from utils.yaw_metrics import LONG_BOXES
from utils.d1_piper_ik import quat_to_matrix


def settings(mode='adaptive', fraction=1., limit=16):
    return dict(mode=mode, fraction=fraction, offsetDeg=20., maxEpisodes=limit)


def scene(n):
    robot = torch.zeros(n, 13)
    robot[:, 0] = torch.arange(n) + .4
    robot[:, 6] = 1.
    cube = robot.clone()
    cube[:, 0] += 1.
    cube[:, [3, 6]] = 2. ** -.5
    height = torch.linspace(.46, .57, n)
    table = robot.clone()
    table[:, 2] = height - .03
    cmd = torch.zeros(n, 6)
    cmd[:, 4] = table[:, 2]
    return SimpleNamespace(_robot_root_states=robot, _cube_root_states=cube, _table_root_states=table,
                           table_heights=height, table_commands=cmd,
                           vel_line_forward_y_level02=torch.linspace(-.5, -.3, n))


class LessonTest(unittest.TestCase):
    def test_retest_same_side_then_alternate_original_and_midpoint(self):
        lesson = _Lesson(settings(), 1)
        counts = Counter()
        for role, offset, success in [
                (ORIGINAL, 0, False), (NEIGHBOR, 20, False), (NEIGHBOR, -20, True),
                (NEIGHBOR, -20, True), (MIDPOINT, -10, True), (ORIGINAL, 0, False),
                (MIDPOINT, -10, False), (ORIGINAL, 0, False), (MIDPOINT, -10, True),
                (ORIGINAL, 0, True), (MIDPOINT, -5, False)]:
            self.assertEqual((lesson.role, lesson.delta), (role, offset))
            self.assertFalse(lesson.observe(success, counts))
        self.assertEqual(counts['midpoint advances'], 1)
        self.assertEqual(lesson.role, ORIGINAL)
        self.assertTrue(lesson.observe(True, counts))
        self.assertEqual(counts['original mastered'], 1)
        self.assertEqual(counts['post-midpoint original episodes'], 4)
        self.assertEqual(counts['post-midpoint original successes'], 2)

    def test_backup_side_and_three_misses_retreat(self):
        lesson = _Lesson(settings(), -1)
        counts = Counter()
        for won in (False, True, True, False):
            self.assertFalse(lesson.observe(won, counts))
        self.assertEqual(lesson.delta, 20)
        self.assertFalse(lesson.observe(True, counts))
        for _ in range(3):
            self.assertEqual(lesson.delta, 10.)
            lesson.observe(False, counts)
            self.assertEqual(lesson.role, ORIGINAL)
            lesson.observe(False, counts)
        self.assertEqual(lesson.delta, 15.)
        self.assertEqual(counts['midpoint retreats'], 1)

    def test_retire_when_neither_side_repeats(self):
        for wins in ((False, False, False), (False, True, False, False), (False, False, True, False)):
            lesson = _Lesson(settings(), 1)
            counts = Counter()
            for won in wins[:-1]:
                self.assertFalse(lesson.observe(won, counts))
            self.assertTrue(lesson.observe(wins[-1], counts))
            self.assertEqual(counts['no repeatable neighbor'], 1)
            self.assertFalse(counts['repeatable neighbor'])

    def test_repeat_is_same_scene_and_exits_on_budget_or_success(self):
        counts = Counter()
        for wins in ((False,) * 4, (True, True)):
            lesson = _Lesson(settings('repeat', limit=4), 1)
            for j, won in enumerate(wins):
                self.assertEqual((lesson.role, lesson.delta), (ORIGINAL, 0))
                self.assertEqual(lesson.observe(won, counts), j == len(wins) - 1)
        self.assertEqual(counts['budget exhausted'], 1)
        self.assertEqual(counts['original mastered'], 1)


class ResetTest(unittest.TestCase):
    def test_ties_use_local_seed_without_privileging_low_ids(self):
        n = 32
        ids = torch.arange(n)
        failed = torch.zeros(n, dtype=torch.bool)
        def sample(seed):
            s = YawCurriculum(n, ['lipton_tea'], settings('repeat', .25, 1), 'cpu', seed)
            samples = []
            for _ in range(64):
                s.begin_reset(ids)
                s.finish(ids, failed, ~failed)
                samples.append(s.plan[:, 0].clone())
            return torch.stack(samples)
        state = random.getstate()
        draws = sample(44)
        self.assertTrue(torch.equal(draws, sample(44)))
        self.assertFalse(torch.equal(draws, sample(45)))
        self.assertEqual(state, random.getstate())
        self.assertTrue((draws.sum(0) > 0).all())
        self.assertTrue((draws.sum(1) == 8).all())

    def test_invalid_random_episode_preserves_paused_lesson(self):
        s = YawCurriculum(1, ['lipton_tea'], settings(fraction=.5), 'cpu')
        ids = torch.tensor([0])
        for role, valid in ((RANDOM, True), (RANDOM, True), (ORIGINAL, True),
                            (RANDOM, False), (RANDOM, True)):
            s.begin_reset(ids)
            self.assertEqual(s.role.item(), role)
            s.finish(ids, torch.tensor([False]), torch.tensor([valid]))
        s.begin_reset(ids)
        self.assertEqual(s.role.item(), NEIGHBOR)
        self.assertNotIn('Yaw/course/post-midpoint original success rate', s.metrics())

    def test_reproduction_retry_and_not_rotating_in_local_frame(self):
        names = ['other', 'sugar_box']
        s = YawCurriculum(2, names, settings(), 'cpu')
        ids = torch.arange(2)
        env = scene(2)
        s.begin_reset(ids)
        s.apply(env, ids)
        for role in (ORIGINAL, NEIGHBOR):
            s.finish(ids, torch.zeros(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool))
            s.begin_reset(ids)
            self.assertEqual(s.role.tolist(), [RANDOM, role])
            # Retrying an invalid physics reset should use the same source.
            for j in range(2):
                other = scene(2)
                other._robot_root_states[:, 0] = 4.
                other._robot_root_states[:, 3:7] = torch.tensor([0., 0., 1., 0.])
                other._cube_root_states[:, 0] = 5.
                other._table_root_states[:, 2] = .1
                other.table_heights[:] = .13
                other.table_commands[:, 4] = .1
                other.vel_line_forward_y_level02[:] = .47
                s.apply(other, ids)
                self.assertEqual(other._robot_root_states[0, 0].item(), 4.)
                self.assertAlmostEqual(other.vel_line_forward_y_level02[0].item(), .47)
                for attr in ('_robot_root_states', '_table_root_states', 'table_heights',
                             'table_commands', 'vel_line_forward_y_level02'):
                    torch.testing.assert_close(getattr(other, attr)[1], getattr(env, attr)[1])
                torch.testing.assert_close(other._cube_root_states[1, :3], env._cube_root_states[1, :3])
                r = quat_to_matrix(other._cube_root_states[1, 3:7])
                old = quat_to_matrix(env._cube_root_states[1, 3:7])
                angle = torch.tensor(20. if role == NEIGHBOR else 0.).deg2rad()
                expected = torch.tensor([[angle.cos(), -angle.sin(), 0.], [angle.sin(), angle.cos(), 0.],
                                         [0., 0., 1.]])
                torch.testing.assert_close(r, expected @ old)
        s.finish(ids, torch.zeros(2, dtype=torch.bool), torch.tensor([True, False]))
        s.begin_reset(ids)
        self.assertFalse(s.lessons)
        self.assertFalse(s.role.any())
        self.assertEqual(s.metrics()['Yaw/course/invalid episodes'], 1)
        self.assertEqual(s.metrics()['Yaw/course/invalid episodes'], 0)

    def test_budget_is_per_box_and_only_three_boxes_are_repeated(self):
        names = ['other', LONG_BOXES[1], 'banana', LONG_BOXES[0], LONG_BOXES[2]] + ['unused'] * 23
        n = len(names) * 8
        s = YawCurriculum(n, names, settings('repeat', fraction=.25), 'cpu')
        ids = torch.arange(n)
        for _ in range(24):
            s.begin_reset(ids)
            s.apply(scene(n), ids)
            s.finish(ids, torch.zeros(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool))
            which = (s.plan[:, 0] != 0).nonzero().flatten().tolist()
            self.assertEqual(Counter(names[i % 28] for i in which), Counter({k: 2 for k in LONG_BOXES}))
        summary = s.metrics()
        self.assertEqual(summary['Yaw/course/eligible episodes'], 24*24)
        self.assertEqual(summary['Yaw/course/practice episodes'], 23*6)

    def test_asynchronous_pauses_do_not_overwrite_pending_scene(self):
        s = YawCurriculum(1, ['lipton_tea'], settings(fraction=.5), 'cpu')
        ids = torch.tensor([0])
        for i, role in enumerate((RANDOM, RANDOM, ORIGINAL, RANDOM, NEIGHBOR)):
            e = scene(1)
            e._robot_root_states[:, 0] = i
            s.begin_reset(ids)
            s.apply(e, ids)
            self.assertEqual(s.role.item(), role)
            self.assertEqual(e._robot_root_states[0, 0].item(), i if role == RANDOM else 1.)
            s.finish(ids, torch.tensor([False]), torch.tensor([True]))


if __name__ == '__main__':
    unittest.main()
