"""First-entry geometry, terminal episode counts and TensorBoard snapshots."""
import math
import unittest
from types import SimpleNamespace

import torch

from test_esra import TinyEnv, make_agent
from test_success_logging import MemoryWriter
from utils.esra_ppo import ESRAPPO
from utils.pose_metrics import GraspPoseMetrics


def tracker(n=4, size=5, **kwargs):
    return GraspPoseMetrics(torch.eye(4).repeat(n, 2, 1, 1), ['sugar_box', 'can'], size, **kwargs)


def observe(t, distance, degrees, grip):
    obj = torch.zeros(len(distance), 13)
    obj[:, 6] = 1.
    pos = torch.zeros_like(obj[:, :3])
    pos[:, 2] = -torch.tensor(distance)
    quat = torch.zeros_like(obj[:, 3:7])
    half = torch.tensor(degrees) * (math.pi / 360.)
    quat[:, 2], quat[:, 3] = half.sin(), half.cos()
    t.observe(obj, pos, quat, torch.as_tensor(grip).bool())


class GraspPoseTests(unittest.TestCase):
    def test_arm_diagnostics_distinguish_request_sent_measured_and_first_events(self):
        t = tracker(2, 2, track_arm=True)
        z = torch.zeros(2, 3)
        identity = torch.tensor([[0., 0., 0., 1.]]).repeat(2, 1)
        yaw = torch.tensor([[0., 0., .5**.5, .5**.5]]).repeat(2, 1)
        env = SimpleNamespace(
            _arm_ik_solution=torch.zeros(2, 6), _arm_position_target=torch.zeros(2, 6),
            _arm_step_start=torch.zeros(2, 6), cfg={'env': {}}, dt=.02, control_freq_low=7,
            _piper_ik=SimpleNamespace(forward=lambda q: (z, torch.eye(3).repeat(2, 1, 1))),
            curr_ee_goal_orn_quat=yaw, curr_ee_goal_cart=z.clone(), last_ee_pos=z.clone(),
            ee_orn=yaw, _robot_root_states=torch.cat((z, yaw), 1),
            curr_dist=torch.full((2,), .15), actions=torch.zeros(2, 9), last_actions=torch.zeros(2, 9),
            finger_ids=[1, 0], _dof_pos=torch.tensor([[-.02, .02], [-.01, .01]]),
            _grip=SimpleNamespace(pinched=torch.zeros(2, dtype=torch.bool)))
        env.curr_ee_goal_cart[:, 2] = .03
        env.last_ee_pos[:, 2] = -.01
        env._arm_ik_solution[:, 3:] = torch.tensor([-1.4, .3, 1.4])
        for frame, distances in enumerate(([.35, .35], [.25, .19], [.18, .10])):
            if frame == 1:
                # A flip before entry in slot 0, on entry in slot 1.
                env._arm_ik_solution.neg_()
                env.actions[0, 6] = -1.
            if frame == 2:
                env._dof_pos.zero_()
                env.last_ee_pos[1, 2] = -.20
            t.record_arm(env)
            observe(t, distances, [30, 60] if not frame else [0, 0], [0, 0])
        ids = torch.arange(2)
        t.finish(ids, torch.zeros(2, dtype=torch.bool))
        data = t.metrics()
        prefix = 'Grasp pose / total / '
        for key, value in [('arm steps', 6), ('jaw error 40cm (deg)', 45.),
                           ('raw IK over budget', 1.), ('sent over budget', 0.),
                           ('request to sent rotation (deg)', 90.), ('sent to measured rotation (deg)', 0.),
                           ('request to sent z (cm)', 3.), ('z tracking failure rate', .5),
                           ('IK flip rate before 20cm', .5), ('near closures', 1),
                           ('width at closure (mm)', 40.)]:
            self.assertAlmostEqual(data[prefix + key], value, delta=.001, msg=key)
        self.assertNotIn('Grasp pose / can / width at closure (mm)', data)
        t.reset(ids)
        env._arm_ik_solution.neg_()
        env.actions.zero_()
        env.curr_ee_goal_orn_quat = identity
        env.last_ee_pos.zero_()
        for dist in (.30, .14):
            t.record_arm(env)
            observe(t, [dist, dist], [0, 0], [0, 0])
        t.finish(ids, torch.ones(2, dtype=torch.bool))
        data = t.metrics()
        self.assertNotIn(prefix + 'width at closure (mm)', data)
        self.assertEqual(data[prefix + 'IK flip rate before 20cm'], 0.)
        self.assertEqual(data[prefix + 'z tracking failure rate'], 0.)
        self.assertEqual(data[prefix + 'arm steps'], 4)

    def test_rotation_is_shortest_world_turn_even_after_pinch_and_on_first_action(self):
        t = tracker(2)
        prefix = 'Grasp pose / total / '
        self.assertNotIn(prefix + 'TCP rotation per episode (deg)', t.metrics())
        obj = torch.zeros(2, 13)
        obj[:, 6] = 1.
        pos = torch.tensor([[0., 0., -.3]]).repeat(2, 1)
        quat = obj[:, 3:7].clone()
        grip = torch.tensor([True, False])
        t.begin_step(quat)
        # Mutate the live tensor as the simulator does. First TCP turns about
        # X, second changes quaternion sign only, while the object also turns.
        quat[0] = torch.tensor([.5**.5, 0., 0., .5**.5])
        quat[1].neg_()
        obj[:, 3:7] = torch.tensor([0., 0., 1., 0.])
        t.observe(obj, pos, quat, grip)
        t.begin_step(quat)
        # Rx(90) -> Ry(90) is a 120-degree SO(3) turn. Yaw 350 wraps to 10.
        a = math.radians(350.) / 2
        quat[0] = torch.tensor([0., .5**.5, 0., .5**.5])
        quat[1] = torch.tensor([0., 0., math.sin(a), math.cos(a)])
        t.observe(obj, pos, quat, grip)
        t.record_reward(torch.ones(2))  # Existing modes do not emit delta tags.
        t.finish(torch.arange(2), grip)
        data = t.metrics()
        suffix = 'TCP rotation per episode (deg)'
        self.assertAlmostEqual(data['Grasp pose / sugar_box / ' + suffix], 210., delta=.001)
        self.assertAlmostEqual(data['Grasp pose / can / ' + suffix], 10., delta=.001)
        self.assertAlmostEqual(data[prefix + suffix], 110., delta=.001)
        self.assertFalse(any('rotation reward' in tag for tag in data))

    def test_signed_episode_totals_partial_reset_and_overwrite(self):
        t = tracker(4, 3, track_delta=True)
        ids = torch.tensor([0, 1])
        wins = torch.tensor([True, False, False, False])
        identity = torch.tensor([[0., 0., 0., 1.]]).repeat(4, 1)
        t.begin_step(identity)
        observe(t, [.3]*4, [60, 90, 30, 0], wins)
        t.record_reward(torch.tensor([.10, -.25, .15, 0.]))
        t.record_reward(torch.tensor([.20, .10, -.05, 0.]))
        t.finish(ids, wins)
        t.reset(ids)
        self.assertTrue(t.totals[ids].eq(0.).all())
        t.begin_step(identity)
        observe(t, [.3]*4, [120, 0, 0, 0], [0]*4)
        t.record_reward(torch.tensor([-.10, .20, -.15, 0.]))
        # Drop the first two episodes, retaining IDs 2 (failed), 3 (zero)
        # and a new episode of ID 0. ID 1 has not finished after the reset.
        t.finish(torch.tensor([2, 3, 0]), wins)
        data = t.metrics()
        for name, expected in [('total', (50., .05, -.10)), ('sugar_box', (75., .075, -.15)),
                               ('can', (0., 0., 0.))]:
            for field, value in zip(t.episode_fields, expected):
                self.assertAlmostEqual(data['Grasp pose / ' + name + ' / ' + field], value, delta=.001)

    def test_ppo_writes_signed_rotation_reward_snapshots(self):
        env = TinyEnv({})
        t = env.pose_metrics = tracker(2, 2, track_delta=True)
        agent = make_agent(ESRAPPO, env=env)
        agent.writer = MemoryWriter()
        t.record_reward(torch.tensor([.25, -.125]))
        t.finish(torch.arange(2), torch.tensor([True, False]))
        agent.write_tracking_data(240, 250)
        self.assertEqual(agent.writer.values('Grasp pose / total / positive rotation reward per episode'),
                         [(.125, 240)])
        self.assertEqual(agent.writer.values('Grasp pose / total / negative rotation reward per episode'),
                         [(-.0625, 240)])

    def test_first_entries_simultaneous_pinch_slip_and_partial_reset(self):
        t = tracker()
        observe(t, [.10, .05, .16, .11], [60, 30, 0, 90], [0, 1, 1, 0])
        observe(t, [.07, .03, .04, .08], [45, 45, 0, 150], [0, 0, 0, 0])
        observe(t, [.04, .12, .02, .03], [0, 90, 30, 90], [1, 1, 1, 0])
        nan = float('nan')
        expected = torch.tensor([[60., 0.], [30., 30.], [nan, nan], [30., 90.]])
        torch.testing.assert_close(t.angles, expected, equal_nan=True, atol=.001, rtol=0.)
        self.assertEqual(t.ever_pinched.tolist(), [True, True, True, False])
        t.reset(torch.tensor([0]))
        self.assertTrue(t.angles[0].isnan().all())
        self.assertFalse(t.ever_pinched[0])
        torch.testing.assert_close(t.angles[1:], expected[1:], equal_nan=True, atol=.001, rtol=0.)

    def test_select_by_segment_and_approach_independently_of_closing_axis(self):
        t = tracker(2)
        # Perfectly aligned jaws on another line must not mask the 90-degree error.
        t.candidates[0, 0, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
        t.candidates[0, 1, 0, 3] = .03
        # Both approaches face away. Choose the closest center as fallback.
        t.candidates[1, :, :3, :3] = torch.diag(torch.tensor([1., -1., -1.]))
        t.candidates[1, 0, 0, 3] = .02
        t.candidates[1, 0, :2, :2] = torch.tensor([[0., 1.], [1., 0.]])
        observe(t, [.04, .04], [0, 180], [0, 0])
        torch.testing.assert_close(t.angles, torch.tensor([[90., 90.], [0., 0.]]))

    def test_completed_window_and_per_object_denominators(self):
        t = tracker(size=3)
        self.assertNotIn('Grasp pose / total / success after pinch', t.metrics())
        observe(t, [.08, .04, .20, .04], [0, 90, 0, 30], [1, 1, 0, 1])
        wins = torch.tensor([True, True, False, False])
        t.finish(torch.tensor([0, 1]), wins)
        t.finish(torch.tensor([2, 3]), wins)
        data = t.metrics()
        self.assertEqual(data['Grasp pose / total / pinched episodes'], 2)
        self.assertEqual(data['Grasp pose / total / successes after pinch'], 1)
        self.assertEqual(data['Grasp pose / can / success after pinch'], .5)
        self.assertEqual(data['Grasp pose / total / entries 5cm'], 2)
        self.assertAlmostEqual(data['Grasp pose / total / jaw error 5cm (deg)'], 60., places=4)
        self.assertNotIn('Grasp pose / sugar_box / jaw error 10cm (deg)', data)
        self.assertNotIn('Grasp pose / sugar_box / success after pinch', data)
        # A simultaneous batch larger than the window retains the last IDs.
        t.finish(torch.tensor([3, 2, 1, 0]), wins)
        data = t.metrics()
        self.assertEqual(data['Grasp pose / total / success after pinch'], 1.)
        self.assertEqual(data['Grasp pose / total / entries 5cm'], 1)
        self.assertEqual(data['Grasp pose / total / jaw error 10cm (deg)'], 45.)

    def test_ppo_logs_only_defined_snapshots_even_when_prior_is_off(self):
        env = TinyEnv({})
        t = env.pose_metrics = tracker(2, 2)
        agent = make_agent(ESRAPPO, env=env)
        agent.writer = MemoryWriter()
        observe(t, [.05, .04], [90, 90], [1, 1])
        t.finish(torch.arange(2), torch.tensor([True, False]))
        agent.write_tracking_data(240, 250)
        t.reset(torch.arange(2))
        t.finish(torch.arange(2), torch.tensor([False, False]))
        agent.write_tracking_data(250, 250)
        self.assertEqual(agent.writer.values('Grasp pose / total / success after pinch'), [(.5, 240)])
        self.assertEqual(agent.writer.values('Grasp pose / can / jaw error 5cm (deg)'), [(90., 240)])
        self.assertEqual(agent.writer.values('Grasp pose / total / entries 5cm'), [(2., 240), (0., 250)])


if __name__ == '__main__':
    unittest.main()
