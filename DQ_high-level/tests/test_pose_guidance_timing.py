"""Four2 timing uses measured pre-action history, not policy predictions or future samples."""
import math
import unittest
from unittest.mock import patch

import torch

from test_esra import latest, make_agent, run_rollout
from test_pose_guidance import collect, scene
from utils.esra_ppo import ESRAPPO
from utils.pose_guidance import PoseGuidance, TurnTiming, direction_loss
from utils.pose_ray import RayApproach


def timing_scene(timing='adaptive', mode='four', alternatives=False):
    env, guide = scene(mode, rayApproach=True, rayVersion='v2', guidanceVersion='v2', guidanceTiming=timing)
    prior = env.pose_prior
    bank = guide.bank
    support = torch.ones(21, 1, 2 if alternatives else 1, dtype=torch.bool)
    if alternatives:
        bank = bank.repeat(1, 2, 1, 1)
        # The second grasp is exactly jaw-aligned, but far from the hand.
        c = math.sqrt(.75)
        bank[:, 1, :3, :3] = torch.tensor([[.5, -c, 0.], [c, .5, 0.], [0., 0., 1.]])
        bank[:, 1, 0, 3] = -.6
        guide = PoseGuidance(guide.cfg, bank, prior.obj_ids, support, guide.names)
        prior.guidance = guide
    guide.scale.fill_(.0001)
    env.joint_approach = RayApproach(bank, .02, .06, settings=guide.cfg, names=guide.names, support=support)
    env.joint_approach.reset(slice(None), env._cube_root_states, env.ee_pos, env.ee_orn,
                             table_heights=env.table_heights)
    return env, guide


def sample(env, distance, yaw=60., wrist=-.2):
    env.ee_pos[:, 0] = distance
    env.ee_orn[:, 2] = math.sin(math.radians(yaw) / 2)
    env.ee_orn[:, 3] = math.cos(math.radians(yaw) / 2)
    env.curr_ee_goal_cart.copy_(env.ee_pos)
    env.curr_ee_goal_orn_quat.copy_(env.ee_orn)
    mean = torch.zeros(8, 9)
    mean[:, 5] = wrist  # 0.2 x 0.06 rad progress cancels the original 0.1 proposal
    return collect(env, mean)


class TimingTests(unittest.TestCase):
    def test_object_relative_pace_and_asynchronous_reset(self):
        history = TurnTiming(torch.zeros(2, 3, 4, 4))
        jaw = torch.tensor([[1., 1., 1.]]).repeat(2, 1)
        start = torch.ones_like(jaw)
        for _ in range(3):
            _, ready = history.measure(start, jaw, .25)
            self.assertFalse(ready.any())
        history.reset(torch.tensor([1]))
        d = torch.tensor([[.5, .5, 1.1]]).repeat(2, 1)
        missing, ready = history.measure(d, jaw - torch.tensor([0., .6, 0.]), .25)
        # First grasp falls behind, second is improving fast enough, last is receding.
        torch.testing.assert_close(missing[0], torch.tensor([.25, -.15, 0.]))
        self.assertEqual(ready.tolist(), [True, False])
        for i in range(3):
            missing, ready = history.measure(d, jaw, .25)
            self.assertEqual(ready.tolist(), [True, i == 2])
        torch.testing.assert_close(missing[1], torch.zeros(3))

    def test_reopen_only_the_two_progress_vetoes(self):
        for mode in ('off', 'adaptive', 'selected', 'always'):
            env, guide = timing_scene(mode)
            for d in (.82, .75, .68):
                label = sample(env, d)
            self.assertEqual(bool(label[:, 7].any()), mode == 'always')
            guide.finish_rollout()
            guide.metrics()  # crossing a logging or rollout boundary must not clear history
            label = sample(env, .61)
            self.assertEqual(bool(label[:, 7].gt(0).all()), mode != 'off')
            self.assertEqual(label.shape, (8, 17))
            if mode != 'off':
                torch.testing.assert_close(label[:, 15], torch.full((8,), .1))
                self.assertTrue((label[:, 5] < -.99).all())
                mean = label[:, 8:14].clone().requires_grad_()
                loss, _ = direction_loss(mean, label, .1)
                loss.backward()
                self.assertTrue(mean.grad[:, 5].gt(0.).all())
            # The existing partial correction is still 0.05, never a full push.
            partial = sample(env, .54, wrist=-.05)
            torch.testing.assert_close(partial[:, 15], torch.full((8,), .05), atol=1.e-5, rtol=0.)
        for mode in ('off', 'adaptive'):
            env, _ = timing_scene(mode)
            for i in range(4):
                label = sample(env, .8 - .08*i, yaw=60.-i, wrist=0.)
            self.assertEqual(bool(label[:, 7].any()), mode == 'adaptive')  # two improving steps

    def test_each_valid_candidate_has_its_own_history(self):
        for mode in ('adaptive', 'selected'):
            env, guide = timing_scene(mode, alternatives=True)
            # Exclude the aligned alternative via fixture or live table screening.
            guide.valid[0, 1] = False
            guide.entries[1, 1, 2] = -.3
            guide.valid[2] = False
            # Exchanging the two fingers does not make a timely option late.
            guide.bank[3, 1, :3, :2] *= -1
            for i in range(4):
                labels = sample(env, .85 - .07*i)
            self.assertTrue(labels[:, -1].eq(0).all())
            expected = [True, True, False] + [mode == 'selected'] * 5
            self.assertEqual((labels[:, 7] > 0).tolist(), expected)
            stats = guide.metrics()
            self.assertEqual(stats['GuidanceTiming/ready/all'], 7)
            self.assertAlmostEqual(stats['GuidanceTiming/late/all'], sum(expected))
            self.assertTrue(all(math.isfinite(x) for x in stats.values()))

    def test_detector_does_not_bypass_safety_pool_switch_or_discriminator(self):
        env, guide = timing_scene()
        env.pose_prior.pool.allowed = lambda ids, d: torch.zeros_like(d, dtype=torch.bool)
        for d in (.87, .80, .73):
            sample(env, d)
        env.pose_prior.pool.allowed = lambda ids, d: torch.arange(8) != 0
        env._contact_forces[1, 0, 0] = .9
        env._dof_pos[2, 0] = .99
        env.joint_approach.reward_choice[3] = -1
        guide.choice[4] = -1
        guide.reset(torch.tensor([5]))
        wrist = torch.full((8,), -.2)
        wrist[6] = -1.
        lab = sample(env, .66, wrist=wrist)
        self.assertFalse(lab[:7, 7].any())
        self.assertGreater(lab[7, 7], 0)
        stats = guide.metrics()
        self.assertEqual(stats['GuidanceTiming/tested/all'], 1)
        self.assertEqual(stats['GuidanceTiming/positive/all'], 1)
        self.assertEqual(stats['GuidanceTiming/full weight/all'], 1)
        env.pose_prior.discriminator = lambda f, i, p: -p[:, 3]
        self.assertFalse(sample(env, .59)[:, 7].any())
        stats = guide.metrics()
        self.assertEqual(stats['GuidanceTiming/acceptance/all'], 0.)
        self.assertEqual(stats['Guidance/turn before 60cm/all'], 1/6)
        self.assertFalse(guide.metrics())
        guide.restore(torch.full((2,), .0001))
        self.assertFalse(guide.turn_history.filled.any())
        self.assertFalse(guide.had_turn.any())

    def test_timely_approach_matches_original_and_never_changes_ray(self):
        base, _ = timing_scene('off')
        timed, _ = timing_scene()
        for i, d in enumerate((.85, .82, .79, .76, .73, .70, .70, .72, .18)):
            outcomes = []
            for env in (base, timed):
                # Actual jaw progress outpaces the closing distance.
                labels = sample(env, d, yaw=60.-4.*i)
                ray = env.joint_approach
                reward = ray.step(env._cube_root_states, env.ee_pos, env.ee_orn, env._grip.pinched,
                                  torch.zeros(8), table_heights=env.table_heights)
                outcomes.append((labels, reward, ray.reward_choice, ray.best))
            torch.testing.assert_close(*outcomes, rtol=0., atol=0.)
        self.assertEqual(timed.pose_prior.guidance.metrics()['GuidanceTiming/late/all'], 0)

    def test_ppo_keeps_original_actions_and_uses_pre_action_labels(self):
        env, guide = timing_scene()
        control = run_rollout(make_agent(ESRAPPO, env=timing_scene('off')[0]))
        steps = iter((.86, .79, .72, .65))
        original = guide.collect

        def observe(env, prior, mean):
            env.ee_pos[:, 0] = next(steps)
            env.curr_ee_goal_cart.copy_(env.ee_pos)
            env.curr_ee_goal_orn_quat[:, 2] = math.sin(math.radians(58.) / 2)
            env.curr_ee_goal_orn_quat[:, 3] = math.cos(math.radians(58.) / 2)
            return original(env, prior, mean)

        with patch.object(guide, 'collect', side_effect=observe):
            agent = run_rollout(make_agent(ESRAPPO, env=env), defer_update=True)
        labels = agent.memory.get_tensor_by_name('guidance').clone()
        self.assertTrue(labels[-1, :, 7].gt(0).any())
        self.assertGreater(guide.metrics()['GuidanceTiming/positive/all'], 0)
        guide.reset(slice(None))
        env.pose_prior.discriminator = None
        agent.post_interaction(3, 100)
        self.assertGreater(latest(agent, 'ESRA / guidance weighted loss'), 0.)
        torch.testing.assert_close(agent.memory.get_tensor_by_name('guidance'), labels)
        for key in ('actions', 'log_prob', 'advantages', 'returns'):
            torch.testing.assert_close(agent.memory.get_tensor_by_name(key),
                                       control.memory.get_tensor_by_name(key), atol=0, rtol=0)
