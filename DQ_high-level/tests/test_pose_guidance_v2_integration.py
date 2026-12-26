"""CPU rollout with a real Ray V2 selector, Four V2 labels and the ESRA PPO optimizer."""
import math
import unittest
from unittest.mock import patch

import torch

from test_esra import latest, make_agent, run_rollout
from test_pose_guidance import collect, scene
from utils.d1_piper_orientation import integrate_rotation_vector
from utils.esra_ppo import ESRAPPO
from utils.pose_guidance import PoseGuidance
from utils.pose_ray import RayApproach


def two_grasps():
    env, template = scene(rayApproach=True, rayVersion='v2', guidanceVersion='v2',
                          guidanceWeight=.3, guidanceMargin=.1)
    # Both backoff rays point along +Y and down. Start on +X with a 60-degree
    # twist around the grasp axis. The horizontal correction must leave Z alone.
    h = math.sqrt(3) / 2
    bank = torch.eye(4).repeat(8, 2, 1, 1)
    bank[..., :3, :3] = torch.tensor([[1., 0., 0.], [0., .5, -h], [0., h, .5]])
    bank[:, 1, 1, 3] = .16
    env.ee_pos[:, 0] = .30
    env.ee_orn[:] = torch.tensor([h / 2, -.25, h / 2, .75])
    env.curr_ee_goal_cart.copy_(env.ee_pos)
    env.curr_ee_goal_orn_quat.copy_(env.ee_orn)

    support = torch.ones(21, 1, 2, dtype=torch.bool)
    prior = env.pose_prior
    prior.guidance = PoseGuidance(template.cfg, bank, prior.obj_ids, support, template.names)
    prior.guidance.scale.fill_(.001)
    # Deterministic D prefers +Y and wrist rotations that restore the grasp X axis.
    prior.discriminator = lambda features, ids, pose: pose[:, 1] + pose[:, 3]
    env.joint_approach = RayApproach(bank, .02, .06, settings=template.cfg,
                                     names=template.names, support=support)
    env.joint_approach.reset(slice(None), env._cube_root_states, env.ee_pos, env.ee_orn,
                             table_heights=env.table_heights)
    return env


class FourV2IntegrationTests(unittest.TestCase):
    def test_no_second_search_or_effect_on_ray_v2_rewards(self):
        env = two_grasps()
        ray = env.joint_approach
        self.assertIs(ray.reward_choice, ray.choice)
        settings = dict(env.pose_prior.guidance.cfg, guidanceVersion='v1')
        old = RayApproach(ray.bank, .02, .06, settings=settings, names=ray.names,
                          support=torch.ones(21, 1, 2, dtype=torch.bool))
        old.reset(slice(None), env._cube_root_states, env.ee_pos, env.ee_orn,
                  table_heights=env.table_heights)
        self.assertIsNot(old.reward_choice, old.choice)
        for y in (.02, .16, .15, .0):
            env.ee_pos[0, 1] = y
            env.ee_pos[:, 0] -= .03
            collect(env)
            rewards = [r.step(env._cube_root_states, env.ee_pos, env.ee_orn, env._grip.pinched,
                              torch.zeros(8), table_heights=env.table_heights) for r in (old, ray)]
            torch.testing.assert_close(*rewards, atol=0., rtol=0.)
            self.assertTrue(torch.equal(old.reward_choice, ray.reward_choice))
            self.assertTrue(torch.equal(old.best, ray.best))
        self.assertEqual(old.metrics(), ray.metrics())

    def test_pre_action_reward_choice_pauses_only_the_switching_environment(self):
        env = two_grasps()
        self.assertFalse(collect(env)[:, 6:8].any())
        active = collect(env)
        self.assertTrue(active[:, 6:8].gt(0).all())
        torch.testing.assert_close(active[:, :3], torch.tensor([0., 1., 0.]).expand(8, -1))

        # Only env 0 now prefers grasp 1. Grasp 0 remains a valid entry.
        env.ee_pos[0, 1] = .16
        env.curr_ee_goal_cart.copy_(env.ee_pos)
        env.joint_approach.step(env._cube_root_states, env.ee_pos, env.ee_orn,
                                env._grip.pinched, torch.zeros(8), table_heights=env.table_heights)
        switched = collect(env)
        self.assertEqual(switched[:, -1].tolist(), [1.] + [0.] * 7)
        self.assertFalse(switched[0, 6:8].any())
        self.assertTrue(switched[1:, 6:8].gt(0).all())
        self.assertTrue(collect(env)[0, 6:8].gt(0).all())

    def test_no_duplicate_push_for_progress_in_the_controller_or_actor(self):
        env = two_grasps()
        collect(env)
        # Same measured TCP throughout. Compare a 4 mm or 0.012 rad correction
        # already in the controller with the same correction from the old mean.
        spin = torch.tensor([0., math.sqrt(3) / 2, -.5])
        env.curr_ee_goal_cart[0, 1] += .004
        env.curr_ee_goal_orn_quat[1] = integrate_rotation_vector(env.ee_orn[1], .012 * spin)
        mean = torch.zeros(8, 9)
        mean[2, 1] = .2
        mean[3, 3:6] = .2 * spin
        mean[4, 3:6] = .05 * spin
        labels = collect(env, mean)
        expected = torch.tensor([[0., .1], [.1, 0.], [0., .1], [.1, 0.], [.1, .05]])
        torch.testing.assert_close(labels[:5, 14:16], expected, rtol=0, atol=1.e-5)
        self.assertTrue(torch.equal(labels[:5, 6:8] > 0, expected > 0))

    def test_ppo_reuses_pre_action_means_and_margins_without_changing_sampled_actions(self):
        plain = run_rollout(make_agent(ESRAPPO))
        env = two_grasps()
        guide = env.pose_prior.guidance
        with patch.object(guide, 'collect', wraps=guide.collect) as recorded:
            agent = run_rollout(make_agent(ESRAPPO, env=env), defer_update=True)
        labels = agent.memory.get_tensor_by_name('guidance').clone()
        self.assertEqual(labels.shape, (4, 8, 17))
        self.assertTrue(labels.isfinite().all())
        means = torch.stack([call.args[2] for call in recorded.call_args_list])
        torch.testing.assert_close(labels[..., 8:14], means[..., :6].clamp(-1., 1.))
        active = labels[..., 6:8] > 0
        self.assertTrue(active.flatten(0, 1).any(0).all())
        self.assertTrue(labels[..., 14:16][active].gt(0).all())

        # The environment can reset before PPO. Neither D nor the current scalar
        # margin should replace the targets stored for each sampled decision.
        guide.reset(slice(None))
        env.pose_prior.discriminator = None
        guide.cfg['guidanceMargin'] = 0.
        agent.post_interaction(3, 100)
        torch.testing.assert_close(agent.memory.get_tensor_by_name('guidance'), labels)
        for key in ('actions', 'log_prob', 'advantages', 'returns'):
            torch.testing.assert_close(agent.memory.get_tensor_by_name(key),
                                       plain.memory.get_tensor_by_name(key), atol=0, rtol=0)
        self.assertGreater(latest(agent, 'ESRA / guidance weighted loss'), 0.)
        self.assertGreater(latest(agent, 'ESRA / aux grad norm'), 0.)
        self.assertTrue(any(not torch.equal(a, b) for a, b in
                            zip(agent.policy.parameters(), plain.policy.parameters())))

        control = run_rollout(make_agent(ESRAPPO, env=two_grasps()))
        torch.testing.assert_close(agent.policy.state_dict(), control.policy.state_dict(), atol=0, rtol=0)
