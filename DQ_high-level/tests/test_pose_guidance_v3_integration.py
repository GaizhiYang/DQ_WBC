"""Exercise jaw guidance through the Ray V2 selector and the CPU ESRA PPO update."""
import math
import unittest
from unittest.mock import patch

import torch

from test_esra import latest, make_agent, run_rollout
from test_pose_guidance import collect
from test_pose_guidance_v2_integration import two_grasps
from utils.esra_ppo import ESRAPPO
from utils.pose_guidance import PoseGuidance
from utils.pose_ray import RayApproach


def jaw_scene(mode='four', version='v3'):
    env = two_grasps()
    env.control_freq_low, env.control_freq_low_init, env.rand_control = 7, 8, True
    prior, ray = env.pose_prior, env.joint_approach
    settings = dict(prior.guidance.cfg, guidance=mode, guidanceVersion=version)
    support = torch.ones(21, 1, 2, dtype=torch.bool)
    prior.guidance = PoseGuidance(settings, ray.bank, prior.obj_ids, support, ray.names)
    prior.guidance.scale.fill_(.001)
    env.joint_approach = RayApproach(ray.bank, .02, .06, settings=settings,
                                     names=ray.names, support=support)
    env.joint_approach.reset(slice(None), env._cube_root_states, env.ee_pos,
                             env.ee_orn, table_heights=env.table_heights)
    return env


class FourV3IntegrationTests(unittest.TestCase):
    def test_pre_action_reference_and_ray_rewards_match_four_v2_across_switches(self):
        env = jaw_scene()
        ray, baseline = env.joint_approach, two_grasps().joint_approach
        self.assertIs(ray.reward_choice, ray.choice)
        choices = []
        for step, y in enumerate((.16, .16, .0, .0)):
            env.control_freq_low = 7 + step % 2
            angle = .025 * step
            env._robot_root_states[:, 5:7] = torch.tensor([math.sin(angle / 2), math.cos(angle / 2)])
            labels = collect(env)
            self.assertTrue(torch.equal(labels[:, -1], baseline.reward_choice.float()))
            choices.append(int(labels[0, -1]))
            env.ee_pos[0, 1] = y
            env.ee_pos[:, 0] -= .01
            env.curr_ee_goal_cart.copy_(env.ee_pos)
            env.progress_buf += 1
            rewards = [r.step(env._cube_root_states, env.ee_pos, env.ee_orn, env._grip.pinched,
                              torch.zeros(8), table_heights=env.table_heights) for r in (baseline, ray)]
            torch.testing.assert_close(*rewards, atol=0, rtol=0)
            self.assertTrue(torch.equal(baseline.reward_choice, ray.reward_choice))
            self.assertTrue(torch.equal(baseline.best, ray.best))
        self.assertEqual(choices, [0, 1, 1, 0])
        self.assertEqual(baseline.metrics(), ray.metrics())

    def test_ablations_separate_base_forecast_and_progress_gate(self):
        # Row 0 is stationary, row 1 just turned 0.03 rad. The first row's mean
        # already closes the jaw gap by 0.012 rad, yet nearly 60 degrees remain.
        labels = {}
        for version in ('v3', 'v3_gated', 'v3_static'):
            env = jaw_scene('geometry', version)
            collect(env)
            env.progress_buf += 1
            env._robot_root_states[1, 5:7] = torch.tensor([math.sin(.015), math.cos(.015)])
            mean = torch.zeros(8, 9)
            mean[:, 3:6] = .2 * torch.tensor([0., math.sqrt(3) / 2, -.5])
            labels[version] = collect(env, mean)
        for version in ('v3', 'v3_static'):
            torch.testing.assert_close(labels[version][:2, 15], torch.full((2,), .1))
        self.assertEqual(labels['v3_gated'][0, 15], 0.)
        torch.testing.assert_close(labels['v3'][0, 3:6], labels['v3_static'][0, 3:6])
        self.assertFalse(torch.allclose(labels['v3'][1, 3:6], labels['v3_static'][1, 3:6]))

    def test_four_point_modes_mask_only_the_requested_correction(self):
        for mode, expected in [('four', [True, True]), ('position', [True, False]),
                               ('rotation', [False, True]), ('geometry', [True, True])]:
            with self.subTest(mode=mode):
                env = jaw_scene(mode)
                if mode == 'geometry':
                    env.pose_prior.discriminator = None
                collect(env)
                labels = collect(env, torch.zeros(8, 9, requires_grad=True))
                self.assertFalse(labels.requires_grad)
                for pair in (labels[:, 6:8], labels[:, 14:16]):
                    self.assertTrue(torch.equal(pair > 0, torch.tensor(expected).expand(8, 2)))

    def test_ppo_learns_from_saved_turns_without_changing_samples_or_returns(self):
        plain = run_rollout(make_agent(ESRAPPO))
        for mode in ('four', 'rotation'):
            with self.subTest(mode=mode):
                env = jaw_scene(mode)
                guide = env.pose_prior.guidance
                with patch.object(guide, 'collect', wraps=guide.collect) as record:
                    agent = run_rollout(make_agent(ESRAPPO, env=env), defer_update=True)
                memory = agent.memory.get_tensor_by_name
                labels = memory('guidance').clone()
                self.assertEqual(tuple(labels.shape), (4, 8, 17))
                self.assertTrue(labels.isfinite().all())
                means = torch.stack([call.args[2] for call in record.call_args_list])
                torch.testing.assert_close(labels[..., 8:14], means[..., :6].clamp(-1., 1.))
                self.assertTrue(labels[..., 7].gt(0).any())
                self.assertTrue(torch.equal(labels[..., 7] > 0, labels[..., 15] > 0))
                # PPO must consume the frozen labels even after reset and without scoring again.
                guide.reset(slice(None))
                env.pose_prior.discriminator = None
                agent.post_interaction(3, 100)
                self.assertTrue(torch.equal(memory('guidance'), labels))
                for key in ('actions', 'log_prob', 'advantages', 'returns'):
                    self.assertTrue(torch.equal(memory(key), plain.memory.get_tensor_by_name(key)))
                self.assertGreater(latest(agent, 'ESRA / guidance rotation loss'), 0.)
                self.assertGreater(latest(agent, 'ESRA / aux grad norm'), 0.)
                self.assertTrue(any(not torch.equal(a, b) for a, b in
                                    zip(agent.policy.parameters(), plain.policy.parameters())))
