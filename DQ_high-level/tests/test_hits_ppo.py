"""HITSPPO (utils/hits_ppo.py): the vendored PPO update plus the HITS replay loss.

The environment side is the margin tests' FakeEnv in replay mode; the agent
sees the same states, actions, rewards and infos["hits"] as in training.
"""

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "third_party/skrl"))

from skrl.agents.torch.ppo import PPO
from skrl.memories.torch import RandomMemory
from skrl.resources.preprocessors.torch import RunningStandardScaler

from test_hits_replay import ACTIONS, FRAME, FRAMES, PREFIX, frame, replay_env
from utils.hits_ppo import HITSPPO
from utils.observation_history import ObservationHistory

OBS = FRAMES * FRAME
ROLLOUTS = 4


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.device, self.num_actions = torch.device("cpu"), ACTIONS
        self.stacked_history_frames, self.num_features = FRAMES, PREFIX
        self.linear = torch.nn.Linear(OBS, ACTIONS)
        self.log_std = torch.nn.Parameter(torch.zeros(ACTIONS))

    def act(self, inputs, role="policy"):
        mean = self.linear(inputs["states"])
        self.distribution = torch.distributions.Normal(mean, self.log_std.exp())
        action = self.distribution.rsample()
        taken = inputs.get("taken_actions", action)
        return action, self.distribution.log_prob(taken).sum(-1, keepdim=True), {"mean_actions": mean}

    def get_entropy(self, role="policy"):
        return self.distribution.entropy()

    def set_mode(self, mode):
        self.train(mode == "train")


class TinyValue(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.linear = torch.nn.Linear(OBS, 1)

    def act(self, inputs, role="value"):
        return self.linear(inputs["states"]), None, {}

    def set_mode(self, mode):
        self.train(mode == "train")


def make_agent(agent_class, env):
    torch.manual_seed(0)
    models = {"policy": TinyPolicy(), "value": TinyValue()}
    cfg = dict(rollouts=ROLLOUTS, learning_epochs=2, mini_batches=2, learning_rate=1e-3, grad_norm_clip=1.,
               clip_predicted_values=True, value_clip=.2, entropy_loss_scale=0.,
               state_preprocessor=RunningStandardScaler, state_preprocessor_kwargs={"size": OBS, "device": "cpu"},
               value_preprocessor=RunningStandardScaler, value_preprocessor_kwargs={"size": 1, "device": "cpu"},
               experiment=dict(write_interval=0, checkpoint_interval=0))
    kwargs = {"hits_env": env} if agent_class is HITSPPO else {}
    agent = agent_class(models=models, memory=RandomMemory(ROLLOUTS, env.num_envs, device="cpu"), cfg=cfg,
                        observation_space=OBS, action_space=ACTIONS, device="cpu", **kwargs)
    agent.init()
    return agent


def train(agent_class, episodes=4, **settings):
    """Episodes of the FakeEnv approach task in the trainer's order, PPO updates every 4 steps."""
    margin = {"hitsRescoreInterval": 1}
    margin.update(settings)
    env = replay_env(2, **margin)
    agent = make_agent(agent_class, env)
    history = ObservationHistory(FRAMES)
    torch.manual_seed(1)
    num, ids, timestep = env.num_envs, torch.arange(env.num_envs), 0
    for _ in range(episodes):
        env._cube_root_states[:, 0] = env._table_root_states[:, 0] = 1.0
        env.ee_pos[:, 0] = .6
        env.progress_buf[:] = 0
        env.pick_success[:] = False
        env._reset_margin_state(ids)
        states = history.update(frame(env, 0), reset_mask=torch.ones(num, dtype=torch.bool))
        for step in range(1, 10):
            with torch.no_grad():  # as skrl's SequentialTrainer
                actions = agent.act(states, timestep, 1000)[0]
            env.global_step_counter += 1
            env.progress_buf += 1
            env.ee_pos[:, 0] = .6 + min(step / 6, 1.) * .4
            env._margin_step_update()
            env.hits_reward_fixed[:] = .1
            env.hits_reward_command_raw[:] = 0.
            env.pick_success[:] = step == 9
            env._hits_pick_up_efficiency()
            env._record_hits_transition()
            rewards = (env.hits_reward_fixed + 50. * env.pick_success.float())[:, None]
            next_states = history.update(frame(env, step), advance=True)
            terminated = env.pick_success[:, None].clone()
            agent.record_transition(states, actions, rewards, next_states, terminated,
                                    torch.zeros_like(terminated), env.extras, timestep, 1000)
            agent.post_interaction(timestep, 1000)
            states, timestep = next_states, timestep + 1
    return agent


def parameters(agent):
    return [p.detach().clone() for p in list(agent.policy.parameters()) + list(agent.value.parameters())]


class HITSPPOTests(unittest.TestCase):
    def test_zero_coefficient_is_bitwise_ppo(self):
        ppo = train(PPO)
        hits = train(HITSPPO, hitsReplayCoef=0.)
        for p, q in zip(parameters(ppo), parameters(hits)):
            self.assertTrue(torch.equal(p, q))
        self.assertTrue(torch.equal(ppo._state_preprocessor.running_mean, hits._state_preprocessor.running_mean))
        # The archive was still recorded and rescored.
        self.assertGreater(hits.replay.slot_valid.sum().item(), 0)
        self.assertEqual(hits.tracking_data["HITS Replay / active"][-1], 0.)

    def test_replay_changes_the_update_and_logs(self):
        ppo = train(PPO)
        hits = train(HITSPPO)
        changed = any(not torch.equal(p, q) for p, q in zip(parameters(ppo), parameters(hits)))
        self.assertTrue(changed)
        self.assertTrue(all(bool(torch.isfinite(p).all()) for p in parameters(hits)))
        self.assertEqual(hits.tracking_data["HITS Replay / active"][-1], 1.)
        self.assertGreater(hits.tracking_data["HITS Replay / transitions"][-1], 0)
        self.assertIn("HITS Replay / logp change", hits.tracking_data)
        self.assertGreater(hits.tracking_data["HITS Archive / trajectories"][-1], 0)

    def test_requires_a_replay_environment(self):
        with self.assertRaises(ValueError):
            make_agent(HITSPPO, replay_env(1, hits="log"))


if __name__ == "__main__":
    unittest.main()
