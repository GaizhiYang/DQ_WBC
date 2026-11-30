"""Full HITS (utils/hits.py scores, utils/hits_replay.py archive and sampler).

No Isaac Gym: the environment side runs on the margin tests' FakeEnv stand-in,
and the learner side is fed exactly what HITSPPO.record_transition would see.
"""

import unittest

import torch

from test_margin import FakeEnv
from modules import reachability as R
from utils import hits as H
from utils.hits_replay import HITSReplay, discounted_returns
from utils.observation_history import ObservationHistory

FRAMES, PREFIX, FRAME = 3, 2, 5  # frame = 2 static entries + (env, step, episode)
ACTIONS = 4


def replay_env(num=2, **settings):
    margin = {"tokens": False, "hits": "replay", "hitsBinEstimate": 1, "hitsReplayWarmup": 1,
              "hitsTopK": 2, "hitsCells": [1, 1, 1, 1]}
    margin.update(settings)
    env = FakeEnv(num, margin)
    env.pick_success = torch.zeros(num, dtype=torch.bool)
    return env


def make_replay(env, shaping_scale=0.):
    return HITSReplay(env, observation_size=FRAMES * FRAME, history_frames=FRAMES, action_size=ACTIONS,
                      gamma=0.99, success_reward=50., shaping_scale=shaping_scale, device="cpu",
                      static_prefix_size=PREFIX, seed=0)


def frame(env, step):
    num = env.num_envs
    static = torch.tensor([7., 8.]).expand(num, PREFIX)
    dynamic = torch.stack((torch.arange(num, dtype=torch.float32), torch.full((num,), float(step)),
                           env.margin_episode_id.to(torch.float32)), dim=-1)
    return torch.cat((static, dynamic), dim=-1)


def run_episode(env, replay, history, steps_to_contact=6, hold_steps=3, start_x=.6, object_x=1.0):
    """One FakeEnv episode in the trainer's order; returns the transitions, potentials and packet.

    Per step: act from the stacked states, env step (_margin_step_update records the
    next row), reward components, success scoring, extras["hits"], record_transition.
    """
    num = env.num_envs
    ids = torch.arange(num)
    env._cube_root_states[:, 0] = object_x
    env._table_root_states[:, 0] = object_x
    env.ee_pos[:, 0] = start_x
    env.progress_buf[:] = 0
    env.pick_success[:] = False
    env._reset_margin_state(ids)
    states = history.update(frame(env, 0), reset_mask=torch.ones(num, dtype=torch.bool))
    potentials = [env._margin_potential(ids).clone()]
    transitions, packet = [], None
    total = steps_to_contact + hold_steps
    for step in range(1, total + 1):
        actions = torch.arange(num, dtype=torch.float32)[:, None] + 10. * step + torch.arange(ACTIONS)
        env.global_step_counter += 1
        env.progress_buf += 1
        fraction = min(step / steps_to_contact, 1.)
        env.ee_pos[:, 0] = start_x + fraction * (object_x - start_x)
        env._margin_step_update()
        env.hits_reward_fixed[:] = 0.1 * step  # reward of transition step - 1
        env.hits_reward_command_raw[:] = 0.
        env.pick_success[:] = step == total
        env._hits_pick_up_efficiency()
        env._record_hits_transition()
        info = env.extras["hits"]
        if info["packet"] is not None:
            packet = info["packet"]
        replay.record(states, actions, info)
        transitions.append((states.clone(), actions.clone()))
        potentials.append(env._margin_potential(ids).clone())
        states = history.update(frame(env, step), advance=True)
    return transitions, torch.stack(potentials, dim=1), packet


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.times = (torch.arange(11, dtype=torch.float32) * .15)[None]
        self.contact, self.succ = torch.tensor([8]), torch.tensor([10])

    def scores(self, tau, c_hat=.3, window=1):
        tau = torch.where(torch.arange(11)[None] <= self.contact[:, None], tau, torch.full_like(tau, float("inf")))
        return H.hindsight_scores(tau, self.times, torch.zeros(1, dtype=torch.long), self.contact, self.succ,
                                  c_hat, window)

    def test_optimal_progress_has_no_regret(self):
        result = self.scores((1.2 - self.times).clamp_min(0.))
        torch.testing.assert_close(result["regret"], torch.zeros(1), atol=1e-6, rtol=0)
        torch.testing.assert_close(result["progress"], torch.ones(1, 11))

    def test_standing_still_costs_its_duration(self):
        # Two idle steps first: the achievable interception moves from 0.9 s to 1.2 s.
        tau = (1.2 - self.times).clamp_min(0.)
        tau[0, :3] = .9
        result = self.scores(tau)
        self.assertAlmostEqual(result["pre"].item(), .3, places=5)
        self.assertAlmostEqual(result["rho"][0, 0].item(), .15, places=5)
        self.assertAlmostEqual(result["progress"][0, 0].item(), 0., places=5)
        self.assertAlmostEqual(result["progress"][0, 5].item(), 1., places=5)
        # Non-overlapping 1-step windows add up to the regret before contact.
        self.assertAlmostEqual(result["rho"][0, :8].sum().item(), result["pre"].item(), places=5)

    def test_regret_is_luck_neutral_but_eta_is_not(self):
        """The same 0.3 s of idling in a lucky (short) and an unlucky (long) episode."""
        regrets, etas = [], []
        for contact in (4, 8):
            times = (torch.arange(11, dtype=torch.float32) * .15)[None]
            t_c = times[0, contact]
            tau = (t_c - times).clamp_min(0.)
            tau[0, :3] = t_c - .3
            tau = torch.where(torch.arange(11)[None] <= contact, tau, torch.full_like(tau, float("inf")))
            succ = torch.tensor([contact + 2])
            result = H.hindsight_scores(tau, times, torch.zeros(1, dtype=torch.long), torch.tensor([contact]),
                                        succ, .3, 1)
            regrets.append(result["regret"].item())
            etas.append(((tau[0, 0] + .3) / result["duration"]).clamp(max=1.).item())
        self.assertAlmostEqual(regrets[0], regrets[1], places=5)
        self.assertLess(etas[0], etas[1] - .05)


class GeometryTests(unittest.TestCase):
    def test_privileged_times_match_the_environment(self):
        env = FakeEnv(3, {"tokens": False})
        env._cube_root_states[:, 0] = 2.0
        env._table_root_states[:, 0] = 2.0
        env.vel_line_forward_y_level02[:] = torch.tensor([.3, 0., -.3])
        env._update_margins()
        ids = torch.arange(3)
        robot, obj, table = env._robot_root_states, env._cube_root_states, env._table_root_states
        origin, yaw = R.query_frame(robot[:, :3], robot[:, 3:7])
        velocity, yaw_rate = env._margin_table_twist(ids)
        tau = H.privileged_intercept_times(
            env._margin_query_model(), env._margin_reach_state(ids), origin, yaw, obj[:, :3], obj[:, 3:7],
            table[:, :3], R.yaw_from_quat(table[:, 3:7]), torch.cat((velocity, yaw_rate[:, None]), -1),
            env.margin_grasp_in_object, env.margin_horizons, env.margin_intercept_max_time)
        torch.testing.assert_close(tau, env.margin_priv_intercept)

    def test_packed_track_round_trip(self):
        env = replay_env(1)
        run_episode(env, make_replay(env), ObservationHistory(FRAMES))
        hits = env.hits
        fields = H.unpack_track(hits.pack(torch.arange(1)), hits.state_dim)
        torch.testing.assert_close(fields["state"], hits.state)
        torch.testing.assert_close(fields["obj_quat"], hits.obj_quat)
        torch.testing.assert_close(fields["table_yaw"], hits.table_yaw)
        torch.testing.assert_close(fields["twist"], hits.twist)
        self.assertTrue(torch.equal(fields["lifted"], hits.lifted))


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.env = replay_env(2)
        self.replay = make_replay(self.env, shaping_scale=1.)
        self.transitions, self.potentials, self.packet = run_episode(
            self.env, self.replay, ObservationHistory(FRAMES))
        self.slots = self.replay.slot_valid.nonzero().flatten()

    def test_successes_are_scored_and_archived(self):
        self.assertIsNotNone(self.packet)
        self.assertEqual(self.packet["n"].tolist(), [9, 9])
        self.assertEqual(self.slots.numel(), 2)
        self.assertEqual(self.replay.counts.tolist(), [2, 0, 2])
        self.assertTrue(bool(torch.isfinite(self.replay.slot_regret[self.slots]).all()))

    def test_archived_transitions_match_what_ppo_saw(self):
        replay = self.replay
        for slot in self.slots.tolist():
            env_index = replay.slot_env[slot].item()
            steps = torch.arange(len(self.transitions))
            rebuilt = replay.stacked_states(torch.full_like(steps, slot), steps)
            expected = torch.stack([states[env_index] for states, _ in self.transitions])
            torch.testing.assert_close(rebuilt, expected)
            actions = torch.stack([actions[env_index] for _, actions in self.transitions])
            torch.testing.assert_close(replay.arch_act[slot, :len(steps)], actions)
            torch.testing.assert_close(replay.arch_fix[slot, :len(steps)], .1 * (steps + 1).float())

    def test_returns_use_the_current_potential(self):
        replay = self.replay
        returns, valid = replay.returns(self.slots)
        n = len(self.transitions)
        rewards = .1 * torch.arange(1, n + 1, dtype=torch.float32)
        rewards[-1] += 50.
        unshaped = discounted_returns(rewards[None], .99)[0]
        for row, slot in enumerate(self.slots.tolist()):
            env_index = replay.slot_env[slot].item()
            phi = self.potentials[env_index, :n]
            torch.testing.assert_close(replay.arch_phi[slot, :n], phi, atol=1e-5, rtol=0)
            torch.testing.assert_close(returns[row, :n], unshaped - phi, atol=1e-4, rtol=0)
            self.assertFalse(bool(valid[row, n:].any()))

    def test_rescoring_with_the_same_T_changes_nothing(self):
        replay = self.replay
        regret, phi = replay.slot_regret.clone(), replay.arch_phi.clone()
        progress = replay.arch_progress.clone()
        replay.rescore()
        torch.testing.assert_close(replay.slot_regret, regret, atol=1e-5, rtol=0)
        torch.testing.assert_close(replay.arch_phi, phi, atol=1e-5, rtol=0)
        torch.testing.assert_close(replay.arch_progress, progress, atol=1e-5, rtol=0)
        self.assertEqual(replay.slot_valid.sum().item(), 2)

    def test_prepare_samples_without_the_global_generator(self):
        replay = self.replay
        before = torch.get_rng_state()
        selection = replay.prepare(lambda states, returns: torch.ones(len(states)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        n = len(self.transitions)
        self.assertEqual(len(selection), 2 * n)
        batch = selection.get_batch(torch.arange(len(selection)))
        self.assertEqual(batch["states"].shape, (2 * n, FRAMES * FRAME))
        self.assertEqual(batch["actions"].shape, (2 * n, ACTIONS))
        self.assertTrue(bool(((batch["efficiency"] >= 1) & (batch["efficiency"] <= 2)).all()))
        self.assertIsNone(make_replay(replay_env(1, hitsReplayWarmup=5)).prepare(lambda s, r: torch.ones(len(s))))

    def test_zero_gaps_are_never_sampled(self):
        selection = self.replay.prepare(lambda states, returns: torch.zeros(len(states)))
        self.assertEqual(len(selection), 0)

    def test_misaligned_packets_are_rejected(self):
        replay = self.replay
        replay.ring_episode[:] = -5
        replay._admit(self.packet)
        self.assertEqual(replay.counts.tolist(), [4, 2, 2])


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        env = replay_env(1)
        self.replay = make_replay(env)
        self.replay.edges = [None] * 4

    def test_top_k_per_cell_with_ties_kept(self):
        replay = self.replay
        slots, chosen = replay._insert(torch.zeros(3, dtype=torch.long), torch.tensor([.5, .2, .9]))
        self.assertEqual(sorted(chosen.tolist()), [0, 1])
        torch.testing.assert_close(replay.slot_score[replay.slot_valid].sort().values, torch.tensor([.2, .5]))
        _, chosen = replay._insert(torch.zeros(1, dtype=torch.long), torch.tensor([.5]))
        self.assertEqual(chosen.numel(), 0)
        old_slots = replay.slot_valid.nonzero().flatten().tolist()
        slots, chosen = replay._insert(torch.zeros(1, dtype=torch.long), torch.tensor([.1]))
        self.assertEqual(chosen.tolist(), [0])
        self.assertIn(slots.item(), old_slots)  # took the evicted 0.5 slot
        torch.testing.assert_close(replay.slot_score[replay.slot_valid].sort().values, torch.tensor([.1, .2]))

    def test_cells_from_quantiles_and_bearing_sectors(self):
        env = replay_env(1, hitsCells=[2, 4, 3, 2])
        replay = make_replay(env)
        values = torch.stack((torch.linspace(.5, 2., 9), torch.zeros(9), torch.linspace(-.4, .4, 9),
                              torch.linspace(0., .3, 9)), dim=-1)
        replay.edges = replay._estimate_edges(values)
        features = torch.tensor([[.6, 0., -.35, .01], [1.9, 3.1, .35, .29], [1.9, 1.6, 0., .29]])
        cells = replay.cell_index(features)
        # index = ((d0 * 4 + bearing) * 3 + u_r) * 2 + u_t
        self.assertEqual(cells.tolist(), [((0 * 4 + 0) * 3 + 0) * 2 + 0, ((1 * 4 + 2) * 3 + 2) * 2 + 1,
                                          ((1 * 4 + 1) * 3 + 1) * 2 + 1])
        flat = values.clone()
        flat[:, 0] = 2.0
        self.assertEqual(replay._estimate_edges(flat)[0].numel(), 0)


class EvaluatorReplayTests(unittest.TestCase):
    def test_log_mode_scores_without_a_packet(self):
        env = replay_env(1, hits="log")
        self.assertFalse(hasattr(env, "hits_reward_fixed"))
        env.pick_success = torch.zeros(1, dtype=torch.bool)
        env._cube_root_states[:, 0] = env._table_root_states[:, 0] = 1.0
        env.ee_pos[:, 0] = .6
        env._reset_margin_state(torch.arange(1))
        for step in range(1, 10):
            env.progress_buf += 1
            env.ee_pos[:, 0] = .6 + min(step / 6, 1.) * .4
            env._margin_step_update()
        env.pick_success[:] = True
        env._hits_pick_up_efficiency()
        self.assertIsNone(env.hits_packet)
        diagnostics = env.extras["diagnostics"]
        for key in ("HITS / regret mean (s)", "HITS / eligible fraction", "HITS / progress mean"):
            self.assertIn(key, diagnostics)
        self.assertIsNone(env._hits_reward_multiplier(env.hits_eta))

    def test_centered_multiplier_is_mean_preserving(self):
        env = replay_env(1, hitsBonus="centered")
        regret = torch.tensor([.1, .3, .5, .7])
        mean, std = env.hits.regret_statistics(regret)
        multiplier = env.hits.centered_multiplier(regret, mean, std)
        self.assertAlmostEqual(multiplier.mean().item(), 1., places=5)
        self.assertGreater(multiplier[0].item(), multiplier[-1].item())
        self.assertTrue(bool(((multiplier >= .5) & (multiplier <= 1.5)).all()))


if __name__ == "__main__":
    unittest.main()
