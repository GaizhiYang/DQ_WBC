"""HITS-lite (utils/hits.py): hindsight efficiency eta from T on the recorded object track.

No Isaac Gym: the evaluator runs on the margin tests' FakeEnv stand-in.
"""

import unittest
from types import SimpleNamespace

import torch

from test_margin import FakeEnv, repository_config, yaw_quat
from modules import reachability as R
from utils import config as config_utils
from utils import hits as H


def env_with_hits(num=2, mode="log", **settings):
    margin = {"tokens": False, "hits": mode}
    margin.update(settings)
    env = FakeEnv(num, margin)
    env.pick_success = torch.zeros(num, dtype=torch.bool)
    return env


def run_approach(env, steps_to_contact, hold_steps=3, start_x=.6, object_x=1.0, reset=True):
    """The EE moves straight to a static object in steps_to_contact steps, stays there for
    hold_steps, and the episode succeeds at the final step (one success time for all envs)."""
    num = env.num_envs
    env._cube_root_states[:, 0] = object_x
    env._table_root_states[:, 0] = object_x
    env.ee_pos[:, 0] = start_x
    if reset:
        env._reset_margin_state(torch.arange(num))
    for step in range(1, steps_to_contact + hold_steps + 1):
        env.global_step_counter = step
        env.progress_buf += 1
        fraction = min(step / steps_to_contact, 1.)
        env.ee_pos[:, 0] = start_x + fraction * (object_x - start_x)
        env._margin_step_update()
    env.pick_success[:] = True
    return env._hits_pick_up_efficiency()


class TrackTests(unittest.TestCase):
    def test_sample_track_interpolates_and_clamps(self):
        times = torch.tensor([[0., .15, .3, 1e6]])
        pos = torch.tensor([[[0., 0., 0.], [.15, 0., 0.], [.3, 0., 0.], [0., 0., 0.]]])
        quat = yaw_quat([0., 0., 0., 0.])[None]
        p, q = H.sample_track(times, pos, quat, torch.tensor([[0., .075, .3]]))
        torch.testing.assert_close(p[0, :, 0], torch.tensor([0., .075, .3]))
        torch.testing.assert_close(q[0], yaw_quat([0., 0., 0.]))

    def test_nlerp_takes_the_short_arc(self):
        q = H.nlerp_quaternions(yaw_quat([0.]), -yaw_quat([.2]), torch.tensor([.5]))
        self.assertAlmostEqual(R.yaw_from_quat(q)[0].item(), .1, places=3)

    def test_spearman(self):
        x = torch.arange(10.)
        self.assertAlmostEqual(H.spearman(x, 2 * x + 1).item(), 1., places=5)
        self.assertAlmostEqual(H.spearman(x, -x).item(), -1., places=5)
        self.assertTrue(torch.isnan(H.spearman(x[:5], x[:5])))


class HindsightTimeTests(unittest.TestCase):
    def setUp(self):
        self.env = env_with_hits(1)
        env = self.env
        self.state = env._margin_reach_state(torch.arange(1))
        self.origin, self.yaw = R.query_frame(env._robot_root_states[:, :3], env._robot_root_states[:, 3:7])
        steps = 40
        self.times = (torch.arange(steps, dtype=torch.float32) * .15)[None]
        self.start, self.velocity = torch.tensor([2.0, .5, .5]), torch.tensor([-.2, -.1, 0.])
        self.pos = (self.start + self.times[0, :, None] * self.velocity)[None]
        self.quat = yaw_quat([0.] * steps)[None]

    def hindsight(self, pos, censor):
        env = self.env
        return H.hindsight_intercept_times(
            env.margin_model, self.state, self.origin, self.yaw, torch.zeros(1), self.times, pos,
            self.quat, env.margin_grasp_in_object[:1], torch.tensor([censor]), torch.tensor([100.]),
            env.margin_horizons, env.margin_intercept_max_time)

    def test_matches_the_exact_future_of_a_constant_velocity_object(self):
        env = self.env
        tau = self.hindsight(self.pos, self.times[0, -1].item())
        horizons = env.margin_horizons
        exact = (self.start + horizons[:, None] * self.velocity)[None]
        times, _ = env._margin_times(env.margin_model, self.state, self.origin, self.yaw, exact,
                                     yaw_quat([0.] * len(horizons))[None], torch.arange(1))
        expected = R.intercept_time(horizons[None] - times.min(-1).values, horizons,
                                    env.margin_intercept_max_time)
        torch.testing.assert_close(tau, expected, atol=1e-4, rtol=0)

    def test_the_track_after_the_censor_time_is_ignored(self):
        moved = self.pos.clone()
        moved[0, self.times[0] > .61] += 100.
        torch.testing.assert_close(self.hindsight(moved, .55), self.hindsight(self.pos, .55))

    def test_the_realized_interception_bounds_the_hindsight_time(self):
        env = self.env
        tau = H.hindsight_intercept_times(
            env.margin_model, self.state, self.origin, self.yaw, torch.zeros(1), self.times, self.pos,
            self.quat, env.margin_grasp_in_object[:1], torch.tensor([5.]), torch.tensor([.3]),
            env.margin_horizons, env.margin_intercept_max_time)
        self.assertLessEqual(tau.item(), .3 + 1e-6)


class EvaluatorTests(unittest.TestCase):
    def test_eta_is_bounded_and_logged(self):
        env = env_with_hits(2)
        eta = run_approach(env, 5)
        self.assertTrue(bool(((eta > 0) & (eta <= 1)).all()))
        diagnostics = env.extras["diagnostics"]
        for key in ("HITS / eta mean", "HITS / c_hat (s)", "HITS / tau_hind at engage mean (s)",
                    "HITS / contact fallback fraction", "HITS / luck L1 mean (s)"):
            self.assertIn(key, diagnostics)
        self.assertEqual(diagnostics["HITS / contact fallback fraction"].item(), 0.)

    def test_slower_execution_of_the_same_interception_has_lower_eta(self):
        fast = run_approach(env_with_hits(1), 5)
        slow = run_approach(env_with_hits(1), 15)
        self.assertGreater(fast.item(), slow.item())

    def test_episodes_not_recorded_from_their_reset_get_zero(self):
        env = env_with_hits(2)
        eta = run_approach(env, 5, reset=False)
        torch.testing.assert_close(eta, torch.zeros(2))
        self.assertNotIn("HITS / eta mean", env.extras.get("diagnostics", {}))

    def test_reset_starts_a_new_track(self):
        env = env_with_hits(1)
        run_approach(env, 5)
        env._reset_margin_state(torch.arange(1))
        self.assertEqual(env.hits.length.tolist(), [1])

    def test_hits_off_has_no_evaluator(self):
        env = FakeEnv(1, {"tokens": False})
        self.assertIsNone(env.hits)
        env.pick_success = torch.ones(1, dtype=torch.bool)
        torch.testing.assert_close(env._hits_pick_up_efficiency(), torch.zeros(1))


class ConfigTests(unittest.TestCase):
    def test_flags_set_the_mode_and_scale(self):
        cfg = repository_config()
        argv = ["--reach_model", "analytic", "--hits", "bonus", "--hits_bonus_scale", "0.5"]
        settings = config_utils.apply_margin_config(cfg, config_utils.get_params(argv))
        self.assertEqual(settings["hits"], "bonus")
        self.assertEqual(settings["hitsBonusScale"], .5)

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            config_utils.apply_margin_config(repository_config(), config_utils.get_params(["--hits", "log"]))
        for key, value in (("hits", "on"), ("hitsPostQuantile", 1.0), ("hitsEngageThreshold", 0.),
                           ("hitsPostWindow", 0)):
            cfg = repository_config()
            cfg["env"]["margin"].update({"reachModel": "analytic", key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                config_utils.validate_margin_config(cfg["env"], cfg["reward"])

    def test_replay_flags(self):
        argv = ["--reach_model", "analytic", "--hits", "replay", "--hits_rank", "time",
                "--hits_step_weight", "trajectory", "--hits_replay_coef", "0"]
        settings = config_utils.apply_margin_config(repository_config(), config_utils.get_params(argv))
        self.assertEqual((settings["hits"], settings["hitsBonus"], settings["hitsRank"],
                          settings["hitsStepWeight"], settings["hitsReplayCoef"]),
                         ("replay", "none", "time", "trajectory", 0.))
        argv = ["--reach_model", "analytic", "--hits", "replay", "--hits_bonus", "centered"]
        settings = config_utils.apply_margin_config(repository_config(), config_utils.get_params(argv))
        self.assertEqual(settings["hitsBonus"], "centered")

    def test_replay_settings_are_validated(self):
        for argv in (["--reach_model", "analytic", "--hits", "log", "--hits_bonus", "ratio"],
                     ["--reach_model", "analytic", "--hits", "bonus", "--hits_bonus", "none"],
                     ["--reach_model", "analytic", "--hits", "replay", "--hits_replay_coef", "-1"]):
            with self.subTest(argv=argv), self.assertRaises(ValueError):
                config_utils.apply_margin_config(repository_config(), config_utils.get_params(argv))
        for key, value in (("hitsCells", [2, 4, 3]), ("hitsTopK", 0), ("hitsCenteredScale", .5),
                           ("hitsRank", "return")):
            cfg = repository_config()
            cfg["env"]["margin"].update({"reachModel": "analytic", "hits": "replay", key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                config_utils.validate_margin_config(cfg["env"], cfg["reward"])
        cfg = repository_config()
        cfg["env"]["margin"].update({"reachModel": "analytic", "hits": "replay"})
        cfg["reward"]["only_positive_rewards"] = True
        with self.assertRaisesRegex(ValueError, "only_positive_rewards"):
            config_utils.validate_margin_config(cfg["env"], cfg["reward"])

    def test_unquoted_yaml_off_means_off(self):
        cfg = repository_config()
        cfg["env"]["margin"]["hits"] = False
        self.assertEqual(config_utils.validate_margin_config(cfg["env"], cfg["reward"])["hits"], "off")


if __name__ == "__main__":
    unittest.main()
