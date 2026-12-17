"""Exercise conveyor rewards on CPU with the same simulator-free task as test_pick_task."""
import unittest

from test_pick_task import FixedPiperPickMulti, make_task, step_task  # Isaac Gym before torch
import torch

from envs.b1z1_pickmulti import CRITIC_REWARD_STATE_NAMES


def conveyor(n=1, **scales):
    task = make_task(task_cls=FixedPiperPickMulti, num_envs=n, reward_scales=scales)
    task.cfg["reward"]["fixedGrasp"] = {
        "approachFullDistance": .10, "approachFadeDistance": .30,
        "approachMinWeight": .10, "liftDistance": .12,
    }
    task.belt = {"length": 2.}
    task.table_position = (.42, 0., .52)
    task.train_reward_strict = 60000
    task.approach_shaping = "record"
    task.curr_dist = torch.zeros(n)
    task.closest_dist = torch.full((n,), -1.)
    task.curr_height = torch.zeros(n)
    task.highest_object = torch.full((n,), -1.)
    task._reset_pick_state(torch.arange(n))
    return task


class FixedRewardTests(unittest.TestCase):
    def test_approach_weights_only_new_records_and_stops_when_lifted(self):
        task = conveyor(5)
        task.curr_dist[:] = torch.tensor([.05, .20, .30, .60, .05])
        task.closest_dist[:] = task.curr_dist + .03
        task.lifted_object[-1] = True
        reward, _ = task._reward_approaching()
        expected = torch.tensor([1., .5, .1, .1, 0.]) * torch.tanh(torch.tensor(.3))
        torch.testing.assert_close(reward, expected)
        torch.testing.assert_close(task._reward_approaching()[0], torch.zeros(5))

    def test_lift_ignores_ungrasped_heights_and_pays_for_crossing_target_once(self):
        task = conveyor(5)
        task._update_curr_dist()  # Even a high first observation must not seed a record.
        task.curr_height[:] = torch.tensor([.10, .21, .21, .21, -.01])
        task.curr_dist[1] = .12
        task.actions[2:4, 6] = torch.tensor([0., 1.])
        torch.testing.assert_close(task._reward_lifting()[0],
                                   torch.tanh(torch.tensor([1., 0., 0., 0., 0.])))
        task.curr_height[:] = torch.tensor([.09, .05, .05, .05, .05])
        task.curr_dist[:] = .05
        task.actions[:, 6] = -1.
        torch.testing.assert_close(task._reward_lifting()[0],
                                   torch.tanh(torch.tensor([0., .5, .5, .5, .5])))
        task.curr_height[:] = .28
        task.lifted_object[:] = True
        torch.testing.assert_close(task._reward_lifting()[0],
                                   torch.tanh(torch.tensor([1., 1.5, 1.5, 1.5, 1.5])))
        torch.testing.assert_close(task._reward_lifting()[0], torch.zeros(5))
        task._reset_pick_state(torch.tensor([2]))
        torch.testing.assert_close(task.highest_object, torch.tensor([.2, .2, 0., .2, .2]))

    def test_critic_gap_uses_only_eligible_lifts_in_requested_rows(self):
        task = conveyor(3)
        task.highest_object[:] = torch.tensor([.05, .08, .1])
        task.curr_height[:] = torch.tensor([.03, .08, .15])
        task.actions[2, 6] = 1.
        state = task._critic_reward_state(torch.tensor([2, 0]))
        self.assertEqual(tuple(state.shape), (2, 7))
        gap = state[:, CRITIC_REWARD_STATE_NAMES.index("lift_gap")]
        torch.testing.assert_close(gap, torch.tensor([.10, .02]))
        task.global_step_counter = task.train_reward_strict
        torch.testing.assert_close(task._critic_reward_state(torch.tensor([2, 0])), state)

    def test_interrupted_hold_does_not_pay_for_repeated_milestones(self):
        task = conveyor(pick_hold_progress=.5, pick_up=50.)
        for _ in range(3):
            self.assertEqual(step_task(task).item(), .5)
        task.actions[:, 6] = 1.
        self.assertEqual(step_task(task).item(), 0.)
        task.actions[:, 6] = -1.
        rewards = [step_task(task).item() for _ in range(10)]
        self.assertEqual(rewards, [0.] * 3 + [.5] * 6 + [50.5])
        self.assertEqual(task.episode_sums["pick_hold_progress"].item(), 5.)
        self.assertTrue(task.pick_success_recorded.item())

    def test_legacy_config_and_potential_mode_keep_original_shaping(self):
        task = conveyor()
        settings = task.cfg["reward"].pop("fixedGrasp")
        task.curr_dist[:] = .5
        task.closest_dist[:] = .6
        task.curr_height[:] = .1
        task.actions[:, 6] = 1.
        for fn in (task._reward_approaching, task._reward_lifting):
            torch.testing.assert_close(fn()[0], torch.ones(1).tanh())
        task.cfg["reward"]["fixedGrasp"] = settings
        task.approach_shaping = "potential"
        task.reward_options = {"shapingGamma": .99}
        task.shaping_potential_prev = torch.zeros((1, 2))
        expected = .99 * task._shaping_potential()
        torch.testing.assert_close(task._reward_approaching()[0], expected[:, 0])
        torch.testing.assert_close(task._reward_lifting()[0], expected[:, 1])


if __name__ == "__main__":
    unittest.main()
