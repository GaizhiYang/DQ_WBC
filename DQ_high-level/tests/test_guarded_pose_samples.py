"""Step v2 regression tests. Real task flags, PPO update hook and V4 candidate loader."""
import unittest

import torch

from test_esra import TinyEnv, make_agent, run_rollout
from test_pose_prior import BANK, frame
from utils.config import pose_prior_config
from utils.esra_ppo import ESRAPPO
from utils.grasp_candidates import load_shape_inputs
from utils.guarded_pose_samples import GuardedPoseSamples
from utils.pose_prior import PosePrior
from utils.pose_samples import distance_bin


def settings(**kwargs):
    return pose_prior_config({}, dict(mode='full', rewardMode='stepwise', guardedStep=True, **kwargs))


def pool_for(n, objects=1, refs=(), device='cpu', **kwargs):
    keys = torch.tensor(refs, dtype=torch.long, device=device)
    poses = torch.zeros(len(keys), 9, device=device)
    poses[:, 0] = keys
    poses[:, 1] = -1 - torch.arange(len(keys), device=device)
    rng = torch.Generator(device=device).manual_seed(44)
    return GuardedPoseSamples(n, objects, rng, poses, keys, settings=settings(**kwargs))


def feed(pool, distances, wins=0, offset=0):
    # The first two columns carry group and episode identifiers, respectively.
    ids = torch.arange(len(distances), device=pool.device)
    distance = torch.tensor(distances, device=pool.device)
    poses = torch.zeros(len(ids), 9, device=pool.device)
    poses[:, 0] = (ids % (pool.num_groups // 15)) * 15 + distance_bin(distance)
    poses[:, 1] = ids + offset
    for _ in range(3):
        pool.record(ids, poses, distance, ids.float())
    pool.finish(ids, ids < wins)


class GuardedSamplesTests(unittest.TestCase):
    def test_one_lucky_episode_across_five_bins_never_trains_as_five_wins(self):
        pool = pool_for(6, refs=[0, 2, 4]*5)
        ids = torch.arange(6)
        for d in [.01, .05, .09, .25, .33]:
            pool.record(ids, torch.zeros(6, 9), torch.full((6,), d), ids.float())
        pool.finish(ids, ids == 0)
        stats = pool.advance()
        self.assertEqual(stats['successful episodes'], 1)
        self.assertEqual(stats['successful pose samples'], 5)
        self.assertEqual(stats['eligible groups'], 3)
        _, _, _, mask = pool.sample(1024)
        self.assertEqual(mask.sum().item(), 15)
        pool.mark_trained(mask)
        self.assertEqual(pool.trained.nonzero().flatten().tolist(), [0, 2, 4])
        self.assertIsNone(pool.sample(1024))
        for _ in range(8):
            self.assertEqual(pool.advance()['eligible groups'], 0)
            self.assertFalse(pool.trained.any())

    def test_wait_for_distinct_episodes_and_keep_rare_wins(self):
        pool = pool_for(7, refs=[0]*5)
        feed(pool, [.01]*7, 2)
        stats = pool.advance()
        self.assertEqual(stats['successful episodes'], 2)
        self.assertEqual(stats['finished pose samples'], 7)
        obj, ref, control, synthetic = pool.sample(1024)
        self.assertTrue(synthetic.all())
        self.assertEqual(ref[:, 1].unique().numel(), 5)
        self.assertEqual(set(control[:, 1].tolist()), set(range(2, 7)))
        # Different episodes reuse the same environment slots after a reset.
        feed(pool, [.01]*6, 1, offset=7)
        pool.advance()
        _, ref, control, synthetic = pool.sample(1024)
        self.assertEqual(synthetic.sum().item(), 2)
        self.assertEqual(set(ref[~synthetic, 1].tolist()), {0, 1, 7})
        self.assertEqual(set(control[:, 1].tolist()), set(range(8, 13)))
        for _ in range(10):
            self.assertEqual(pool.advance()['eligible groups'], 0)
            self.assertIsNone(pool.sample(1024))

    def test_no_cold_start_no_reference_and_exact_expiry(self):
        pool = pool_for(5, refs=[0]*10, coldStartV4=False)
        feed(pool, [.02]*5)
        self.assertEqual(pool.advance()['eligible groups'], 0)
        for _ in range(6):
            pool.advance()
        feed(pool, [.02]*3, 3)
        self.assertEqual(pool.advance()['eligible groups'], 1)
        self.assertEqual(pool.sample(1024)[3].sum().item(), 2)
        pool.clear()
        feed(pool, [.02]*5)
        for _ in range(8):
            pool.advance()
        feed(pool, [.02]*3, 3)
        self.assertEqual(pool.advance()['eligible groups'], 0)
        pool = pool_for(10, useBackoff=False)
        feed(pool, [.19]*10, 4)
        self.assertEqual(pool.advance()['eligible groups'], 0)
        feed(pool, [.19], 1)
        self.assertEqual(pool.advance()['eligible groups'], 1)
        self.assertFalse(pool.sample(1024)[3].any())

    def test_one_use_across_minibatches_history_and_budget_ties(self):
        for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                pool = pool_for(120, 3, [0, 24]*30, device, batchSize=6, updates=4)
                # Objects 0 and 1 mix, object 2 is far.
                feed(pool, [.01, .20, .40]*40, 120)
                issued = set()
                sizes = []
                for _ in range(4):
                    stats = pool.advance()
                    self.assertFalse(pool.trained.any())
                    self.assertGreater(stats['eligible groups'], 0)
                    bank = set()
                    for _ in range(4):
                        batch = pool.sample(6)
                        if batch is None:
                            break
                        obj, pos, neg, synthetic = batch
                        self.assertTrue(torch.equal(obj, neg[:, 0].long() // 15))
                        self.assertTrue(torch.equal(pos[:, 0], neg[:, 0]))
                        self.assertEqual(int(synthetic.sum()), 0 if obj[0] == 2 else 2)
                        rows = torch.cat((pos[~synthetic, 1], neg[:, 1])).tolist()
                        self.assertEqual(len(rows), len(set(rows)))
                        self.assertFalse(issued.intersection(rows))
                        issued.update(rows)
                        ref = pos[synthetic, 1].tolist()
                        self.assertFalse(bank.intersection(ref))
                        bank.update(ref)
                        pool.mark_trained(synthetic)
                    self.assertIsNone(pool.sample(6))
                    self.assertEqual(int(pool.trained.sum()), stats['eligible groups'])
                    sizes.append(len(issued))
                self.assertEqual(sizes[-1], 120)
                self.assertTrue(all(a < b for a, b in zip(sizes, sizes[1:])))
                self.assertEqual(pool.advance()['eligible groups'], 0)
                self.assertFalse(pool.trained.any())

    def test_caps_and_only_groups_that_actually_trained_can_score(self):
        pool = pool_for(10, 2, [0, 15]*5, batchSize=5, updates=1)
        feed(pool, [.01]*10)
        self.assertEqual(pool.advance()['eligible groups'], 2)
        obj, _, _, mask = pool.sample(5)
        self.assertFalse(pool.trained.any())
        pool.mark_trained(mask)
        self.assertEqual(pool.allowed(torch.tensor([obj[0], 1-obj[0], obj[0]]),
                                      torch.tensor([.02, .02, .02001])).tolist(), [True, False, False])
        self.assertEqual(pool.advance()['eligible groups'], 1)
        self.assertFalse(pool.trained.any())
        self.assertFalse(torch.equal(pool.sample(5)[0], obj))

    def test_ppo_cold_start_and_resume_without_stale_payouts(self):
        features, bank = load_shape_inputs(BANK, ['sugar_box'], 8)
        def create(**changes):
            opts = dict(settings(), **changes)
            return PosePrior(opts, torch.as_tensor(features), bank,
                             object_names=['sugar_box'], shape_bank=BANK)
        env = TinyEnv({})
        env.pose_prior = prior = create()
        agent = make_agent(ESRAPPO, env=env)
        data = frame([0.]*8)
        data[1][:] = bank[:, 0, :3, 3]
        self.assertFalse(prior.step(*data, {}).any())
        prior.pool.finish(torch.arange(5), torch.zeros(8, dtype=torch.bool))
        run_rollout(agent)
        self.assertEqual(prior.updates, 1)
        self.assertEqual(agent.tracking_data['Pose prior / cumulative updates'], [1])
        self.assertEqual(agent.tracking_data['Pose prior / cold V4 pairs'], [5])
        self.assertIn('Pose prior / loss', agent.tracking_data)
        data[1][4:, 0] += .30
        log = {}
        reward = prior.step(*data, log)
        self.assertTrue(reward[:4].ne(0).all())
        self.assertFalse(reward[4:].any())
        self.assertEqual(float(log['Pose prior / scored fraction']), .5)
        self.assertEqual(int(log['Pose prior / payouts outside trained groups']), 0)
        restored = create()
        restored.load_state_dict(prior.state_dict())
        self.assertEqual(restored.updates, 1)
        self.assertFalse(restored.step(*data, {}).any())
        with self.assertRaisesRegex(ValueError, 'guarded step'):
            create(coldStartV4=False).load_state_dict(prior.state_dict())
        old = create(guardedStep=False)
        legacy = old.state_dict()
        for key in ('guardedStep', 'coldStartV4'):
            del legacy[key]
        old.load_state_dict(legacy)
        with self.assertRaisesRegex(ValueError, 'guarded step'):
            restored.load_state_dict(legacy)
        run_rollout(agent, start=4)
        self.assertEqual(agent.tracking_data['Pose prior / updates this rollout'], [1, 0])
        self.assertFalse(prior.step(*data, {}).any())
