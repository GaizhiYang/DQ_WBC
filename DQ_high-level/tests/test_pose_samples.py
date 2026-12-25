"""Distance-matched online pose replay, independent of the simulator and PPO."""
import unittest

import torch

from utils.pose_samples import PoseSamples, distance_bin


def make_pool(n, num_objects=1, refs=(), names=None, device='cpu'):
    # Column 0 stores the group, column 1 identifies synthetic references.
    keys = torch.tensor(refs, device=device, dtype=torch.long)
    poses = torch.zeros(len(keys), 9, device=device)
    poses[:, 0], poses[:, 1] = keys, -1.
    rng = torch.Generator(device=device).manual_seed(44)
    return PoseSamples(n, num_objects, rng, poses, keys, object_names=names)


class PoseSamplesTests(unittest.TestCase):
    def test_inclusive_edges_and_invalid_distances(self):
        for dtype in (torch.float32, torch.float64):
            edges = torch.tensor([.02, .04, .06, .08, .10, .12, .14, .16, .18, .20,
                                  .24, .28, .32, .36, .40], dtype=dtype)
            self.assertEqual(distance_bin(edges).tolist(), list(range(15)))
            larger = torch.nextafter(edges, torch.full_like(edges, torch.inf))
            self.assertEqual(distance_bin(larger).tolist(), list(range(1, 15)) + [-1])
        invalid = torch.tensor([0., -.01, .401, torch.nan, torch.inf, -torch.inf])
        self.assertEqual(distance_bin(invalid).tolist(), [0, -1, -1, -1, -1, -1])

    def test_cross_rollout_async_reset_and_exact_expiry(self):
        pool = make_pool(3)
        ids = torch.arange(3)
        poses = torch.arange(27.).reshape(3, 9)
        pool.record(ids, poses, torch.full((3,), .08), ids.float())
        self.assertEqual(pool.advance()['finished pose samples'], 0.)
        self.assertIsNone(pool.sample(10))
        pool.reset(ids[:1])  # direct reset, no outcome
        success = torch.tensor([True, True, False])
        pool.finish(ids[:2], success)
        pool.reset(ids[:2])
        poses.fill_(500.)   # simulator and flags are reused
        success.fill_(False)
        stats = pool.advance()
        self.assertEqual(stats['finished pose samples'], 1.)
        self.assertEqual(stats['successful pose samples'], 1.)
        self.assertNotIn('success failure score gap', stats)
        pool.finish(ids[2:], success)
        stats = pool.advance()
        self.assertEqual(stats['finished pose samples'], 1.)
        self.assertNotIn('success failure score gap', stats)  # only new completions count
        for _ in range(6):
            pool.advance()
        _, positive, negative, synthetic = pool.sample(100)
        self.assertFalse(synthetic.any())   # empty reference bank = online-only ablation
        self.assertEqual(positive[:, 0].unique().tolist(), [9.])
        self.assertEqual(negative[:, 0].unique().tolist(), [9., 18.])
        pool.advance()
        self.assertIsNone(pool.sample(100))  # the only success expired

    def test_score_gap_by_object_and_bin_ignores_warmup(self):
        pool = make_pool(8, 2, names=['cup', 'sugar_box'])
        ids = torch.arange(8)
        success = torch.tensor([True, True, False, False, False, False, True, True])
        distance = torch.tensor([.02, .01, .01, .02, .02, .01, .03, .4])
        score = torch.tensor([.9, -.2, .4, -.3, .6, torch.nan, -.6, .8])
        pool.record(ids, torch.zeros(8, 9), distance, score)
        pool.finish(ids, success)
        stats = pool.advance()
        self.assertEqual(stats['finished pose samples'], 8.)
        self.assertEqual(stats['score gap groups'], 2.)
        self.assertEqual(stats['eligible groups'], 4.)
        # Cup .90 - (.40+.60)/2 = .40. Sugar box -.20 - (-.30) = .10.
        self.assertAlmostEqual(stats['success failure score gap'], .25, places=6)
        self.assertAlmostEqual(stats['success score'], .35, places=6)
        self.assertAlmostEqual(stats['failure score'], .10, places=6)
        self.assertAlmostEqual(stats['sugar_box / success failure score gap'], .1, places=6)
        self.assertEqual(stats['sugar_box / score gap groups'], 1.)

    def test_pairing_sources_missing_groups_and_balanced_objects(self):
        # One eligible bin for object 0, two for object 1. No successes for 2.
        # Group 3 has success without a reference, group 30 reference without success.
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            with self.subTest(device=device):
                pool = make_pool(9, 3, refs=[30, 15, 0, 15], device=device)
                ids = torch.arange(9, device=device)
                dist = torch.tensor([.02, .01, .01, .01, .40, .40, .07, .39, .80], device=device)
                ok = torch.tensor([1, 1, 0, 0, 1, 0, 1, 0, 1], device=device).bool()
                pose = torch.zeros(9, 9, device=device)
                pose[:, 0] = (ids % 3) * 15 + distance_bin(dist)
                pose[:, 1] = ok.float()
                pool.record(ids, pose, dist, ids.float())
                pool.finish(ids, ok)
                stats = pool.advance()
                self.assertEqual(stats['finished pose samples'], 8.)
                self.assertEqual(stats['eligible groups'], 3.)
                self.assertEqual(stats['eligible objects'], 2.)
                self.assertEqual(len(pool.sample(1024)[0]), 1020)
                obj, pos, neg, synthetic = pool.sample(5000)
                group = neg[:, 0].long()
                self.assertEqual(group.unique().tolist(), [0, 15, 29])
                self.assertTrue(torch.equal(pos[:, 0], neg[:, 0]))
                self.assertTrue(torch.equal(obj, group // 15))
                self.assertEqual(neg[:, 1].unique().tolist(), [0., 1.])
                self.assertTrue((pos[~synthetic, 1] == 1).all())
                self.assertTrue((pos[synthetic, 1] == -1).all())
                ref_count = synthetic.view(-1, 5).sum(1)
                self.assertTrue(torch.equal(ref_count, 2 * ((group[::5] % 15) < 10)))
                self.assertAlmostEqual(obj.float().mean().item(), .5, delta=.06)
                self.assertAlmostEqual((group == 29).float().mean().item(), .25, delta=.06)
                self.assertEqual(len(pool.sample(3)[0]), 3)
                pool.clear()
                self.assertIsNone(pool.sample(10))
                self.assertEqual(pool.advance()['finished pose samples'], 0.)

    def test_reservoir_is_uniform_and_separate_from_actor_rng(self):
        before = torch.get_rng_state()
        n = 2000
        ids = torch.arange(n)
        pool = make_pool(n)
        for step in range(4):
            active = ids if not step else ids[n // 2:]
            pose = torch.zeros(len(active), 9)
            pose[:, 0] = step
            pose[:, 1] = active >= n // 2
            pool.record(active, pose, torch.zeros(len(active)), pose[:, 0])
        pool.finish(ids, torch.ones(n, dtype=torch.bool))
        self.assertEqual(pool.advance()['finished pose samples'], n)
        _, pos, _, _ = pool.sample(5000)
        # An episode staying four times as long has the same sampling weight.
        self.assertAlmostEqual(pos[:, 1].mean().item(), .5, delta=.05)
        long = pos[pos[:, 1] == 1, 0].long()
        torch.testing.assert_close(long.bincount(minlength=4).float() / len(long),
                                   torch.full((4,), .25), atol=.06, rtol=0.)
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_no_success_or_incomplete_episodes_never_activate_a_group(self):
        pool = make_pool(3, refs=[0])
        ids = torch.arange(3)
        pool.record(ids, torch.zeros(3, 9), torch.zeros(3), torch.zeros(3))
        pool.finish(ids[:2], torch.zeros(3, dtype=torch.bool))
        self.assertEqual(pool.advance()['eligible groups'], 0.)
        self.assertIsNone(pool.sample(5))
        pool.clear()
        pool.finish(ids[2:], torch.ones(3, dtype=torch.bool))
        self.assertEqual(pool.advance()['finished pose samples'], 0.)


if __name__ == '__main__':
    unittest.main()
