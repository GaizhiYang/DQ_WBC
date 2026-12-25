"""Online pose pairs, matched by object and distance to the closest V4 point."""
from collections import deque
from functools import lru_cache

import torch


_EDGES = tuple(cm / 100 for cm in (*range(2, 21, 2), *range(24, 41, 4)))
_BINS = len(_EDGES)
_NEAR_BINS = 10


@lru_cache(maxsize=16)
def _edges(device, dtype):
    return torch.tensor(_EDGES, device=device, dtype=dtype)


def distance_bin(distance):
    """Metres. [0, .02], (.02, .04], ..., (.36, .40]. Invalid distances map to -1."""
    edges = _edges(distance.device, distance.dtype if distance.is_floating_point() else torch.float32)
    index = torch.bucketize(distance.contiguous(), edges)
    return torch.where((distance >= 0) & (distance <= .40), index, -1)


def _layout(groups, num_groups):
    """Start and size of each group after sorting. Empty groups have size zero."""
    size = groups.new_zeros(num_groups).scatter_add_(0, groups, torch.ones_like(groups))
    return size.cumsum(0) - size, size


class PoseSamples:
    """One uniform draw per episode and distance bin, independent of reward frequency.

    Each rollout ends with advance(). Only then can its completed episodes be
    sampled. Unfinished episodes keep their reservoirs across PPO updates.
    """

    def __init__(self, num_envs, num_objects, generator, reference_poses, reference_groups,
                 object_names=None):
        self.generator = generator
        self.device = reference_poses.device
        self.num_groups = num_objects * _BINS
        self.sugar = None
        if object_names is not None and 'sugar_box' in object_names:
            self.sugar = list(object_names).index('sugar_box')

        # Group IDs are object * 15 + bin. An empty bank denotes the
        # success-only ablation. Missing bins in a nonempty bank are skipped.
        ref_groups = reference_groups.long()
        self.references = reference_poses.detach()[ref_groups.argsort()]
        self.ref_start, self.ref_size = _layout(ref_groups, self.num_groups)
        self.use_ref = torch.arange(self.num_groups, device=self.device) % _BINS < _NEAR_BINS
        self.near_pairs = torch.zeros((), device=self.device, dtype=torch.long)
        if not len(self.references):
            self.use_ref.zero_()

        self.counts = torch.zeros((num_envs, _BINS), device=self.device, dtype=torch.long)
        self.poses = reference_poses.new_zeros((num_envs, _BINS, 9))
        self.scores = torch.zeros((num_envs, _BINS), device=self.device)
        self.completed = []
        self.history = deque(maxlen=8)
        self.clear()

    def reset(self, ids):
        """Abandon uncommitted samples for just the reset environments."""
        self.counts[ids] = 0

    def clear(self):
        self.counts.zero_()
        self.completed.clear()
        self.history.clear()
        self.num_available = 0
        self.policy = None

    @torch.no_grad()
    def record(self, ids, poses, distances, scores):
        """One call per control step. The nth visit replaces a bin's sample with probability 1/n."""
        bins = distance_bin(distances)
        valid = bins >= 0
        index = (ids, bins.clamp_min(0))
        count = self.counts[index] + valid.long()
        take = valid & (torch.rand(count.shape, device=self.device, generator=self.generator) * count < 1)
        self.counts[index] = count
        self.poses[index] = torch.where(take[:, None], poses, self.poses[index])
        self.scores[index] = torch.where(take, scores, self.scores[index])

    @torch.no_grad()
    def finish(self, ids, successes):
        """Own the terminal snapshots before the environment resets or mutates its flags."""
        if ids.numel():
            objects = ids % (self.num_groups // _BINS)
            self.completed.append((objects, self.counts[ids] > 0, self.poses[ids],
                                   self.scores[ids], successes[ids].bool()))
            self.reset(ids)

    def _finished_frames(self):
        if not self.completed:
            empty = self.counts.new_empty(0)
            return empty, self.poses.new_empty((0, 9)), self.scores.new_empty(0), empty.bool()
        objects, valid, poses, scores, success = (torch.cat(x) for x in zip(*self.completed))
        self.completed.clear()
        # Compact once per rollout, avoiding a GPU synchronization per step.
        episode, slot = valid.nonzero(as_tuple=True)
        groups = objects[episode] * _BINS + slot
        return groups, poses[episode, slot], scores[episode, slot], success[episode]

    def _score_metrics(self, groups, scores, success):
        # Raw D was measured at action execution. Warmup NaNs are excluded
        # from the diagnostic only, not from the training data.
        index = groups * 2 + success.long()
        observed = torch.isfinite(scores)
        count = scores.new_zeros(2 * self.num_groups).scatter_add_(0, index, observed.float())
        total = torch.zeros_like(count).scatter_add_(0, index, torch.where(observed, scores, 0.))
        means = (total / count.clamp_min(1)).reshape(-1, 2)
        both = (count.reshape(-1, 2) > 0).all(1)
        metrics = {}
        subsets = [('', both)]
        if self.sugar is not None:
            keys = torch.arange(self.num_groups, device=self.device)
            subsets.append(('sugar_box / ', both & (keys // _BINS == self.sugar)))
        for prefix, valid in subsets:
            n = valid.sum()
            failure, succeeded = ((means * valid[:, None]).sum(0) / n.clamp_min(1)).unbind()
            metrics[prefix + 'score gap groups'] = n
            metrics[prefix + 'success score'] = succeeded
            metrics[prefix + 'failure score'] = failure
            metrics[prefix + 'success failure score gap'] = succeeded - failure
        return metrics

    @torch.no_grad()
    def advance(self):
        """Rotate history, measure the new outcomes, and index all four learner minibatches once."""
        self.near_pairs.zero_()
        groups, poses, scores, success = self._finished_frames()
        self.history.append((groups, poses, success))
        metrics = self._score_metrics(groups, scores, success)
        metrics['successful pose samples'] = success.sum()

        keys, policy, succeeded = (torch.cat(x) for x in zip(*self.history))
        # Within each group, successes occupy the first slots. The control
        # distribution uses the whole group, including those same successes.
        self.policy = policy[(2 * keys + (~succeeded).long()).argsort()]
        self.start, self.size = _layout(keys, self.num_groups)
        self.success_size = torch.zeros_like(self.size).scatter_add_(0, keys, succeeded.long())
        available = (self.success_size > 0) & (~self.use_ref | (self.ref_size > 0))
        bins = available.view(-1, _BINS).long()
        self.bin_count = bins.sum(1)
        self.objects = self.bin_count.argsort(descending=True)
        self.bins = bins.argsort(dim=1, descending=True)
        metrics['eligible groups'] = available.sum()
        metrics['eligible objects'] = (self.bin_count > 0).sum()
        return self._summary(metrics, len(groups))

    def _summary(self, metrics, finished):
        # Transfer the small diagnostic vector only once, never per minibatch.
        out = dict(zip(metrics, torch.stack(list(metrics.values())).float().tolist()))
        out['finished pose samples'] = float(finished)
        self.num_available = int(out['eligible objects'])
        for prefix in ('', 'sugar_box / '):
            if out.get(prefix + 'score gap groups') == 0:
                for key in ('success score', 'failure score', 'success failure score gap'):
                    del out[prefix + key]
        return out

    def _draw(self, sizes):
        return (torch.rand(sizes.shape, device=self.device, generator=self.generator) * sizes).long()

    @torch.no_grad()
    def sample(self, batch_size):
        """Return matched (object, positive, control, synthetic flag) pairs with replacement."""
        if not self.num_available or batch_size <= 0:
            return None
        # Keep 1020 of a 1024-pair budget to draw complete 3:2 sets.
        packs = max(1, batch_size // 5)
        rank = torch.randint(self.num_available, (packs,), generator=self.generator, device=self.device)
        obj = self.objects[rank]
        bins = self.bins[obj, self._draw(self.bin_count[obj])]
        groups = (obj * _BINS + bins)[:, None].expand(-1, 5).reshape(-1)
        slots = torch.arange(len(groups), device=self.device) % 5
        if batch_size < 5:
            # Tiny test batches retain the same mixture in expectation.
            groups = groups[:batch_size]
            slots = torch.randperm(5, generator=self.generator, device=self.device)[:batch_size]
        synthetic = self.use_ref[groups] & (slots >= 3)
        self.near_pairs.add_(((groups % _BINS) < _NEAR_BINS).sum())
        start = self.start[groups]
        negative = self.policy[start + self._draw(self.size[groups])]
        positive = self.policy[start + self._draw(self.success_size[groups])]
        if len(self.references):
            ref = self.ref_start[groups] + self._draw(self.ref_size[groups])
            # Groups without references can point just past the end of the table.
            reference = self.references[torch.where(synthetic, ref, 0)]
            positive = torch.where(synthetic[:, None], reference, positive)
        return groups // _BINS, positive, negative, synthetic
