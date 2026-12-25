"""Step v2: one-use online frames, matched by object and distance, with V4 cold start."""
from collections import deque

import torch

from utils.pose_samples import PoseSamples, _BINS, _NEAR_BINS, distance_bin


class GuardedPoseSamples(PoseSamples):
    """Plan complete packs of five once per PPO rollout, entirely on the training device.

    One reservoir row represents one episode in one distance bin. A row can be
    used once in total, either as a positive or as a policy control. The shared
    bank can be reused across rollouts, but each reference at most once per plan.
    """

    def __init__(self, *args, settings, **kwargs):
        super().__init__(*args, **kwargs)
        self.cold_start = settings['coldStartV4'] and settings['useBackoff']
        self.packs_per_batch = settings['batchSize'] // 5
        self.budget = self.packs_per_batch * settings['updates']
        self.keys = torch.arange(self.num_groups, device=self.device)
        self.ref_keys = self.keys.repeat_interleave(self.ref_size, output_size=len(self.references))
        # Missing references disable that bin; only the explicit ablation is online-only.
        self.use_ref = (self.keys % _BINS < _NEAR_BINS) & settings['useBackoff']

    def clear(self):
        super().clear()
        self.trained = torch.zeros(self.num_groups, dtype=torch.bool, device=self.device)
        self.batches = deque()
        self.cold_pairs = self.near_pairs.new_zeros(())
        self.online_pairs = self.near_pairs.new_zeros(())

    def allowed(self, objects, distances):
        bins = distance_bin(distances)
        return (bins >= 0) & self.trained[objects * _BINS + bins.clamp_min(0)]

    def _order(self, keys):
        # Random order within each integer key, using the prior's own RNG.
        perm = torch.randperm(len(keys), device=self.device, generator=self.generator)
        return perm[keys[perm].argsort()]

    @torch.no_grad()
    def advance(self):
        self.trained.zero_()
        self.batches.clear()
        self.near_pairs.zero_()
        self.cold_pairs.zero_()
        self.online_pairs.zero_()
        # Count each successful episode once, even when it crossed many distance bins.
        episodes = [(visited.any(1) & won).sum() for _, visited, _, _, won in self.completed]
        groups, poses, scores, success = self._finished_frames()
        metrics = self._score_metrics(groups, scores, success)
        metrics['successful episodes'] = torch.stack(episodes).sum() if episodes else success.sum()
        metrics['successful pose samples'] = success.sum()
        self.history.append((groups, poses, success, torch.zeros_like(success)))
        keys, policy, won, spent = (torch.cat(items) for items in zip(*self.history))
        size = torch.zeros_like(self.keys).scatter_add_(0, keys, (~spent).long())
        wins = torch.zeros_like(self.keys).scatter_add_(0, keys, (won & ~spent).long())

        # Keep 1-2 rare successes for a future mixed pack while training on V4.
        # Mixed = 3 online + 2 V4, far/no-bank = 5 online. Each needs 5
        # additional, distinct controls, drawn from the remaining policy frames.
        cold = self.use_ref & (wins < 3) & self.cold_start
        online = torch.where(self.use_ref, 3, 5).masked_fill(cold, 0)
        capacity = torch.minimum(size // (5 + online), wins // online.clamp_min(1))
        capacity = torch.where(cold, (size - wins) // 5, capacity)
        bank_capacity = self.ref_size // (5 - online).clamp_min(1)
        capacity = torch.where(self.use_ref, torch.minimum(capacity, bank_capacity), capacity)
        eligible = capacity > 0
        metrics['eligible groups'] = eligible.sum()
        metrics['eligible objects'] = eligible.view(-1, _BINS).any(1).sum()
        metrics['available packs'] = capacity.sum()
        out = self._summary(metrics, len(groups))
        total = int(out['available packs'])
        if total:
            self._plan(keys, policy, won, spent, size, wins, cold, online, capacity, total)
            # Write consumption back to the original rows before history rotates.
            for block, mask in zip(self.history, spent.split([len(row[0]) for row in self.history])):
                block[3].copy_(mask)
        return out

    def _plan(self, keys, policy, won, spent, size, wins, cold, online, capacity, total):
        # Give every eligible group one pack before taking second packs. Shuffle
        # ties and minibatches so early object IDs never win a budget tie.
        groups = self.keys.repeat_interleave(capacity, output_size=total)
        rank = torch.arange(total, device=self.device) - (capacity.cumsum(0) - capacity)[groups]
        pick = self._order(rank)[:self.budget]
        pick = pick[torch.randperm(len(pick), device=self.device, generator=self.generator)]
        groups, rank = groups[pick], rank[pick]
        g = groups[:, None]
        slot = torch.arange(5, device=self.device)
        n = online[g]
        synthetic = slot >= n
        # Successes first in each group. Unavailable rows sort to the end.
        ordered = self._order((2 * keys + (~won).long()).masked_fill(spent, 2 * self.num_groups))
        start = size.cumsum(0) - size
        positive = ordered[start[g] + rank[:, None] * n + torch.minimum(slot, (n - 1).clamp_min(0))]
        # Reserve the real positives before drawing controls. Cold-start
        # successes stay untouched until enough independent episodes arrive.
        selected = torch.zeros_like(size).scatter_add_(0, groups, torch.ones_like(groups))
        reserved = torch.where(cold, wins, selected * online)
        in_group = torch.arange(len(keys), device=self.device) - start[keys[ordered]]
        hold = torch.zeros_like(spent)
        hold[ordered] = (in_group < reserved[keys[ordered]]) & ~spent[ordered]
        controls = self._order(keys.masked_fill(spent | hold, self.num_groups))
        remaining = size - reserved
        negative = controls[(remaining.cumsum(0) - remaining)[g] + rank[:, None] * 5 + slot]
        spent.logical_or_(hold & ~cold[keys])
        spent[negative] = True
        reference = policy[positive]
        if len(self.references):
            indices = self.ref_start[g] + rank[:, None] * (5 - n) + slot - n
            bank = self.references[self._order(self.ref_keys)[indices.masked_fill(~synthetic, 0)]]
            reference = torch.where(synthetic[..., None], bank, reference)
        # Spread a partial final batch across updates. Never pad or repeat a row.
        count = (len(groups) + self.packs_per_batch - 1) // self.packs_per_batch
        self.batches.extend(zip(groups.tensor_split(count), reference.tensor_split(count),
                                policy[negative].tensor_split(count), synthetic.tensor_split(count)))

    def sample(self, batch_size):
        if not self.batches:
            return None
        groups, reference, policy, synthetic = self.batches.popleft()
        self.pending_groups = groups
        return (groups.repeat_interleave(5) // _BINS, reference.flatten(0, 1),
                policy.flatten(0, 1), synthetic.flatten())

    def mark_trained(self, synthetic):
        """Only an optimizer step grants scoring permission for the next rollout."""
        groups = self.pending_groups
        self.trained.index_fill_(0, groups, True)
        self.near_pairs.add_(((groups % _BINS) < _NEAR_BINS).sum() * 5)
        self.cold_pairs.add_(synthetic.view(-1, 5).all(1).sum() * 5)
        self.online_pairs.add_((~synthetic).sum())

    def training_stats(self, updates):
        names = ('trained groups', 'trained objects', 'cold V4 pairs', 'online positives', 'near pairs')
        values = torch.stack((self.trained.sum(), self.trained.view(-1, _BINS).any(1).sum(),
                              self.cold_pairs, self.online_pairs, self.near_pairs)).tolist()
        stats = dict(zip(names, values))
        stats['updates this rollout'] = updates
        return stats
