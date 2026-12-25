"""Episode diagnostics for stable-grip tasks with Piper TCP candidate banks."""
import torch

from utils.pose_prior import axis_match, object_tcp_pose


class GraspPoseMetrics:
    """Keep first entries per environment and the same completed episodes as SuccessRate."""

    def __init__(self, candidates, names, window_size, *, track_delta=False):
        self.candidates = candidates.float()
        self.names = tuple(names)
        n = len(candidates)
        self.thresholds = self.candidates.new_tensor([.10, .05]).square()
        # NaN means the episode has not entered that radius. Zero is a real observation.
        self.angles = self.candidates.new_full((n, 2), float('nan'))
        self.ever_pinched = torch.zeros(n, dtype=torch.bool, device=candidates.device)
        self.before = self.candidates.new_zeros((n, 4))
        self.track_delta = track_delta
        self.episode_fields = ('TCP rotation per episode (deg)',)
        if track_delta:
            self.episode_fields += ('positive rotation reward per episode',
                                    'negative rotation reward per episode')
        self.totals = self.candidates.new_zeros((n, len(self.episode_fields)))
        # Keep the ring on the simulation device. Transfer only at a log write.
        self.history = self.candidates.new_empty((window_size, 5 + len(self.episode_fields)))
        self.size = self.cursor = 0

    def reset(self, ids):
        self.angles[ids] = float('nan')
        self.ever_pinched[ids] = False
        self.before[ids] = 0.
        self.totals[ids] = 0.

    @torch.no_grad()
    def begin_step(self, tcp_quat):
        """Snapshot the measured world TCP quaternion before physics, including step one."""
        self.before.copy_(tcp_quat)

    @torch.no_grad()
    def record_reward(self, reward):
        """Accumulate signed payouts after all gates, clipping and episode limits."""
        if self.track_delta:
            self.totals[:, 1].add_(reward.clamp_min(0.))
            self.totals[:, 2].add_(reward.clamp_max(0.))

    @torch.no_grad()
    def observe(self, obj, tcp_pos, tcp_quat, pinched):
        """Measure a threshold crossing even if the fingers make contact on the same frame."""
        # Shortest SO(3) angle of q_after * conjugate(q_before). Use atan2 to
        # retain small turns and abs(w) so a quaternion sign flip adds zero.
        before, after = self.before[:, :3], tcp_quat[:, :3]
        xyz = (self.before[:, 3:] * after - tcp_quat[:, 3:] * before
               + torch.cross(before, after, dim=-1))
        w = (self.before * tcp_quat).sum(-1).abs()
        self.totals[:, 0].add_(torch.atan2(xyz.norm(dim=-1), w).rad2deg(), alpha=2.)

        pos, rot = object_tcp_pose(obj, tcp_pos, tcp_quat)
        dist_sq = (self.candidates[..., :3, 3] - pos[:, None]).square().sum(-1)
        first = (dist_sq.amin(1, keepdim=True) <= self.thresholds) & self.angles.isnan()
        first &= ~self.ever_pinched[:, None]
        self.ever_pinched.logical_or_(pinched)
        ids = first.any(1).nonzero().flatten()
        if not ids.numel():
            return
        # Fixed across every reward/ablation. Select by path and approach only;
        # using closing error in the selection would bias the measurement.
        support, cos = axis_match(pos[ids], rot[ids], self.candidates[ids])
        best, index = support.max(1)
        index = torch.where(best > 0, index, dist_sq[ids].argmin(1))
        angle = cos.gather(1, index[:, None]).acos().rad2deg()
        self.angles[ids] = torch.where(first[ids], angle, self.angles[ids])

    @torch.no_grad()
    def finish(self, ids, successes):
        """Called once with the filtered terminal IDs, before any slot is reset."""
        capacity = len(self.history)
        ids = ids[-capacity:]
        rows = torch.stack((ids % len(self.names), *self.angles[ids].unbind(1),
                            self.ever_pinched[ids], successes[ids], *self.totals[ids].unbind(1)), dim=1)
        end = self.cursor + len(ids)
        split = min(capacity, end) - self.cursor
        self.history[self.cursor:self.cursor + split] = rows[:split]
        if end > capacity:
            self.history[:end - capacity] = rows[split:]
        self.cursor = end % capacity
        self.size = min(self.size + len(ids), capacity)

    def metrics(self):
        """Pool once per episode, including failures. Leave undefined means/rates out."""
        rows = self.history[:self.size].cpu()
        angles = rows[:, 1:3]
        pinched, success = rows[:, 3], rows[:, 4]
        values = torch.cat((angles.nan_to_num(), angles.isfinite(), pinched[:, None],
                            (pinched * success)[:, None], torch.ones_like(rows[:, :1]), rows[:, 5:]), dim=1)
        sums = rows.new_zeros((len(self.names), values.size(1)))
        sums.index_add_(0, rows[:, 0].long(), values)
        result = {}
        for name, row in zip(('total', *self.names), [sums.sum(0).tolist(), *sums.tolist()]):
            prefix = 'Grasp pose / ' + name + ' / '
            for i, radius in enumerate(('10cm', '5cm')):
                count = int(row[2+i])
                result[prefix + 'entries ' + radius] = count
                if count:
                    result[prefix + 'jaw error ' + radius + ' (deg)'] = row[i] / count
            result[prefix + 'pinched episodes'] = int(row[4])
            result[prefix + 'successes after pinch'] = int(row[5])
            if row[4]:
                result[prefix + 'success after pinch'] = row[5] / row[4]
            # All completed episodes count, including zero-reward failures.
            if row[6]:
                for field, total in zip(self.episode_fields, row[7:]):
                    result[prefix + field] = total / row[6]
        return result
