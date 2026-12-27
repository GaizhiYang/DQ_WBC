"""Episode diagnostics for stable-grip tasks with Piper TCP candidate banks."""
import math

import torch

from utils.d1_piper_ik import quat_to_matrix
from utils.pose_prior import axis_match, object_tcp_pose


class GraspPoseMetrics:
    """Keep first entries per environment and the same completed episodes as SuccessRate."""

    def __init__(self, candidates, names, window_size, *, track_delta=False,
                 track_stepwise=False, init_quat=None, track_arm=False):
        self.candidates = candidates.float()
        self.names = tuple(names)
        n = len(candidates)
        self.init_quat = init_quat
        self.initial_yaw = self.candidates.new_full((n,), float('nan'))
        self.thresholds = self.candidates.new_tensor([.40, .20, .10, .05]).square()
        # NaN means the episode has not entered that radius. Zero is a real observation.
        self.steps_from_40 = self.candidates.new_full((n,), float('nan'))
        self._entry_angles = self.candidates.new_full((n, 3), float('nan'))
        self.angles = self._entry_angles[:, 1:]  # evaluation expects [10 cm, 5 cm]
        self.seconds_20_to_5 = self.candidates.new_zeros(n)
        self.ever_pinched = torch.zeros(n, dtype=torch.bool, device=candidates.device)
        self.ever_aligned = torch.zeros_like(self.ever_pinched)
        self.before = self.candidates.new_zeros((n, 4))
        self.track_delta = track_delta
        self.track_stepwise = track_stepwise
        self.positive_before_20 = self.candidates.new_zeros(n)
        self.episode_fields = ('TCP rotation per episode (deg)',)
        if track_delta:
            self.episode_fields += ('positive rotation reward per episode',
                                    'negative rotation reward per episode')
        if track_stepwise:
            self.episode_fields += ('positive stepwise reward per episode',
                                    'negative stepwise reward per episode')
        self.totals = self.candidates.new_zeros((n, len(self.episode_fields)))
        self.track_arm = track_arm
        self.arm = {}
        if track_arm:
            self.last_ik = self.candidates.new_zeros((n, 6))
            self._flip = torch.zeros_like(self.ever_pinched)
            # All accumulators are per slot. Pool steps by step count and
            # first events by event count, including unsuccessful episodes.
            self.arm = {key: self.candidates.new_zeros(n) for key in (
                'arm steps', 'raw IK over budget', 'sent over budget',
                'request to sent z (cm)', 'request to sent rotation (deg)',
                'sent to measured z (cm)', 'sent to measured rotation (deg)',
                'z tracking failures', 'IK flip before 20cm', 'jaw error 40cm (deg)',
                'near closures', 'width at closure (mm)', 'bilateral at closure')}
        # Keep the ring on the simulation device. Transfer only at a log write.
        self.history = self.candidates.new_empty((window_size, 11 + len(self.episode_fields) + len(self.arm)))
        self.size = self.cursor = 0

    def reset(self, ids):
        self.initial_yaw[ids] = float('nan')
        self.steps_from_40[ids] = float('nan')
        self._entry_angles[ids] = float('nan')
        self.seconds_20_to_5[ids] = 0.
        self.ever_aligned[ids] = False
        self.positive_before_20[ids] = 0.
        self.ever_pinched[ids] = False
        self.before[ids] = 0.
        self.totals[ids] = 0.
        if self.track_arm:
            self.last_ik[ids] = 0.
            self._flip[ids] = False
            for value in self.arm.values():
                value[ids] = 0.

    @torch.no_grad()
    def record_arm(self, env):
        """After physics and termination checks, before observe() updates first entries."""
        a = self.arm
        raw, sent, start = env._arm_ik_solution, env._arm_position_target, env._arm_step_start
        budget = env.cfg['env'].get('armMaxJointTargetVelocity', 1.) * env.dt * env.control_freq_low
        a['arm steps'].add_(1.)
        a['raw IK over budget'].add_((raw - start).abs().amax(1) > budget + 1.e-5)
        a['sent over budget'].add_((sent - start).abs().amax(1) > budget + 1.e-5)
        # Compare consecutive unprojected IK branches, never a measured joint
        # or an old command from the preceding episode. J5=0 after reset.
        jump = (raw - self.last_ik).abs()
        flip = (jump[:, 3] > 2.5) & (jump[:, 5] > 2.5) & (raw[:, 4] * self.last_ik[:, 4] < 0)
        self.last_ik.copy_(raw)
        self._flip.copy_(flip)

        p, r = env._piper_ik.forward(sent)
        request = quat_to_matrix(env.curr_ee_goal_orn_quat)
        measured = quat_to_matrix(env._robot_root_states[:, 3:7]).transpose(1, 2) @ quat_to_matrix(env.ee_orn)

        def angle(other):
            trace = (r * other).sum((1, 2))
            return ((trace - 1.) * .5).clamp(-1., 1.).acos().rad2deg()

        # last_ee_pos is the measured local TCP used by check_termination().
        z, wanted, actual = p[:, 2], env.curr_ee_goal_cart[:, 2], env.last_ee_pos[:, 2]
        a['request to sent z (cm)'].add_((wanted - z).abs(), alpha=100.)
        a['request to sent rotation (deg)'].add_(angle(request))
        a['sent to measured z (cm)'].add_((z - actual).abs(), alpha=100.)
        a['sent to measured rotation (deg)'].add_(angle(measured))
        a['z tracking failures'].copy_((wanted - actual).abs() > .2)

        # Match the evaluator: first nonnegative -> negative command within
        # 20 cm of the object centre. Measure the fingers, not the command.
        close = ((env.last_actions[:, 6] >= 0) & (env.actions[:, 6] < 0)
                 & (env.curr_dist < .20) & (a['near closures'] == 0))
        width = env._dof_pos[:, env.finger_ids]
        a['near closures'].add_(close)
        a['width at closure (mm)'].add_((width[:, 0] - width[:, 1]) * close, alpha=1000.)
        a['bilateral at closure'].add_(env._grip.pinched & close)

    @torch.no_grad()
    def set_initial_pose(self, ids, obj):
        """Undo the asset's resting orientation in R_reset = Rz(yaw) @ R_rest."""
        if self.init_quat is None or 'sugar_box' not in self.names:
            return
        relative = quat_to_matrix(obj[ids, 3:7]) @ quat_to_matrix(self.init_quat[ids]).transpose(1, 2)
        yaw = torch.atan2(relative[:, 1, 0], relative[:, 0, 0]).rad2deg()
        self.initial_yaw[ids] = (yaw + 180.).remainder(360.) - 180.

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
        if self.track_stepwise:
            positive = reward.clamp_min(0.)
            self.totals[:, -2].add_(positive)
            self.totals[:, -1].add_(reward.clamp_max(0.))
            # observe() has already run. Exclude the crossing action itself and
            # all later payouts, even if the hand subsequently leaves the region.
            self.positive_before_20.add_(positive * self._entry_angles[:, 0].isnan())

    @torch.no_grad()
    def observe(self, obj, tcp_pos, tcp_quat, pinched, *, step_seconds=0.):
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
        nearest = dist_sq.amin(1)
        # Count elapsed high-level actions between the two first events. Crossing
        # 40 cm and pinching on the same step is a valid zero-step interval.
        entered = (nearest <= self.thresholds[0]) & self.steps_from_40.isnan() & ~self.ever_pinched
        self.steps_from_40.add_(~self.ever_pinched).masked_fill_(entered, 0.)
        # Accumulate from the end of the first 20 cm step through the first
        # 5 cm step. A single action crossing both thresholds takes zero time.
        timing = self._entry_angles[:, 0].isfinite() & self._entry_angles[:, 2].isnan()
        self.seconds_20_to_5.add_(timing & ~self.ever_pinched, alpha=step_seconds)
        # tr(R_tcp^T R_i) = 1 + 2 cos(theta_i). Test both strict thresholds
        # on each full candidate before pooling across the bank or over time.
        trace = (rot[:, None] * self.candidates[..., :3, :3]).sum((-1, -2))
        aligned = (dist_sq < self.thresholds[3]) & (trace > 1. + 2. * math.cos(math.radians(20.)))
        self.ever_aligned.logical_or_(aligned.any(1) & ~self.ever_pinched)
        first = (nearest[:, None] <= self.thresholds[1:]) & self._entry_angles.isnan()
        first &= ~self.ever_pinched[:, None]
        crossing = first.any(1)
        if self.track_arm:
            # Strictly earlier than the first 20 cm entry. Never count a flip
            # on the crossing step or after the hand moves back out.
            outside = (nearest > self.thresholds[1]) & self._entry_angles[:, 0].isnan()
            self.arm['IK flip before 20cm'].masked_fill_(self._flip & outside & ~self.ever_pinched, 1.)
            crossing |= entered
        self.ever_pinched.logical_or_(pinched)
        ids = crossing.nonzero().flatten()
        if not ids.numel():
            return
        # Fixed across every reward/ablation. Select by path and approach only;
        # using closing error in the selection would bias the measurement.
        support, cos = axis_match(pos[ids], rot[ids], self.candidates[ids])
        best, index = support.max(1)
        index = torch.where(best > 0, index, dist_sq[ids].argmin(1))
        angle = cos.gather(1, index[:, None]).acos().rad2deg()
        if self.track_arm:
            self.arm['jaw error 40cm (deg)'][ids] += angle[:, 0] * entered[ids]
        self._entry_angles[ids] = torch.where(first[ids], angle, self._entry_angles[ids])

    @torch.no_grad()
    def finish(self, ids, successes):
        """Called once with the filtered terminal IDs, before any slot is reset."""
        capacity = len(self.history)
        ids = ids[-capacity:]
        rows = torch.stack((ids % len(self.names), *self._entry_angles[ids].unbind(1),
                            self.ever_pinched[ids], successes[ids], self.steps_from_40[ids],
                            self.positive_before_20[ids], self.initial_yaw[ids],
                            self.seconds_20_to_5[ids], self.ever_aligned[ids],
                            *self.totals[ids].unbind(1), *(v[ids] for v in self.arm.values())), dim=1)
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
        obj, a20, a10, a5, pinched, success, steps, early, yaw, seconds, aligned, *totals = rows.unbind(1)
        counts = {'episodes': torch.ones_like(obj), 'successes': success,
                  'pinched episodes': pinched, 'successes after pinch': pinched * success,
                  'joint alignments 5cm 20deg': aligned,
                  'entries 40cm': steps.isfinite(), 'successes after 5cm': a5.isfinite() * success}
        # Pair each numerator with its own denominator. In particular a pinch
        # outside 5 cm can lead to success without contributing to conversion.
        means = {'success rate': (success, 'episodes'),
                 'success after pinch': (counts['successes after pinch'], 'pinched episodes'),
                 'success after 5cm': (counts['successes after 5cm'], 'entries 5cm'),
                 'entry rate 40cm': (counts['entries 40cm'], 'episodes')}
        for radius, angle in zip(('20cm', '10cm', '5cm'), (a20, a10, a5)):
            count = 'entries ' + radius
            counts[count] = angle.isfinite()
            means['entry rate ' + radius] = (counts[count], 'episodes')
            means['jaw error ' + radius + ' (deg)'] = (angle.nan_to_num(), count)
        # Every 5 cm entry also crosses 20 cm in this episode, possibly on the same frame.
        means['conversion rate 20cm to 5cm'] = (counts['entries 5cm'], 'entries 20cm')
        means['seconds 20cm to 5cm'] = (seconds * counts['entries 5cm'], 'entries 5cm')
        means['joint alignment rate 5cm 20deg'] = (aligned, 'episodes')
        if self.track_stepwise:
            counts['pinches after 40cm'] = steps.isfinite() * pinched
            means['steps 40cm to pinch'] = (steps.nan_to_num() * pinched, 'pinches after 40cm')
            means['positive reward before 20cm'] = (early * counts['entries 20cm'], 'entries 20cm')
        for field, total in zip(self.episode_fields, totals):
            means[field] = (total, 'episodes')
        if self.track_arm:
            a = dict(zip(self.arm, totals[len(self.episode_fields):]))
            counts['arm steps'] = a['arm steps']
            counts['near closures'] = a['near closures']
            for key in ('raw IK over budget', 'sent over budget', 'request to sent z (cm)',
                        'request to sent rotation (deg)', 'sent to measured z (cm)',
                        'sent to measured rotation (deg)'):
                means[key] = (a[key], 'arm steps')
            means['z tracking failure rate'] = (a['z tracking failures'], 'episodes')
            means['IK flip rate before 20cm'] = (a['IK flip before 20cm'] * a20.isfinite(), 'entries 20cm')
            means['jaw error 40cm (deg)'] = (a['jaw error 40cm (deg)'], 'entries 40cm')
            means['width at closure (mm)'] = (a['width at closure (mm)'], 'near closures')
            means['bilateral at closure'] = (a['bilateral at closure'], 'near closures')

        values = torch.stack((*counts.values(), *(v for v, _ in means.values())), dim=1)
        sums = rows.new_zeros((len(self.names), values.size(1)))
        sums.index_add_(0, obj.long(), values)
        result = {}
        for name, row in zip(('total', *self.names), [sums.sum(0).tolist(), *sums.tolist()]):
            prefix = 'Grasp pose / ' + name + ' / '
            for field, count in zip(counts, row):
                result[prefix + field] = int(count)
            for (field, (_, denominator)), total in zip(means.items(), row[len(counts):]):
                count = result[prefix + denominator]
                if count:
                    result[prefix + field] = total / count

        if self.init_quat is not None and 'sugar_box' in self.names:
            sugar = (obj == self.names.index('sugar_box')) & yaw.isfinite()
            for left in range(-180, 180, 45):
                selected = sugar & (yaw >= left) & (yaw < left + 45)
                prefix = f'Grasp pose / sugar_box / initial yaw [{left},{left+45}) deg / '
                for label, group in (('episodes', selected), ('entries 5cm', selected & a5.isfinite())):
                    count = result[prefix + label] = int(group.sum())
                    suffix = '' if label == 'episodes' else ' after 5cm'
                    wins = result[prefix + 'successes' + suffix] = int(success[group].sum())
                    if count:
                        rate = 'success rate' if label == 'episodes' else 'success after 5cm'
                        result[prefix + rate] = wins / count
        return result
