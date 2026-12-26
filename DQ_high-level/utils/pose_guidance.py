"""Training-only Step V2 teacher. No change to the actor, simulator actions or D samples."""
import math

import torch
from torch.nn import functional as F

from utils.config import ee_delta_limits
from utils.d1_piper_ik import quat_to_matrix, rotation_vector
from utils.pose_backoff import select_entry
from utils.pose_prior import object_tcp_pose, pose_vector
from utils.pose_samples import distance_bin


# Saved once per decision, before simulation. Layout: two axes in arm-base
# coordinates, two nonnegative weights, six old normalized arm commands and
# the local candidate index (-1 before selection, stored for inspection).
LABEL_WIDTH = 6 + 2 + 6 + 1


def _dot(x, y):
    return (x * y).sum(-1)


def _angle(x, y):
    return _dot(x, y).clamp(-1., 1.).acos()


def _rotate_columns(r, axis, radians):
    """Left-multiply by the exponential of an object-frame rotation vector."""
    k = axis[:, :, None].expand_as(r)
    s, c = radians.sin()[:, None, None], radians.cos()[:, None, None]
    return c * r + s * torch.cross(k, r, dim=1) + (1 - c) * k * (k * r).sum(1, keepdim=True)


def four_support(scores):
    """Scores ordered as unchanged, shift, turn, both. Ties imply no extra push."""
    hold, move, turn, both = scores.unbind(-1)
    dp = torch.maximum(move, both) - torch.maximum(hold, turn)
    dr = torch.maximum(turn, both) - torch.maximum(hold, move)
    return torch.stack((dp, dr), -1).clamp_min(0.)


def direction_loss(mean, labels, margin):
    """One-sided PPO auxiliary. The old mean and the labels never receive gradients."""
    axes, weight, old, _ = labels.detach().split((6, 2, 6, 1), dim=-1)
    axes = axes.reshape(-1, 2, 3)
    raw = mean[:, :6].reshape(-1, 2, 3)
    # A saturated mean can still be corrected towards the interior, but never
    # pushed further out. Measure the change in executed (clamped) units.
    inward = (raw * axes < 0)
    current = raw.clamp(-1., 1.)
    current = torch.where(inward, raw + (current - raw).detach(), current)
    change = _dot(current - old.reshape_as(raw), axes)
    count = (weight > 0).sum(0).clamp_min(1)
    losses = (weight * (margin - change).relu().square()).sum(0) / count
    shift = (change.detach() * (weight > 0)).sum(0) / count
    return losses.sum(), {'position loss': losses[0], 'rotation loss': losses[1],
                          'position mean change': shift[0], 'rotation mean change': shift[1]}


class PoseGuidance:
    """One fixed V4 reference per approach. Query D on a constant-radius shell."""

    def __init__(self, cfg, candidates, obj_ids, support, names):
        self.cfg, self.mode = cfg, cfg['guidance']
        self.radius = cfg['guidanceBackoff']
        self.turn = math.radians(cfg['guidanceTurnDeg'])
        self.threshold = math.radians(cfg['guidanceMinDeg'])
        self.bank = candidates
        self.valid = support[math.ceil(self.radius * 100 - 1.e-6)][obj_ids]
        self.entries = candidates[..., :3, 3] - self.radius * candidates[..., :3, 2]
        self.names = tuple(names)
        self.rows = torch.arange(len(candidates), device=candidates.device)
        self.choice = torch.full_like(self.rows, -1)
        self.stopped = torch.zeros_like(self.rows, dtype=torch.bool)
        self.contacted = torch.zeros_like(self.stopped)
        self.previous = candidates.new_zeros((len(candidates), 2))
        self.improving = torch.zeros_like(self.previous, dtype=torch.bool)
        self.crossed = torch.zeros_like(self.improving)
        self.scale = candidates.new_zeros(2)
        self.gaps = []
        self.totals = {}

    def reset(self, ids):
        self.choice[ids] = -1
        self.stopped[ids] = False
        self.contacted[ids] = False
        self.improving[ids] = False
        self.previous[ids] = 0.
        self.crossed[ids] = False

    def restore(self, scale):
        self.scale.zero_()
        if scale is not None:
            self.scale.copy_(scale)
        self.gaps.clear()
        self.totals.clear()

    def finish_rollout(self):
        """Use only earlier rollouts to normalize each type of score improvement."""
        if self.gaps:
            gaps = torch.cat(self.gaps)
            med = gaps.masked_fill(gaps <= 0, float('nan')).nanmedian(dim=0).values
            self.scale.copy_(torch.where(torch.isfinite(med), med, self.scale))
            self.gaps.clear()

    def _record(self, name, value):
        if name not in self.totals:
            self.totals[name] = torch.zeros_like(self.rows, dtype=torch.float32)
        self.totals[name].add_(value)

    def metrics(self):
        """Aggregate counts before division. Sync once per log write, not per action."""
        if not self.totals:
            return {}
        keys = list(self.totals)
        data = torch.stack(list(self.totals.values()), 1)
        self.totals.clear()
        n = len(self.names)
        data = F.pad(data, (0, 0, 0, -len(data) % n)).view(-1, n, len(keys)).sum(0)
        rows = torch.cat((data.sum(0, keepdim=True), data)).cpu().tolist()
        result = {}
        for obj, row in zip(('all', *self.names), rows):
            d = dict(zip(keys, row))
            if obj == 'all':
                for k in ('window', 'eligible', 'active'):
                    result['Guidance / ' + k + ' frames'] = d[k]
                for k in ('eligible', 'active', 'position', 'rotation', 'blocked'):
                    result['Guidance / ' + k + ' fraction'] = d[k] / max(d['window'], 1)
                for k in ('hold', 'shift', 'turn', 'both', 'position gap', 'rotation gap',
                          'position weight', 'rotation weight'):
                    if k in d:
                        result['Guidance / ' + k] = d[k] / max(d['eligible'], 1)
            for radius in ('40', '20'):
                count = d[radius]
                result[f'Guidance/crossings {radius}cm/{obj}'] = count
                if count:
                    for key in ('approach', 'wrist', 'jaw'):
                        result[f'Guidance/{key} error {radius}cm deg/{obj}'] = d[radius + key] / count
                    result[f'Guidance/both below 15deg {radius}cm/{obj}'] = d[radius + 'ok'] / count
        for key, scale in zip(('position', 'rotation'), self.scale.tolist()):
            result[f'Guidance / {key} gap scale'] = scale
        return result

    def _select(self, env, p, r, world_obj, start, scale):
        if self.cfg.get('rayApproach', False):
            # The reward has already selected the reference at reset or at
            # the end of the last action, independently of D's availability.
            shared = env.joint_approach.choice
            same = (shared >= 0) & (self.choice == shared)
            self.choice.copy_(shared)
            return same
        height = env._cube_root_states[:, 2] - env.table_heights.reshape(-1)
        choice, keep = select_entry(self.bank, self.entries, self.valid, self.choice,
                                    p, r, world_obj, height, scale)
        self.choice.copy_(torch.where(start | keep, choice, -1))
        return keep

    def _score(self, prior, q, qp, r, rp, eligible, use):
        """Only score recently trained object/bin pairs. Never call pool.record."""
        if self.mode == 'geometry':
            return (eligible[:, None] & use).float()
        ids = eligible.nonzero().flatten()
        weight = q.new_zeros((len(q), 2))
        if not len(ids):
            return weight
        q, qp, r, rp = q[ids], qp[ids], r[ids], rp[ids]
        poses = pose_vector(torch.cat((q, qp, q, qp)), torch.cat((r, r, rp, rp)))
        scores = prior.discriminator(prior.features, prior.obj_ids[ids].repeat(4), poses).view(4, -1).T
        gap = four_support(scores)
        self.gaps.append(gap)
        ready = self.scale > 1.e-7
        # If one scale is still warming up, its joint advantage cannot
        # justify the other correction by itself. Compare it to hold alone.
        solo = (scores[:, 1:3] - scores[:, :1]).clamp_min(0.)
        supported = torch.where(ready.all(), gap, solo)
        weights = (supported / self.scale.clamp_min(1.e-7)).clamp_max(1.) * ready
        weight[ids] = weights
        best = scores.argmax(1)
        # Report unmasked preferences separately from the actionable labels.
        wins = torch.full_like(self.choice, -1)
        wins[ids] = best
        for i, key in enumerate(('hold', 'shift', 'turn', 'both')):
            self._record(key, wins == i)
        for i, key in enumerate(('position gap', 'rotation gap')):
            buf = q.new_zeros(len(weight))
            buf[ids] = gap[:, i]
            self._record(key, buf)
        return weight

    @torch.no_grad()
    def collect(self, env, prior, mean):
        """Pre-action world measurements -> detached PPO labels in the arm-base frame."""
        cfg = self.cfg
        pos_step, rot_step = ee_delta_limits(env.cfg['env'])
        obj = env._cube_root_states
        p, r = object_tcp_pose(obj, env.ee_pos, env.ee_orn)
        world_obj = quat_to_matrix(obj[:, 3:7])
        points = self.bank[..., :3, 3]

        def distance(x):
            return (points - x[:, None]).square().sum(-1).amin(1).sqrt()

        dist = distance(p)
        forces = env._contact_forces.index_select(1, env._grip_fingers)
        contact = (forces.norm(dim=-1).amax(1) > env._grip.force) & (env.progress_buf > 0)
        self.contacted.logical_or_(contact | prior.stopped | env._grip.pinched)
        # Keep the two measurement radii independent of the supervision window.
        start = (dist <= max(.40, cfg['guidanceStart'])) & ~self.contacted
        same = self._select(env, p, r, world_obj, start, pos_step / rot_step)
        ref = self.bank[self.rows, self.choice.clamp_min(0)]
        g, target = ref[:, :3, 3], ref[:, :3, :3]
        u = F.normalize(p - g, dim=-1)
        z = -target[:, :, 2]
        axis = z - _dot(u, z)[:, None] * u
        side = F.normalize(axis, dim=-1)
        rv = rotation_vector(target @ r.transpose(1, 2))
        spin = F.normalize(rv, dim=-1)
        theta, phi = _angle(u, z), rv.norm(dim=-1)
        jaw = _dot(r[:, :, 1], target[:, :, 1]).abs().clamp_max(1.).acos()
        error = torch.stack((theta, phi), -1)
        for i, cm in enumerate(('40', '20')):
            hit = start & (self.choice >= 0) & (dist <= float(cm) * .01) & ~self.crossed[:, i]
            self.crossed[:, i].logical_or_(hit)
            self._record(cm, hit)
            for key, ang in (('approach', theta), ('wrist', phi), ('jaw', jaw)):
                self._record(cm + key, ang.rad2deg().masked_fill(~hit, 0.))
            self._record(cm + 'ok', hit & (error.amax(1) < math.radians(15.)))
        self.stopped.logical_or_(dist <= cfg['guidanceEnd'])
        window = start & (dist <= cfg['guidanceStart']) & ~self.stopped & (self.choice >= 0)
        improving = same[:, None] & (error < self.previous)
        settled = improving & self.improving
        self.previous.copy_(error)
        self.improving.copy_(improving)

        # Radius is held fixed, so advancing directly towards the object cannot
        # improve one of the virtual poses just by getting closer.
        arc = theta.clamp_max(self.turn)[:, None]
        q = g + self.radius * u
        qp = g + self.radius * (arc.cos() * u + arc.sin() * side)
        rp = _rotate_columns(r, spin, phi.clamp_max(rot_step))
        use = (error >= self.threshold) & (error < math.pi - 1.e-5)
        use[:, 0] &= axis.norm(dim=1) > 1.e-5
        use[:, 1] &= (_dot(rp[:, :, 1], target[:, :, 1]).abs() >= jaw.cos() - 1.e-5)
        if self.mode == 'position':
            use[:, 1] = False
        elif self.mode == 'rotation':
            use[:, 0] = False

        # The commands integrate in piper_base_link. Prevent repeated pushes
        # along an axis where the accumulated goal already leads the real hand.
        inv = quat_to_matrix(env._robot_root_states[:, 3:7]).transpose(1, 2)
        base_obj = inv @ world_obj
        axes = torch.stack((side, spin), 1) @ base_obj.transpose(1, 2)
        actual = (inv @ (env.ee_pos - env.arm_base).unsqueeze(-1)).squeeze(-1)
        ahead = env.curr_ee_goal_cart - actual
        lead = rotation_vector(quat_to_matrix(env.curr_ee_goal_orn_quat) @ (base_obj @ r).transpose(1, 2))
        blocked = torch.stack((_dot(ahead, axes[:, 0]) > pos_step, _dot(lead, axes[:, 1]) > rot_step), 1)
        joints = env._dof_pos[:, env.arm_ids]
        slack = torch.minimum(joints - env.dof_limits_lower[env.arm_ids],
                              env.dof_limits_upper[env.arm_ids] - joints)
        near = slack.amin(1) < math.radians(env.cfg['reward'].get('armLimitStartDeg', 10.))
        old = mean[:, :6].clamp(-1., 1.).reshape(-1, 2, 3)
        delta = (old + cfg['guidanceMargin'] * axes).clamp(-1., 1.) - old
        blocked |= _dot(delta, axes) < 1.e-6
        goal = env.curr_ee_goal_cart + pos_step * (old[:, 0] + delta[:, 0])
        low, high = env.cfg['env'].get('eeGoalZRange', (-.6, .6))
        blocked[:, 0] |= ((goal[:, 0] < 0) | (goal[:, 0] > .7) | (goal[:, 1].abs() > .7)
                          | (goal[:, 2] < low) | (goal[:, 2] > high))
        blocked |= settled | near[:, None]
        self._record('blocked', window & (blocked & use).any(1))
        # Score only feasible combinations. If a turn is blocked, a high
        # joint score must never overrule a shift that scores below hold.
        use &= ~blocked
        qp = torch.where(use[:, :1], qp, q)
        rp = torch.where(use[:, 1:, None], rp, r)
        # Round off float32 noise at the exact 10 cm bin boundary, just as V4 does.
        d0, d1 = ((distance(v) * 1.e6).round() / 1.e6 for v in (q, qp))
        eligible = (window & use.any(1) & (distance_bin(d0) == distance_bin(d1))
                    & prior.pool.allowed(prior.obj_ids, d0))
        w = self._score(prior, q, qp, r, rp, eligible, use)
        w.masked_fill_(~use, 0.)
        self._record('window', window)
        self._record('eligible', eligible)
        self._record('active', w.amax(1) > 0)
        for i, key in enumerate(('position', 'rotation')):
            self._record(key, w[:, i] > 0)
            self._record(key + ' weight', w[:, i])
        return torch.cat((axes.flatten(1), w, old.flatten(1), self.choice[:, None].float()), 1)
