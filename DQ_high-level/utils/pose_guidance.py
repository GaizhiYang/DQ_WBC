"""Training-only Step V2 teacher. No change to the actor, simulator actions or D samples."""
import math

import torch
from torch.nn import functional as F

from utils.config import ee_delta_limits
from utils.d1_piper_ik import quat_to_matrix, rotation_vector
from utils.d1_piper_orientation import integrate_rotation_vector
from utils.pose_backoff import select_entry
from utils.pose_prior import object_tcp_pose, pose_vector
from utils.pose_samples import distance_bin


# Saved once per decision, before simulation. Layout: two axes in arm-base
# coordinates, two nonnegative weights, six old normalized arm commands and
# the local candidate index (-1 before selection, stored for inspection).
LABEL_WIDTH = 6 + 2 + 6 + 1
# V2 and V3 save the two evaluated command increments just before the index.
LABEL_WIDTH_V2 = LABEL_WIDTH + 2


def _dot(x, y):
    return (x * y).sum(-1)


def _angle(x, y):
    return _dot(x, y).clamp(-1., 1.).acos()


def _jaw_angle(r, target):
    # Only the closing axis is unsigned. D still sees the full TCP rotation.
    return _dot(r[:, :, 1], target[:, :, 1]).abs().clamp_max(1.).acos()


def _jaw_spin(r, target, base_obj):
    """Shortest turn towards either sign of the selected grasp's closing axis."""
    y, goal = r[:, :, 1], target[:, :, 1]
    # At exactly 90 degrees use the candidate's own sign (sign(0) would stall).
    goal = torch.where((_dot(y, goal) < -1.e-6)[:, None], -goal, goal)
    spin = torch.cross(y, goal, dim=-1)
    return F.normalize(_apply(base_obj, spin), dim=-1)


def _apply(r, v):
    return (r @ v.unsqueeze(-1)).squeeze(-1)


def _room(x, axis, low, high):
    """Largest scalar step along a unit vector without clipping any component."""
    gap = torch.where(axis > 0, high - x, x - low)
    return (gap / axis.abs().clamp_min(1.e-8)).masked_fill(
        axis.abs() < 1.e-7, torch.inf).amin(-1).clamp_min(0.)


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
    if labels.shape[-1] == LABEL_WIDTH_V2:
        axes, weight, old, margin, _ = labels.detach().split((6, 2, 6, 2, 1), dim=-1)
    else:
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
    """One V4 reference per comparison. Query D on a constant-radius shell."""

    def __init__(self, cfg, candidates, obj_ids, support, names):
        self.cfg, self.mode = cfg, cfg['guidance']
        self.version = cfg.get('guidanceVersion', 'v1')
        self.jaw_guidance = self.version in ('v3', 'v3_static', 'v3_gated', 'v3_wrist')
        self.command_guidance = self.version == 'v2' or self.jaw_guidance
        self.label_width = LABEL_WIDTH_V2 if self.command_guidance else LABEL_WIDTH
        self.goal_bounds = None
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
        self.radii = ('40', '20', '10') if self.jaw_guidance else ('40', '20')
        self.crossed = torch.zeros((len(candidates), len(self.radii)), dtype=torch.bool, device=candidates.device)
        if self.jaw_guidance:
            self.last_yaw = candidates.new_zeros(len(candidates))
            self.yaw_ready = torch.zeros_like(self.stopped)
            self.expected_turn = torch.zeros_like(self.last_yaw)
            self.check_turn = torch.zeros_like(self.stopped)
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
        if self.jaw_guidance:
            self.yaw_ready[ids] = False
            self.check_turn[ids] = False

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
            result[f'Guidance/position labels/{obj}'] = d['position']
            result[f'Guidance/downward labels/{obj}'] = d['downward']
            result[f'Guidance/downward conflicts/{obj}'] = d['conflict']
            if d['position']:
                # Same denominator as the original offline label audit.
                result[f'Guidance/downward conflict rate/{obj}'] = d['conflict'] / d['position']
            if d['downward']:
                result[f'Guidance/conflict given downward/{obj}'] = d['conflict'] / d['downward']
            if self.jaw_guidance:
                for key in ('jaw needed', 'jaw feasible', 'jaw eligible', 'rotation labels',
                            'continued turns', 'yaw forecasts'):
                    result[f'Guidance/{key}/{obj}'] = d[key]
                if d['jaw eligible']:
                    result[f'Guidance/rotation label rate/{obj}'] = d['rotation labels'] / d['jaw eligible']
                if d['yaw forecasts']:
                    result[f'Guidance/base yaw MAE deg/{obj}'] = d['yaw absolute error'] / d['yaw forecasts']
            for radius in self.radii:
                count = d[radius]
                result[f'Guidance/crossings {radius}cm/{obj}'] = count
                if count:
                    for key in ('approach', 'wrist', 'jaw'):
                        result[f'Guidance/{key} error {radius}cm deg/{obj}'] = d[radius + key] / count
                    result[f'Guidance/both below 15deg {radius}cm/{obj}'] = d[radius + 'ok'] / count
                    if self.jaw_guidance:
                        result[f'Guidance/jaw aligned {radius}cm/{obj}'] = d[radius + 'aligned'] / count
        for key, scale in zip(('position', 'rotation'), self.scale.tolist()):
            result[f'Guidance / {key} gap scale'] = scale
        return result

    def _select(self, env, p, r, world_obj, start, scale):
        if self.cfg.get('rayApproach', False):
            # The reward has already selected the reference at reset or at
            # the end of the last action, independently of D's availability.
            shared = env.joint_approach.reward_choice if self.command_guidance else env.joint_approach.choice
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

    def _predicted_frame(self, env, inv, base_obj, window):
        """Object-to-arm rotation after one expected high-level period, before acting."""
        # inv is world-to-base. Observe *every* step, even before entering 1 m.
        yaw = torch.atan2(inv[:, 0, 1], inv[:, 0, 0])
        delta = (yaw - self.last_yaw + math.pi).remainder(2 * math.pi) - math.pi
        # Validate the last prediction against actual chassis motion. A reset
        # discards that pair, and the actor's sampled wrist does not enter it.
        err = (delta - self.expected_turn + math.pi).remainder(2 * math.pi) - math.pi
        self._record('yaw forecasts', self.check_turn)
        self._record('yaw absolute error', err.abs().rad2deg().masked_fill(~self.check_turn, 0.))
        # control_freq_low still describes the last action. The next duration
        # is sampled inside step(), uniformly from {init - 1, init} if random.
        if self.version == 'v3_static':
            self.expected_turn.zero_()
        else:
            ratio = (env.control_freq_low_init - .5) / env.control_freq_low if env.rand_control else 1.
            self.expected_turn.copy_((delta * ratio).masked_fill(~self.yaw_ready, 0.))
        self.check_turn.copy_(window & self.yaw_ready)
        self.last_yaw.copy_(yaw)
        self.yaw_ready.fill_(True)
        # Inverse of a world yaw, expressed about world up in the current base.
        return _rotate_columns(base_obj, inv[:, :, 2], -self.expected_turn)

    def _command_probes(self, env, old, pos_step, rot_step, base_obj, up, actual,
                        offset, target, error, wrist_frame=None):
        """Integrate four arm goals from the same pre-action state. No simulation writes."""
        if self.goal_bounds is None:
            low, high = env.cfg['env'].get('eeGoalZRange', (-.6, .6))
            self.goal_bounds = old.new_tensor([[0., -.7, low], [.7, .7, high]])
        low, high = self.goal_bounds.unbind()
        obj_base = base_obj.transpose(1, 2)
        goal_rot = env.curr_ee_goal_orn_quat
        raw_goal = env.curr_ee_goal_cart + pos_step * old[:, 0]
        goal = raw_goal.clamp(low, high)
        # Baseline is the clipped mean applied to the accumulated controller
        # target, not an increment applied to the measured hand.
        rel = offset + _apply(obj_base, goal - actual)
        u = F.normalize(rel, dim=-1)
        z = -target[:, :, 2]
        # All four wrist probes share the same chassis prediction. Keep V2's
        # horizontal shift and shell points in the measured frame.
        if wrist_frame is None:
            wrist_frame = base_obj
        wrist_obj = wrist_frame.transpose(1, 2)
        r = wrist_obj @ quat_to_matrix(integrate_rotation_vector(goal_rot, rot_step * old[:, 1]))
        if self.jaw_guidance and self.version != 'v3_wrist':
            spin = _jaw_spin(r, target, wrist_frame)
        else:
            rv = rotation_vector(target @ r.transpose(1, 2))
            spin = F.normalize(_apply(wrist_frame, rv), dim=-1)
        angle = _jaw_angle(r, target) if self.jaw_guidance else rv.norm(dim=-1)
        baseline = torch.stack((_angle(u, z), angle), 1)

        # World horizontal tangent in the arm frame, including chassis roll/pitch.
        tangent = torch.cross(up, _apply(base_obj, u), dim=-1)
        outward = _apply(base_obj, z)
        side = F.normalize(tangent, dim=-1) * _dot(tangent, outward).sign()[:, None]
        axes = torch.stack((side, spin), 1)

        # Credit progress already supplied by the original goal. Only request
        # the residual up to one margin, in normalized action units.
        cap = self.cfg['guidanceMargin']
        radius = rel.norm(dim=1).clamp_min(1.e-6)
        progress = (error - baseline).clamp_min(0.)
        credited_angle = torch.minimum(progress[:, 0], torch.atan(cap * pos_step / radius))
        shift = (cap - radius * credited_angle.tan() / pos_step).clamp_min(0.)
        if self.jaw_guidance and self.version != 'v3_gated':
            # A small improvement does not mean the fingers are aligned.
            turn = torch.full_like(angle, cap)
        else:
            turn = (cap - progress[:, 1] / rot_step).clamp_min(0.)
        # If a component of the uncorrected goal was already clipped, a
        # command increment on it could silently tilt a horizontal correction.
        clipped = ((raw_goal != goal) & (side.abs() > 1.e-7)).any(1)
        room = _room(goal, side, low, high) / pos_step
        shift = torch.minimum(shift, room).masked_fill(clipped, 0.)
        margin = torch.minimum(torch.stack((shift, turn), 1), _room(old, axes, -1., 1.))
        delta = margin[:, :, None] * axes
        corrected = (raw_goal + pos_step * delta[:, 0]).clamp(low, high)
        v = F.normalize(rel + _apply(obj_base, corrected - goal), dim=-1)
        rp = wrist_obj @ quat_to_matrix(integrate_rotation_vector(
            goal_rot, rot_step * (old[:, 1] + delta[:, 1])))

        # No lateral label for an undefined azimuth, or for a correction
        # that fails to improve its own error relative to the old command.
        valid = (baseline >= self.threshold) & (baseline < math.pi - 1.e-5) & (margin > 1.e-6)
        vertical = math.sin(math.radians(1.))
        valid[:, 0] &= ((tangent.norm(dim=1) > vertical)
                        & (torch.cross(up, outward, dim=-1).norm(dim=1) > vertical)
                        & (_angle(v, z) < baseline[:, 0] - 1.e-6))
        if self.jaw_guidance:
            valid[:, 1] &= _jaw_angle(rp, target) < angle - 1.e-6
        else:
            valid[:, 1] &= (rotation_vector(target @ rp.transpose(1, 2)).norm(dim=-1) < baseline[:, 1] - 1.e-6)
            valid[:, 1] &= (_dot(rp[:, :, 1], target[:, :, 1]).abs()
                            >= _dot(r[:, :, 1], target[:, :, 1]).abs() - 1.e-5)
        return u, v, r, rp, axes, margin, valid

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
        # Measure pre-contact alignment even after the supervision window ends.
        start = (dist <= max(.40, cfg['guidanceStart'])) & ~self.contacted
        same = self._select(env, p, r, world_obj, start, pos_step / rot_step)
        ref = self.bank[self.rows, self.choice.clamp_min(0)]
        g, target = ref[:, :3, 3], ref[:, :3, :3]
        u = F.normalize(p - g, dim=-1)
        z = -target[:, :, 2]
        rv = rotation_vector(target @ r.transpose(1, 2))
        theta, phi = _angle(u, z), rv.norm(dim=-1)
        jaw = _jaw_angle(r, target)
        error = torch.stack((theta, jaw if self.jaw_guidance else phi), -1)
        for i, cm in enumerate(self.radii):
            hit = start & (self.choice >= 0) & (dist <= float(cm) * .01) & ~self.crossed[:, i]
            self.crossed[:, i].logical_or_(hit)
            self._record(cm, hit)
            for key, ang in (('approach', theta), ('wrist', phi), ('jaw', jaw)):
                self._record(cm + key, ang.rad2deg().masked_fill(~hit, 0.))
            self._record(cm + 'ok', hit & (torch.maximum(theta, phi) < math.radians(15.)))
            if self.jaw_guidance:
                self._record(cm + 'aligned', hit & (jaw <= self.threshold))
        self.stopped.logical_or_(dist <= cfg['guidanceEnd'])
        window = start & (dist <= cfg['guidanceStart']) & ~self.stopped & (self.choice >= 0)
        improving = same[:, None] & (error < self.previous)
        settled = improving & self.improving
        self.previous.copy_(error)
        self.improving.copy_(improving)

        inv = quat_to_matrix(env._robot_root_states[:, 3:7]).transpose(1, 2)
        up = inv[:, :, 2]
        base_obj = inv @ world_obj
        actual = _apply(inv, env.ee_pos - env.arm_base)
        old = mean[:, :6].clamp(-1., 1.).reshape(-1, 2, 3)
        use = (error >= self.threshold) & (error < math.pi - 1.e-5)
        # Project both alternatives to the same shell. Radial progress alone
        # must not win the comparison. Preserve the measured wrist for lead checks.
        if self.command_guidance:
            args = (env, old, pos_step, rot_step, base_obj, up, actual, p - g, target, error)
            if self.jaw_guidance:
                frame = self._predicted_frame(env, inv, base_obj, window)
                u0, u1, r0, rp, axes, margins, valid = self._command_probes(*args, wrist_frame=frame)
                # A measured wrist can be aligned now and turn away on the next
                # command, or vice versa. Gate only on the predicted baseline.
                predicted_jaw = _jaw_angle(r0, target)
                use[:, 1] = predicted_jaw > self.threshold + 1.e-6
                self._record('jaw needed', window & use[:, 1])
                # Count labels that would be lost to the gated jaw ablation.
                progress_gate = settled[:, 1] | (jaw - predicted_jaw >= cfg['guidanceMargin'] * rot_step)
                if self.version != 'v3_gated':
                    settled[:, 1] = False
            else:
                u0, u1, r0, rp, axes, margins, valid = self._command_probes(*args)
            q, qp = g + self.radius * u0, g + self.radius * u1
            delta = margins[:, :, None] * axes
            blocked = ~valid | ~same[:, None]
        else:
            axis = z - _dot(u, z)[:, None] * u
            side = F.normalize(axis, dim=-1)
            spin = F.normalize(rv, dim=-1)
            arc = theta.clamp_max(self.turn)[:, None]
            q = g + self.radius * u
            qp = g + self.radius * (arc.cos() * u + arc.sin() * side)
            r0, rp = r, _rotate_columns(r, spin, phi.clamp_max(rot_step))
            use[:, 0] &= axis.norm(dim=1) > 1.e-5
            use[:, 1] &= (_dot(rp[:, :, 1], target[:, :, 1]).abs() >= jaw.cos() - 1.e-5)
            axes = torch.stack((side, spin), 1) @ base_obj.transpose(1, 2)
            delta = (old + cfg['guidanceMargin'] * axes).clamp(-1., 1.) - old
            blocked = _dot(delta, axes) < 1.e-6
            goal = env.curr_ee_goal_cart + pos_step * (old[:, 0] + delta[:, 0])
            low, high = env.cfg['env'].get('eeGoalZRange', (-.6, .6))
            blocked[:, 0] |= ((goal[:, 0] < 0) | (goal[:, 0] > .7) | (goal[:, 1].abs() > .7)
                              | (goal[:, 2] < low) | (goal[:, 2] > high))
        if self.mode == 'position':
            use[:, 1] = False
        elif self.mode == 'rotation':
            use[:, 0] = False

        # The commands integrate in piper_base_link. Prevent repeated pushes
        # along an axis where the accumulated goal already leads the real hand.
        ahead = env.curr_ee_goal_cart - actual
        lead = rotation_vector(quat_to_matrix(env.curr_ee_goal_orn_quat) @ (base_obj @ r).transpose(1, 2))
        blocked |= torch.stack((_dot(ahead, axes[:, 0]) > pos_step, _dot(lead, axes[:, 1]) > rot_step), 1)
        joints = env._dof_pos[:, env.arm_ids]
        slack = torch.minimum(joints - env.dof_limits_lower[env.arm_ids],
                              env.dof_limits_upper[env.arm_ids] - joints)
        near = slack.amin(1) < math.radians(env.cfg['reward'].get('armLimitStartDeg', 10.))
        blocked |= settled | near[:, None]
        self._record('blocked', window & (blocked & use).any(1))
        # Score only feasible combinations. If a turn is blocked, a high
        # joint score must never overrule a shift that scores below hold.
        use &= ~blocked
        qp = torch.where(use[:, :1], qp, q)
        rp = torch.where(use[:, 1:, None], rp, r0)
        # Round off float32 noise at the exact 10 cm bin boundary, just as V4 does.
        d0, d1 = ((distance(v) * 1.e6).round() / 1.e6 for v in (q, qp))
        matched = distance_bin(d0) == distance_bin(d1)
        if self.command_guidance:
            # An inadmissible shift cannot veto a turn at the original point.
            use[:, 0] &= matched
            qp = torch.where(matched[:, None], qp, q)
        eligible = window & use.any(1) & prior.pool.allowed(prior.obj_ids, d0)
        if not self.command_guidance:
            eligible &= matched
        w = self._score(prior, q, qp, r0, rp, eligible, use)
        w.masked_fill_(~use, 0.)
        if self.jaw_guidance:
            self._record('jaw feasible', window & use[:, 1])
            self._record('jaw eligible', eligible & use[:, 1])
            self._record('rotation labels', w[:, 1] > 0.)
            self._record('continued turns', (w[:, 1] > 0.) & progress_gate)
        self._record('window', window)
        self._record('eligible', eligible)
        self._record('active', w.amax(1) > 0)
        for i, key in enumerate(('position', 'rotation')):
            self._record(key, w[:, i] > 0)
            self._record(key + ' weight', w[:, i])
        # Count counteracting *labels*, not physical displacements or sampled actions.
        above = _dot(world_obj[:, 2, :], p - g) > 0.
        down = (w[:, 0] > 0) & above & (_dot(up, old[:, 0]) < -1.e-6)
        self._record('downward', down)
        self._record('conflict', down & (_dot(up, delta[:, 0]) > 1.e-6))
        fields = [axes.flatten(1), w, old.flatten(1)]
        if self.command_guidance:
            fields.append(margins.masked_fill(w <= 0, 0.))
        return torch.cat((*fields, self.choice[:, None].float()), 1)
