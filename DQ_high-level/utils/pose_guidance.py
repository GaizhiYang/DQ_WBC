"""Training-only Step V2 teacher. No change to the actor, simulator actions or D samples."""
import math

import torch
from torch.nn import functional as F

from utils.config import ee_delta_limits
from utils.d1_piper_ik import quat_to_matrix, rotation_vector
from utils.d1_piper_orientation import integrate_rotation_vector
from utils.pose_backoff import select_entry, valid_entries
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
    return _dot(r[..., 1], target[..., 1]).abs().clamp_max(1.).acos()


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


def _free_turn(old, spin, cap):
    """Remove only saturated outward components, then measure the actual clipped increment."""
    saturated = (old.abs() >= 1. - 1.e-6) & (old * spin > 0.)
    free = F.normalize(spin.masked_fill(saturated, 0.), dim=-1)
    delta = (old + cap[:, None] * free).clamp(-1., 1.) - old
    return F.normalize(delta, dim=-1), delta.norm(dim=-1), saturated.any(1)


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


class TurnTiming:
    """Three executed steps of distance and unsigned jaw error for every V4 slot."""

    def __init__(self, bank):
        self.history = bank.new_zeros((3, 2, *bank.shape[:2]))
        self.filled = torch.zeros(len(bank), dtype=torch.long, device=bank.device)
        self.index = 0

    def reset(self, ids):
        # Other environments may be in the middle of their approach.
        self.filled[ids] = 0

    def measure(self, distance, jaw, tolerance):
        """Per-candidate missing radians per decision, measured in the object frame."""
        span = len(self.history)
        slot = self.history[self.index]
        prev_d, prev_jaw = slot.unbind()
        # (theta - tolerance) / (d / v), without an infinite ETA at zero speed.
        closing = (prev_d - distance).clamp_min(0.) / span
        turning = (prev_jaw - jaw).clamp_min(0.) / span
        required = (jaw - tolerance).clamp_min(0.) * closing / distance.clamp_min(.001)
        ready = self.filled >= span
        prev_d.copy_(distance)
        prev_jaw.copy_(jaw)
        self.filled.add_(1).clamp_max_(span)
        self.index = (self.index + 1) % span
        return required - turning, ready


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
        self.timing = cfg.get('guidanceTiming', 'off')
        if self.timing != 'off' and not (
                self.timing in ('adaptive', 'selected', 'always') and self.version == 'v2'
                and self.mode in ('four', 'rotation', 'geometry')
                and cfg.get('rayApproach') and cfg.get('rayVersion') == 'v2'):
            raise ValueError('guidanceTiming requires Four V2 wrist guidance with Ray V2')
        self.turn_history = TurnTiming(candidates) if self.timing in ('adaptive', 'selected') else None
        self.free_axes = cfg.get('guidanceFreeAxes', False)
        if self.free_axes and not self.jaw_guidance:
            raise ValueError('guidanceFreeAxes requires Four V3')
        self.command_guidance = self.version == 'v2' or self.jaw_guidance
        self.label_width = LABEL_WIDTH_V2 if self.command_guidance else LABEL_WIDTH
        self.goal_bounds = None
        self.budgets = {}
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
        if self.version == 'v2':
            # Identical crossing metrics for the original and timed V2 controls.
            self.radii = ('60', '40', '20')
            self.had_turn = torch.zeros_like(self.stopped)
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
        if self.version == 'v2':
            self.had_turn[ids] = False
        if self.turn_history is not None:
            self.turn_history.reset(ids)
        if self.jaw_guidance:
            self.yaw_ready[ids] = False
            self.check_turn[ids] = False

    def restore(self, scale):
        if self.timing != 'off':
            self.reset(slice(None))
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
            if self.version == 'v2':
                result[f'Guidance/rotation labels/{obj}'] = d['rotation']
            if self.timing != 'off':
                for key in ('reopened', 'tested', 'positive', 'full weight'):
                    result[f'GuidanceTiming/{key}/{obj}'] = d[key]
                if d['tested']:
                    result[f'GuidanceTiming/acceptance/{obj}'] = d['positive'] / d['tested']
                if self.turn_history is not None:
                    result[f'GuidanceTiming/ready/{obj}'] = d['ready']
                    result[f'GuidanceTiming/late/{obj}'] = d['late']
                    if d['late']:
                        result[f'GuidanceTiming/shortfall deg per step/{obj}'] = d['shortfall'] / d['late']
            if self.jaw_guidance:
                for key in ('jaw needed', 'jaw feasible', 'jaw eligible', 'rotation labels',
                            'continued turns', 'yaw forecasts'):
                    result[f'Guidance/{key}/{obj}'] = d[key]
                if d['jaw eligible']:
                    result[f'Guidance/rotation label rate/{obj}'] = d['rotation labels'] / d['jaw eligible']
                for key in ('jaw saturated', 'jaw freed', 'freed feasible', 'freed labels',
                            'jaw tested', 'jaw improved', 'jaw improved 0.1deg', 'jaw duration conflict'):
                    if key in d:
                        result[f'Guidance/{key}/{obj}'] = d[key]
                if 'jaw saturated' in d:
                    result[f'Guidance/jaw label coverage/{obj}'] = d['rotation labels'] / max(d['jaw needed'], 1)
                    if d['jaw saturated']:
                        result[f'Guidance/saturated label coverage/{obj}'] = d['freed labels'] / d['jaw saturated']
                if d.get('jaw tested'):
                    result[f'Guidance/jaw improvement rate/{obj}'] = d['jaw improved'] / d['jaw tested']
                if d.get('jaw improved'):
                    result[f'Guidance/predicted jaw gain deg/{obj}'] = d['jaw gain'] / d['jaw improved']
                if d['yaw forecasts']:
                    result[f'Guidance/base yaw MAE deg/{obj}'] = d['yaw absolute error'] / d['yaw forecasts']
            for radius in self.radii:
                count = d[radius]
                result[f'Guidance/crossings {radius}cm/{obj}'] = count
                if count:
                    for key in ('approach', 'wrist', 'jaw'):
                        result[f'Guidance/{key} error {radius}cm deg/{obj}'] = d[radius + key] / count
                    result[f'Guidance/both below 15deg {radius}cm/{obj}'] = d[radius + 'ok'] / count
                    if self.version == 'v2':
                        result[f'Guidance/turn before {radius}cm/{obj}'] = d[radius + 'turn'] / count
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
        return self._weights(ids, scores, weight)

    def _weights(self, ids, scores, weight):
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
            buf = weight.new_zeros(len(weight))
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

    def _late_turn(self, env, p, r, world_obj, window, rot_step):
        """Determine urgency only. Ray's selected full pose still defines the turn."""
        if self.timing == 'always':
            return window
        # Update even outside the window and during discriminator warm-up.
        distance = (self.bank[..., :3, 3] - p[:, None]).norm(dim=-1)
        jaw = _jaw_angle(r[:, None], self.bank[..., :3, :3])
        missing, ready = self.turn_history.measure(distance, jaw, self.threshold)
        height = env._cube_root_states[:, 2] - env.table_heights.reshape(-1)
        valid = valid_entries(self.entries, self.valid, world_obj, height)
        shortfall = missing.masked_fill(~valid, torch.inf)
        if self.timing == 'selected':
            shortfall = shortfall[self.rows, self.choice.clamp_min(0)]
        else:
            # A single timely alternative is enough to leave Four2 unchanged.
            shortfall = shortfall.amin(1)
        ready &= window & shortfall.isfinite()
        late = ready & (shortfall > self.cfg['guidanceMargin'] * rot_step)
        self._record('ready', ready)
        self._record('late', late)
        self._record('shortfall', shortfall.masked_fill(~late, 0.).rad2deg())
        return late

    def _command_probes(self, env, old, pos_step, rot_step, base_obj, up, actual,
                        offset, target, error, wrist_frame=None, anchor=None, timing=None):
        """Integrate four arm goals from the same pre-action state. No simulation writes."""
        if self.goal_bounds is None:
            low, high = env.cfg['env'].get('eeGoalZRange', (-.6, .6))
            self.goal_bounds = old.new_tensor([[0., -.7, low], [.7, .7, high]])
        low, high = self.goal_bounds.unbind()
        obj_base = base_obj.transpose(1, 2)
        origin, goal_rot = ((env.curr_ee_goal_cart, env.curr_ee_goal_orn_quat)
                            if anchor is None else anchor[1:])
        raw_goal = origin + pos_step * old[:, 0]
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
        reopened = None
        if timing is not None:
            late, settled_turn = timing
            # Never enlarge an already available partial correction. Reopen
            # only the options removed by the two V2 progress checks.
            reopened = late & (settled_turn | (progress[:, 1] >= cap * rot_step))
            turn = torch.where(reopened, torch.full_like(turn, cap), turn)
        # If a component of the uncorrected goal was already clipped, a
        # command increment on it could silently tilt a horizontal correction.
        clipped = ((raw_goal != goal) & (side.abs() > 1.e-7)).any(1)
        room = _room(goal, side, low, high) / pos_step
        shift = torch.minimum(shift, room).masked_fill(clipped, 0.)
        margin = torch.minimum(torch.stack((shift, turn), 1), _room(old, axes, -1., 1.))
        if self.free_axes:
            axes[:, 1], margin[:, 1], self.saturated = _free_turn(old[:, 1], spin, turn)
        elif anchor is not None:
            self.saturated = ((old[:, 1].abs() >= 1. - 1.e-6) & (old[:, 1] * spin > 0.)).any(1)
        vertical = math.sin(math.radians(1.))
        horizontal = ((tangent.norm(dim=1) > vertical)
                      & (torch.cross(up, outward, dim=-1).norm(dim=1) > vertical))
        if anchor is not None:
            # The ideal direction is only a proposal. Test both errors on the
            # actual coupled FK results, including the unchanged actor action.
            valid = margin > 1.e-6
            valid[:, 0] &= horizontal
            return axes, margin, valid
        delta = margin[:, :, None] * axes
        corrected = (raw_goal + pos_step * delta[:, 0]).clamp(low, high)
        v = F.normalize(rel + _apply(obj_base, corrected - goal), dim=-1)
        rp = wrist_obj @ quat_to_matrix(integrate_rotation_vector(
            goal_rot, rot_step * (old[:, 1] + delta[:, 1])))

        # No lateral label for an undefined azimuth, or for a correction
        # that fails to improve its own error relative to the old command.
        valid = (baseline >= self.threshold) & (baseline < math.pi - 1.e-5) & (margin > 1.e-6)
        valid[:, 0] &= horizontal & (_angle(v, z) < baseline[:, 0] - 1.e-6)
        if self.jaw_guidance:
            valid[:, 1] &= _jaw_angle(rp, target) < angle - 1.e-6
        else:
            valid[:, 1] &= (rotation_vector(target @ rp.transpose(1, 2)).norm(dim=-1) < baseline[:, 1] - 1.e-6)
            valid[:, 1] &= (_dot(rp[:, :, 1], target[:, :, 1]).abs()
                            >= _dot(r[:, :, 1], target[:, :, 1]).abs() - 1.e-5)
        return u, v, r, rp, axes, margin, valid, reopened

    def _executed_probes(self, env, ctrl, anchor, old, delta, window, options,
                         actual, offset, g, target, base_obj, frame, pos_step, rot_step):
        """Pack distinct actions, solve IK once, then run all possible step lengths together.

        Rows of the outputs are hold, shift, turn, both. The second dimension
        indexes environments, the third indexes possible control durations.
        """
        freq = env.control_freq_low_init
        periods = (freq - 1, freq) if env.rand_control else (freq,)
        n = len(periods)
        shape = (4, len(old), n)
        poses = old.new_zeros((*shape, 9))
        errors = old.new_zeros((*shape, 2))
        distances = old.new_zeros(shape)
        shift, turn = options.unbind(1)
        packed = torch.stack((window, window & shift, window & turn, window & shift & turn))
        kind, ids = packed.nonzero(as_tuple=True)
        if not len(ids):
            return poses, errors, distances
        previous, origin, quat = (x[ids] for x in anchor)
        add = torch.stack((kind & 1, kind >> 1), 1)
        command = (old[ids] + add[:, :, None] * delta[ids]).clamp(-1., 1.)
        low, high = self.goal_bounds.unbind()
        position = (origin + pos_step * command[:, 0]).clamp(low, high)
        rotation = integrate_rotation_vector(quat, rot_step * command[:, 1])
        ik = env._piper_ik
        raw = ik.solve(position, rotation, previous)
        speed = env.cfg['env'].get('armMaxJointTargetVelocity', 1.)
        key = (periods, env.dt, speed)
        if key not in self.budgets:
            self.budgets[key] = old.new_tensor([steps * env.dt * speed for steps in periods])
        budget = self.budgets[key].expand(len(ids), n).reshape(-1)
        expand = lambda x: x[:, None, :].expand(-1, n, -1).reshape(-1, x.shape[1])
        joints = ik.step_from_ik(expand(position), expand(rotation), expand(previous),
                                 budget, ctrl, expand(raw))
        pos, rot = ik.forward(joints)
        # Preserve the original horizontal reference frame and forecasted
        # chassis yaw, but now each option affects both the TCP and the wrist.
        rel = offset[ids, None, :] + (pos.reshape(-1, n, 3) - actual[ids, None, :]) @ base_obj[ids]
        ray = F.normalize(rel, dim=-1)
        point = g[ids, None, :] + self.radius * ray
        wrist = frame[ids].transpose(-1, -2)[:, None] @ rot.reshape(-1, n, 3, 3)
        poses[kind, ids] = pose_vector(point, wrist)
        axis = target[ids]
        approach = _angle(ray, -axis[:, None, :, 2])
        jaw = _dot(wrist[..., 1], axis[:, None, :, 1]).abs().clamp_max(1.).acos()
        errors[kind, ids] = torch.stack((approach, jaw), -1)
        d = (self.bank[ids, None, :, :3, 3] - point[:, :, None, :]).square().sum(-1).amin(-1).sqrt()
        distances[kind, ids] = (d * 1.e6).round() / 1.e6
        return poses, errors, distances

    def _execution_labels(self, prior, poses, errors, distances, window, options, requested):
        """Check improvements under *both* budgets before averaging D scores."""
        baseline = errors[0].mean(1)
        need = baseline > self.threshold + 1.e-6
        need[:, 0] &= requested[:, 0] & (baseline[:, 0] < math.pi - 1.e-5)
        tested = options & need & window[:, None]
        gain = errors[0] - torch.stack((errors[1, ..., 0], errors[2, ..., 1]), -1)
        better = gain > 1.e-6
        passed = tested & better.all(1)
        self._record('jaw tested', tested[:, 1])
        self._record('jaw improved', passed[:, 1])
        self._record('jaw duration conflict', tested[:, 1] & better[..., 1].any(1) & ~passed[:, 1])
        deg = gain[..., 1].mean(1).rad2deg().masked_fill(~passed[:, 1], 0.)
        self._record('jaw improved 0.1deg', deg >= .1)
        self._record('jaw gain', deg)

        # Compare like-for-like distance bins, including coupled changes in
        # position when only the rotation command was changed.
        bins = distance_bin(distances)
        matched = (bins == bins[0, :, :1]).all(-1)
        use = passed & matched[1:3].T & matched[0, :, None]
        # Never let a high joint score endorse an unexecutable pair. Both
        # corrections must still help relative to their respective alternatives.
        pair = (use.all(1) & matched[3] & (errors[3] < errors[0] - 1.e-6).all(-1).all(-1)
                & (errors[3, ..., 0] < errors[2, ..., 0] - 1.e-6).all(1)
                & (errors[3, ..., 1] < errors[1, ..., 1] - 1.e-6).all(1))
        eligible = use.any(1) & prior.pool.allowed(prior.obj_ids, distances[0, :, 0])
        w = poses.new_zeros(use.shape)
        if self.mode == 'geometry':
            w = (eligible[:, None] & use & (~use.all(1) | pair)[:, None]).float()
        else:
            ids = eligible.nonzero().flatten()
            if len(ids):
                # Keep the D input unchanged. Average the two raw scores per
                # option *before* computing marginal support, never afterwards.
                active = torch.stack((eligible, use[:, 0], use[:, 1], pair))[:, ids]
                kind, row = active.nonzero(as_tuple=True)
                batch = poses[kind, ids[row]]
                obj = prior.obj_ids[ids[row], None].expand(batch.shape[:-1])
                values = prior.discriminator(prior.features, obj.reshape(-1), batch.reshape(-1, 9))
                scores = poses.new_full(active.shape, -torch.inf)
                scores[kind, row] = values.reshape(batch.shape[:-1]).mean(-1).to(scores.dtype)
                w = self._weights(ids, scores.T, w)
        return w, use, eligible, baseline[:, 1]

    @torch.no_grad()
    def collect(self, env, prior, mean):
        """Pre-action world measurements -> detached PPO labels in the arm-base frame."""
        cfg = self.cfg
        ctrl = env.cfg['env'].get('armStepControl', 'legacy')
        execution = ctrl != 'legacy'
        if execution and not self.jaw_guidance:
            raise ValueError('armStepControl supervision requires Four V3')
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
            if self.version == 'v2':
                self._record(cm + 'turn', hit & self.had_turn)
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
                if execution:
                    anchor = env.arm_step_anchor()
                    axes, margins, valid = self._command_probes(*args, wrist_frame=frame, anchor=anchor)
                    use[:, 1] = True  # The executed baseline determines whether a turn is needed.
                else:
                    u0, u1, r0, rp, axes, margins, valid, _ = self._command_probes(*args, wrist_frame=frame)
                    predicted_jaw = _jaw_angle(r0, target)
                    use[:, 1] = predicted_jaw > self.threshold + 1.e-6
                angular_progress = settled[:, 1].clone()
                if self.version != 'v3_gated':
                    settled[:, 1] = False
            else:
                timing = None
                if self.timing != 'off':
                    late = self._late_turn(env, p, r, world_obj, window, rot_step)
                    timing = (late & same & use[:, 1], settled[:, 1])
                u0, u1, r0, rp, axes, margins, valid, reopened = self._command_probes(*args, timing=timing)
                if reopened is not None:
                    settled[:, 1] &= ~reopened
            if not execution:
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
        origin, quat = anchor[1:] if execution else (env.curr_ee_goal_cart, env.curr_ee_goal_orn_quat)
        ahead = origin - actual
        lead = rotation_vector(quat_to_matrix(quat) @ (base_obj @ r).transpose(1, 2))
        blocked |= torch.stack((_dot(ahead, axes[:, 0]) > pos_step, _dot(lead, axes[:, 1]) > rot_step), 1)
        joints = env._dof_pos[:, env.arm_ids]
        slack = torch.minimum(joints - env.dof_limits_lower[env.arm_ids],
                              env.dof_limits_upper[env.arm_ids] - joints)
        near = slack.amin(1) < math.radians(env.cfg['reward'].get('armLimitStartDeg', 10.))
        blocked |= settled | near[:, None]
        if execution:
            poses, errors, distances = self._executed_probes(
                env, ctrl, anchor, old, delta, window, use & ~blocked, actual, p - g, g,
                target, base_obj, frame, pos_step, rot_step)
            w, feasible, eligible, predicted_jaw = self._execution_labels(
                prior, poses, errors, distances, window, use & ~blocked, use)
            use[:, 1] &= predicted_jaw > self.threshold + 1.e-6
            self._record('blocked', window & (use & ~feasible).any(1))
            use = feasible
        else:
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
        if self.version == 'v2':
            self.had_turn.logical_or_(w[:, 1] > 0.)
            if self.timing != 'off':
                tested = reopened & eligible & use[:, 1]
                self._record('reopened', reopened)
                self._record('tested', tested)
                self._record('positive', tested & (w[:, 1] > 0.))
                self._record('full weight', tested & (w[:, 1] >= 1.))
        if self.jaw_guidance:
            needed = window & (predicted_jaw > self.threshold + 1.e-6)
            self._record('jaw needed', needed)
            progress_gate = angular_progress | (jaw - predicted_jaw >= cfg['guidanceMargin'] * rot_step)
            if execution or self.free_axes:
                saturated = needed & self.saturated
                self._record('jaw saturated', saturated)
                freed = saturated & (margins[:, 1] > 1.e-6) & self.free_axes
                self._record('jaw freed', freed)
                self._record('freed feasible', freed & use[:, 1])
                self._record('freed labels', freed & (w[:, 1] > 0.))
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
