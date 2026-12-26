"""V4 approach rewards. V1 locks an entry, V2 tracks the best complete grasp."""
import math

import torch
from torch.nn import functional as F

from utils.d1_piper_ik import quat_to_matrix
from utils.pose_backoff import backoff_references, select_entry, valid_entries
from utils.pose_prior import object_tcp_pose


def _ray_geometry(pos, rot, reference, scale):
    """Broadcast over candidates. Behind g, project onto g rather than the extended line."""
    offset = pos - reference[..., :3, 3]
    outward = -reference[..., :3, 2]
    along = (offset * outward).sum(-1)
    lateral = (offset - along.clamp_min(0.)[..., None] * outward).norm(dim=-1)
    trace = (rot * reference[..., :3, :3]).sum((-1, -2))
    wrist = ((trace - 1.) * .5).clamp(-1., 1.).acos()
    distance_sq = offset.square().sum(-1)
    joint = (distance_sq + (scale * wrist).square()).sqrt()
    return joint, lateral, wrist, along, distance_sq


def ray_errors(pos, rot, reference, scale):
    joint, lateral, wrist, along, distance_sq = _ray_geometry(pos, rot, reference, scale)
    angle = (along / distance_sq.sqrt().clamp_min(1.e-8)).clamp(-1., 1.).acos()
    return joint, lateral, wrist, angle, along


def ray_v2_error(joint, lateral, distance_sq, beta):
    """Metres. Bound the directional cost by beta times the 10 cm reference length."""
    length = .10
    return joint + beta * length * lateral.square() / (distance_sq + length ** 2)


class RayApproach:
    """Record progress from reset until the first bilateral grasp or termination."""

    def __init__(self, candidates, position_limit, rotation_limit, *, settings, names,
                 support=None, shape_bank=None):
        self.bank = candidates.float()
        self.scale = position_limit / rotation_limit
        self.beta = settings['rayBeta']
        self.v2 = settings.get('rayVersion', 'v1') == 'v2'
        self.names = tuple(names)
        if support is None:
            # Reward-only controls need the same fixture screening, without D.
            _, _, support = backoff_references(shape_bank, names, self.bank, return_support=True)
        n, k = self.bank.shape[:2]
        backoff = settings['guidanceBackoff']
        self.rows = torch.arange(n, device=self.bank.device)
        self.valid = support[math.ceil(100 * backoff - 1.e-6)][self.rows % len(names)]
        self.entries = self.bank[..., :3, 3] - backoff * self.bank[..., :3, 2]
        self.choice = torch.full_like(self.rows, -1)
        # Only legacy guidance needs a second, locked reference. Four V2
        # consumes reward_choice directly, so skip that extra bank search.
        self.separate_guide = (self.v2 and settings.get('guidance', 'off') != 'off'
                               and settings.get('guidanceVersion', 'v1') == 'v1')
        self.reward_choice = torch.full_like(self.choice, -1) if self.separate_guide else self.choice
        self.stopped = torch.zeros_like(self.rows, dtype=torch.bool)
        # V1 has a separate record per entry. V2 has one record per episode.
        self.best = self.bank.new_full((n,) if self.v2 else (n, k), torch.inf)
        self.previous = self.bank.new_zeros((n, 3))
        self.crossed = torch.zeros(n, 2, dtype=torch.bool, device=self.bank.device)
        if self.v2:
            self.before20 = torch.zeros_like(self.stopped)
        self.totals = {}

    def _select(self, ids, obj, pos, rot, table_heights):
        height = obj[ids, 2] - table_heights.reshape(-1)[ids]
        return select_entry(self.bank[ids], self.entries[ids], self.valid[ids], self.choice[ids],
                            pos, rot, quat_to_matrix(obj[ids, 3:7]), height, self.scale)

    def _measure(self, rows, choice, pos, rot):
        ref = self.bank[rows, choice.clamp_min(0)]
        joint, lateral, wrist, angle, along = ray_errors(pos, rot, ref, self.scale)
        return joint + self.beta * lateral, torch.stack((lateral, wrist, angle), -1), along

    def _measure_v2(self, ids, obj, pos, rot, table_heights):
        bank = self.bank[ids]
        height = obj[ids, 2] - table_heights.reshape(-1)[ids]
        valid = valid_entries(self.entries[ids], self.valid[ids], quat_to_matrix(obj[ids, 3:7]), height)
        joint, lateral, wrist, along, distance_sq = _ray_geometry(pos[:, None], rot[:, None], bank, self.scale)
        costs = ray_v2_error(joint, lateral, distance_sq, self.beta)
        error, slot = costs.masked_fill(~valid, torch.inf).min(1)
        choice = slot.masked_fill(~error.isfinite(), -1)
        rows = self.rows[:len(slot)]  # indices inside this possibly partial reset
        along = along[rows, slot]
        distance = distance_sq[rows, slot].sqrt()
        angle = (along / distance.clamp_min(1.e-8)).clamp(-1., 1.).acos()
        current = torch.stack((lateral[rows, slot], wrist[rows, slot], angle), -1)
        return choice, error, current, along, distance_sq.amin(1)

    @torch.no_grad()
    def reset(self, ids, obj, ee_pos, ee_quat, *, table_heights):
        self.choice[ids] = -1
        self.stopped[ids] = False
        self.crossed[ids] = False
        self.best[ids] = torch.inf
        pos, rot = object_tcp_pose(obj[ids], ee_pos[ids], ee_quat[ids])
        if self.v2:
            choice, error, previous, _, nearest = self._measure_v2(ids, obj, pos, rot, table_heights)
            self.reward_choice[ids] = choice
            self.best[ids] = error
            self.before20[ids] = nearest > .20 ** 2
            self.previous[ids] = previous
            if self.separate_guide:
                self.choice[ids], _ = self._select(ids, obj, pos, rot, table_heights)
            return
        choice, _ = self._select(ids, obj, pos, rot, table_heights)
        self.choice[ids] = choice
        error, previous, _ = self._measure(self.rows[ids], choice, pos, rot)
        self.previous[ids] = previous
        self.best[self.rows[ids], choice.clamp_min(0)] = error.masked_fill(choice < 0, torch.inf)

    @torch.no_grad()
    def step(self, obj, ee_pos, ee_quat, pinched, done, *, table_heights):
        self.stopped.logical_or_(pinched | done.bool())
        pos, rot = object_tcp_pose(obj, ee_pos, ee_quat)
        if self.v2:
            return self._step_v2(obj, pos, rot, table_heights)
        choice, keep = self._select(slice(None), obj, pos, rot, table_heights)
        error, current, along = self._measure(self.rows, choice, pos, rot)
        slot = choice.clamp_min(0)
        record = self.best[self.rows, slot]
        # No payout on a change of reference, a missing reference, or a reset.
        # The new reference starts at the measured pose, never at the old cost.
        active = keep & ~self.stopped
        progress = (record - error).clamp_min(0.).masked_fill(~active, 0.)
        reward = (10. * progress).tanh()
        self.best[self.rows, slot] = torch.where(
            (choice >= 0) & ~self.stopped, torch.minimum(record, error), record)
        self._observe(pos, current, along, active, reward, choice)
        self.choice.copy_(choice)
        self.previous.copy_(current)
        return reward  # the environment multiplies by approaching exactly once

    def _step_v2(self, obj, pos, rot, table_heights):
        choice, error, current, along, nearest = self._measure_v2(
            slice(None), obj, pos, rot, table_heights)
        valid = (choice >= 0) & ~self.stopped
        # Switching between valid candidates pays only global progress. After
        # a gap, absorb any new record without paying for the unobserved motion.
        active = valid & (self.reward_choice >= 0)
        # The task multiplies by reward.scales.approaching. At the standard
        # weight of 0.5 this gives S(E) = 4 / (0.40 + E), exactly once.
        gain = 8. / (.40 + error) - 8. / (.40 + self.best)
        reward = gain.clamp_min_(0.).masked_fill_(~active, 0.)
        self.best.copy_(torch.where(valid, torch.minimum(self.best, error), self.best))
        self._observe(pos, current, along, active, reward, choice, nearest=nearest)
        self.reward_choice.copy_(choice)
        self.previous.copy_(current)
        if self.separate_guide:
            locked, _ = self._select(slice(None), obj, pos, rot, table_heights)
            self.choice.copy_(locked)
        return reward

    def _add(self, name, values):
        if name not in self.totals:
            self.totals[name] = self.bank.new_zeros(len(self.bank))
        self.totals[name].add_(values)

    def _observe(self, pos, current, along, active, reward, choice, *, nearest=None):
        # Angle and wrist changes are measured against one reference on both frames.
        lateral, wrist, angle = current.unbind(1)
        delta = current - self.previous
        changed = self.reward_choice != choice
        same = active & ~changed
        worse = same & (delta[:, 1:] >= math.radians(1.)).all(1)
        self._add('frames', ~self.stopped)
        self._add('active', active)
        self._add('switch', ~self.stopped & changed)
        self._add('behind', active & (along < 0.))
        self._add('improved', same & (delta[:, 0] < -1.e-6))
        self._add('paid', reward > 0.)
        self._add('reward', reward)
        self._add('worse', reward * worse)
        # Radii are observation points only. They never change the score or reference.
        if nearest is None:
            nearest = (pos[:, None] - self.bank[..., :3, 3]).square().sum(-1).amin(1)
        if self.v2:
            self._add('same', same)
            self._add('switch_reward', reward * changed)
            # Count a physical crossing even if no reference is valid at that instant.
            self.before20.logical_and_(nearest > .20 ** 2)
            self._add('before20', reward * self.before20)
        for i, cm in enumerate((40, 20)):
            hit = (nearest <= (cm * .01)**2) & ~self.crossed[:, i] & ~self.stopped & (choice >= 0)
            self.crossed[:, i].logical_or_(hit)
            self._add(f'n{cm}', hit)
            self._add(f'd{cm}', lateral.masked_fill(~hit, 0.))
            self._add(f'a{cm}', angle.masked_fill(~hit, 0.))
            self._add(f'w{cm}', wrist.masked_fill(~hit, 0.))

    def metrics(self):
        """One device transfer per log interval. Pool counts before forming ratios."""
        if not self.totals:
            return {}
        keys = tuple(self.totals)
        data = torch.stack(list(self.totals.values()), 1)
        self.totals.clear()
        n = len(self.names)
        data = F.pad(data, (0, 0, 0, -len(data) % n)).view(-1, n, len(keys)).sum(0)
        rows = torch.cat((data.sum(0, keepdim=True), data)).cpu().tolist()
        out = {}
        for name, row in zip(('all', *self.names), rows):
            d = dict(zip(keys, row))
            if name == 'all':
                frames, active = max(1., d['frames']), max(1., d['active'])
                out['Ray / active fraction'] = d['active'] / frames
                out['Ray / reference change fraction'] = d['switch'] / frames
                out['Ray / wrong side fraction'] = d['behind'] / active
                out['Ray / improving fraction'] = d['improved'] / max(1., d.get('same', active))
                out['Ray / paid fraction'] = d['paid'] / active
            if d['reward']:
                out[f'Ray/reward share both worse/{name}'] = d['worse'] / d['reward']
                if self.v2:
                    out[f'Ray/reward share before 20cm/{name}'] = d['before20'] / d['reward']
                    out[f'Ray/reward share on switch/{name}'] = d['switch_reward'] / d['reward']
            for cm in (40, 20):
                count = d[f'n{cm}']
                out[f'Ray/crossings {cm}cm/{name}'] = count
                if count:
                    out[f'Ray/lateral error {cm}cm (cm)/{name}'] = 100. * d[f'd{cm}'] / count
                    out[f'Ray/approach error {cm}cm (deg)/{name}'] = math.degrees(d[f'a{cm}'] / count)
                    out[f'Ray/wrist error {cm}cm (deg)/{name}'] = math.degrees(d[f'w{cm}'] / count)
        return out
