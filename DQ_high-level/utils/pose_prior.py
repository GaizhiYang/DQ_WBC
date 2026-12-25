"""Training-only grasp priors for measured TCP poses in the object frame.

The geometric priors score the candidate bank directly. For learned priors,
a reference and a policy sample always come from the same object. Source labels
(+1, -1) carry no success or feasibility information. Only the discriminator
sees these labels. The actor receives its original observations and PPO loss.
"""
from collections import deque
import math

import torch
from torch import nn
from torch.nn import functional as F

from utils.config import POSE_AXIS_MODES
from utils.d1_piper_ik import quat_to_matrix


def object_tcp_pose(obj, ee_pos, ee_quat):
    """World xyz+xyzw -> object-frame xyz (metres) and TCP rotation matrix."""
    inv = quat_to_matrix(obj[:, 3:7]).transpose(1, 2)
    pos = (inv @ (ee_pos - obj[:, :3]).unsqueeze(-1)).squeeze(-1)
    return pos, inv @ quat_to_matrix(ee_quat)


def pose_vector(pos, rot):
    # Decimetres have a similar scale to the unit axes. Same 6D column order as ESRA.
    return torch.cat((pos * 10., rot[..., 0], rot[..., 1]), dim=-1)


def style_reward(score, mapping='amp'):
    """Map raw discriminator scores to [0, 1] before distance, weight and episode cap."""
    if mapping == 'amp':
        return (1. - .25 * (score - 1.).square()).clamp_min(0.)
    if mapping == 'sigmoid':
        # D=0 gives 0.2, or 0.1 per step at the default full-distance weight.
        return torch.sigmoid(10. * score - math.log(4.))
    raise ValueError(f'Unknown pose reward mapping: {mapping!r}')


def geometry_reward(offset_sq, rot, candidates):
    """Match a single TCP by position, closing Y and approach Z axes, with L = 5 cm."""
    axes = rot[:, None, :, 1:3] - candidates[..., :3, 1:3]
    scaled_sq = offset_sq / .05**2 + .5 * axes.square().sum((-2, -1))
    return torch.exp(-.5 * scaled_sq.amin(dim=1))


def axis_match(pos, rot, candidates, length=.20, sigma=.05, mode='axis'):
    """Return [batch, candidate] support and unsigned closing-axis cosine.

    TCP +Z points into the grasp. The segment extends backwards from its center.
    Support depends only on the approach path and direction, so it can also
    select a reference for measuring jaw error without using the error itself.
    """
    z = candidates[..., :3, 2]
    approach = (rot[:, None, :, 2] * z).sum(-1).clamp(0., 1.)
    closing = (rot[:, None, :, 1] * candidates[..., :3, 1]).sum(-1).abs().clamp_max(1.)
    if mode == 'axis_no_lateral':
        return approach.square(), closing

    offset = candidates[..., :3, 3] - pos[:, None]
    if mode != 'axis_endpoint':
        depth = (offset * z).sum(-1).clamp(0., length)
        offset = offset - depth[..., None] * z
    support = torch.exp(-.5 * offset.square().sum(-1) / sigma**2)
    if mode != 'axis_no_approach':
        support = support * approach.square()
    return support, closing


def axis_reward(pos, rot, candidates, length=.20, sigma=.05, mode='axis'):
    """Score the best single grasp, allowing a swap of the two fingers."""
    support, closing = axis_match(pos, rot, candidates, length, sigma, mode)
    if mode != 'axis_no_closing':
        support = support * closing.square()
    return support.amax(dim=1)


class PoseDiscriminator(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.pose_width = 3 if mode == 'position' else 9
        self.shape = None if mode == 'unconditional' else nn.Sequential(nn.Linear(1024, 64), nn.ReLU())
        self.pose = nn.Sequential(nn.Linear(self.pose_width, 64), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(64 if self.shape is None else 128, 128), nn.ReLU(),
                                   nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, features, obj_ids, pose):
        encoded = self.pose(pose[..., :self.pose_width])
        if self.shape is not None:
            # Encode the small feature table only once per forward.
            encoded = torch.cat((self.shape(features)[obj_ids], encoded), dim=-1)
        return self.score(encoded).squeeze(-1)


class PosePrior:
    """Fixed geometry or a discriminator held constant for each PPO rollout."""

    def __init__(self, settings, features, candidates):
        self.cfg = settings
        self.mapping = settings.get('mapping', 'amp')
        self.reward_mode = settings.get('rewardMode', 'absolute')
        self.candidates = candidates.float()  # [env,30,4,4], V4 already in TCP axes
        device = candidates.device
        n = len(candidates)
        self.paid = torch.zeros(n, device=device)
        self.stopped = torch.zeros(n, device=device, dtype=torch.bool)
        if self.reward_mode == 'rotation_delta':
            if settings['mode'] not in ('full', 'unconditional'):
                raise ValueError('rotation_delta needs a discriminator with rotation inputs')
            self.previous_rotation = self.candidates.new_zeros((n, 3, 3))
            self.has_previous = torch.zeros_like(self.stopped)
        self.discriminator = None
        self.updates = 0
        if settings['mode'] == 'geometry' or settings['mode'] in POSE_AXIS_MODES:
            return

        # The object loader assigns env i to row i % n_objects (also for subsets).
        self.obj_ids = torch.arange(n, device=device) % len(features)
        self.features = F.layer_norm(features.float(), (1024,))
        # Never advance the random streams used for the actor, policy noise or scene resets.
        with torch.random.fork_rng(devices=[]):
            self.discriminator = PoseDiscriminator(settings['mode']).to(device)
        self.generator = torch.Generator(device=device).manual_seed(torch.initial_seed())
        self.optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=settings['learningRate'])
        self.samples = deque(maxlen=24)  # resized to the agent's rollout length on attachment

    def attach(self, rollouts):
        self.samples = deque(maxlen=rollouts)

    def reset(self, ids):
        self.paid[ids] = 0.
        self.stopped[ids] = False
        if self.reward_mode == 'rotation_delta':
            self.has_previous[ids] = False

    def _discriminator_score(self, ids, pos, rot):
        pose = pose_vector(pos, rot)
        # Only executed poses are negatives. Keep the counterfactual out of training.
        self.samples.append((ids, pose))
        if not self.updates:
            return pos.new_zeros(len(ids))
        objects = self.obj_ids[ids]
        if self.reward_mode == 'absolute':
            return style_reward(self.discriminator(self.features, objects, pose), self.mapping)

        # Same object, current TCP position and discriminator weights for both scores.
        # A stored score would mix in translation and updates between PPO rollouts.
        unchanged = pose_vector(pos, self.previous_rotation[ids])
        scores = self.discriminator(self.features, objects.repeat(2), torch.cat((pose, unchanged)))
        actual, baseline = style_reward(scores, self.mapping).chunk(2)
        return torch.where(self.has_previous[ids], actual - baseline, 0.)

    @torch.no_grad()
    def step(self, obj, ee_pos, ee_quat, pinched, done, diagnostics):
        """Called after physics and grip detection, before resets. Return weighted reward."""
        self.stopped.logical_or_(pinched)
        p, r = object_tcp_pose(obj, ee_pos, ee_quat)
        offset_sq = (self.candidates[:, :, :3, 3] - p[:, None]).square().sum(-1)
        distance = offset_sq.amin(1).sqrt()
        outer, inner = self.cfg['startDistance'], self.cfg['fullDistance']
        near = (distance < outer) & ~self.stopped & ~done.bool()
        gate = ((outer - distance) / (outer - inner)).clamp(0., 1.)
        reward = torch.zeros_like(distance)
        ids = near.nonzero(as_tuple=True)[0]
        if ids.numel():
            if self.cfg['mode'] in POSE_AXIS_MODES:
                score = axis_reward(p[ids], r[ids], self.candidates[ids], outer,
                                    self.cfg['axisSigma'], self.cfg['mode'])
            elif self.discriminator is None:
                score = geometry_reward(offset_sq[ids], r[ids], self.candidates[ids])
            else:
                score = self._discriminator_score(ids, p[ids], r[ids])
            reward[ids] = self.cfg['weight'] * gate[ids] * score

        if self.reward_mode == 'rotation_delta':
            # Track every high-level step, including outside the gate and during warm-up.
            self.previous_rotation.copy_(r)
            self.has_previous.copy_(~done.bool())
            limit = self.cfg['stepRewardClip']
            reward.clamp_(-limit, limit)
        cap = self.cfg['episodeCap']
        reward = torch.minimum(reward, (cap - self.paid).clamp_min(0.))
        # Negative deltas are still paid at the cap and never replenish the budget.
        self.paid.add_(reward.clamp_min(0.) if self.reward_mode == 'rotation_delta' else reward)
        diagnostics['Pose prior / near fraction'] = near.float().mean()
        diagnostics['Pose prior / cap fraction'] = (self.paid >= cap).float().mean()
        diagnostics['Pose prior / weighted reward'] = reward.mean()
        return reward

    def _loss(self, env_ids, poses):
        """Paired LSGAN regression with a gradient penalty on the reference pose."""
        choice = torch.randint(self.candidates.size(1), env_ids.shape, device=env_ids.device,
                               generator=self.generator)
        target = self.candidates[env_ids, choice]
        ref = pose_vector(target[:, :3, 3], target[:, :3, :3]).requires_grad_(True)
        obj_ids = self.obj_ids[env_ids]
        # Keep both sources in one forward, under identical object conditioning.
        scores = self.discriminator(self.features, obj_ids.repeat(2), torch.cat((ref, poses)))
        pos, neg = scores.chunk(2)
        penalty = pos.new_zeros(())
        if self.cfg['gradientPenalty']:
            grad = torch.autograd.grad(pos.sum(), ref, create_graph=True)[0]
            penalty = grad.square().sum(-1).mean()
        loss = (pos - 1.).square().mean() + (neg + 1.).square().mean()
        loss = loss + .5 * self.cfg['gradientPenalty'] * penalty
        stats = torch.stack((loss.detach(), pos.detach().mean(), neg.detach().mean(), penalty.detach()))
        return loss, stats

    @torch.no_grad()
    def _rotation_gaps(self):
        """Diagnostic only: keep the center and approach axis, turn the jaws 90 degrees."""
        # Count each object once even when num_envs is not a multiple of the object count.
        bank = self.candidates[:len(self.features)]
        ref = pose_vector(bank[..., :3, 3], bank[..., :3, :3]).flatten(0, 1)
        turned = torch.cat((ref[:, :3], ref[:, 6:], -ref[:, 3:6]), dim=1)
        objects = self.obj_ids[:len(bank)].repeat_interleave(bank.size(1))
        scores = self.discriminator(self.features, objects.repeat(2), torch.cat((ref, turned)))
        original, rotated = scores.chunk(2)
        # Both probes are at a reference center, with the full gate and no episode cap.
        aligned_reward, turned_reward = style_reward(scores, self.mapping).chunk(2)
        gap = aligned_reward - turned_reward
        if self.reward_mode == 'rotation_delta':
            # Hypothetical correction from the turned pose back to the reference.
            limit = self.cfg['stepRewardClip']
            weighted_gap = (self.cfg['weight'] * gap).clamp(-limit, limit).mean()
        else:
            weighted_gap = self.cfg['weight'] * gap.mean()
        return torch.stack(((original - rotated).mean(), weighted_gap))

    def update(self):
        """Consume only the completed rollout's near-object, pre-grip policy samples."""
        if not self.samples:
            return {'samples': 0}
        env_ids, poses = (torch.cat(parts) for parts in zip(*self.samples))
        self.samples.clear()
        count = len(env_ids)
        size = min(self.cfg['batchSize'], count)
        stats = []
        for _ in range(self.cfg['updates']):
            idx = torch.randint(count, (size,), device=env_ids.device, generator=self.generator)
            loss, metrics = self._loss(env_ids[idx], poses[idx])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1., error_if_nonfinite=True)
            self.optimizer.step()
            self.updates += 1
            stats.append(metrics)
        values = torch.cat((torch.stack(stats).mean(0), self._rotation_gaps())).tolist()
        return dict(zip(('loss', 'reference score', 'policy score', 'gradient penalty',
                         'rotation gap 90 deg', 'rotation reward gap 90 deg'), values),
                    samples=count)

    def state_dict(self):
        return {'mode': self.cfg['mode'], 'mapping': self.mapping, 'rewardMode': self.reward_mode,
                'model': self.discriminator.state_dict(),
                'optimizer': self.optimizer.state_dict(), 'updates': self.updates,
                'generator': self.generator.get_state()}

    def load_state_dict(self, state):
        if state['mode'] != self.cfg['mode']:
            raise ValueError('Checkpoint and configured pose prior modes differ')
        # Checkpoints created before the switch always used AMP.
        if state.get('mapping', 'amp') != self.mapping:
            raise ValueError('Checkpoint and configured pose prior mappings differ')
        if state.get('rewardMode', 'absolute') != self.reward_mode:
            raise ValueError('Checkpoint and configured pose prior reward modes differ')
        self.discriminator.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates = int(state['updates'])
        self.generator.set_state(state['generator'].cpu())
        self.samples.clear()
        # Simulator episodes are never restored from a learner checkpoint.
        self.reset(slice(None))
