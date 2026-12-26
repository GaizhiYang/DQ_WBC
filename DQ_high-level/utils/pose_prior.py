"""Training-only grasp priors for measured TCP poses in the object frame.

The geometric priors score the candidate bank directly. Learned priors match
objects across sources. Stepwise additionally matches distance and uses the
eventual grip outcome to construct references. The actor receives its original
observations and PPO loss.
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


def joint_pose_error(pos, rot, candidates, metres_per_rad):
    """Minimum joint error over whole TCP poses. Never mix two candidates."""
    offset_sq = (candidates[..., :3, 3] - pos[:, None]).square().sum(-1)
    trace = (rot[:, None] * candidates[..., :3, :3]).sum((-1, -2))
    angle = ((trace - 1.) * .5).clamp(-1., 1.).acos()
    return (offset_sq + (metres_per_rad * angle).square()).amin(1).sqrt()


class JointApproach:
    """One best-so-far distance per environment, in the moving object frame."""

    def __init__(self, candidates, position_limit, rotation_limit):
        self.candidates = candidates.float()
        self.scale = position_limit / rotation_limit
        self.best = self.candidates.new_zeros(len(candidates))
        self.stopped = torch.zeros_like(self.best, dtype=torch.bool)

    @torch.no_grad()
    def reset(self, ids, obj, ee_pos, ee_quat, *, table_heights=None):
        pos, rot = object_tcp_pose(obj[ids], ee_pos[ids], ee_quat[ids])
        self.best[ids] = joint_pose_error(pos, rot, self.candidates[ids], self.scale)
        self.stopped[ids] = False

    @torch.no_grad()
    def step(self, obj, ee_pos, ee_quat, pinched, done, *, table_heights=None):
        self.stopped.logical_or_(pinched)
        pos, rot = object_tcp_pose(obj, ee_pos, ee_quat)
        error = joint_pose_error(pos, rot, self.candidates, self.scale)
        progress = (self.best - error).clamp_min(0.)
        torch.minimum(self.best, error, out=self.best)
        # The task applies reward.scales.approaching exactly once.
        return (10. * progress).tanh().masked_fill_(self.stopped | done.bool(), 0.)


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

    def __init__(self, settings, features, candidates, *, object_names=None, shape_bank=None):
        self.cfg = settings
        self.mapping = settings.get('mapping', 'amp')
        self.reward_mode = settings.get('rewardMode', 'absolute')
        self.guarded = settings.get('guardedStep', False)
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
        self.guidance = None
        self.backoff_support = None
        self.updates = 0
        self.pool = None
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
        if self.reward_mode == 'stepwise':
            from utils.pose_samples import PoseSamples
            if settings['useBackoff']:
                from utils.pose_backoff import backoff_references
                guide = settings.get('guidance', 'off') != 'off'
                ref, groups, *support = backoff_references(
                    shape_bank, object_names, self.candidates,
                    return_support=guide or settings.get('rayApproach', False))
                if support:
                    self.backoff_support = support[0]
                if guide:
                    from utils.pose_guidance import PoseGuidance
                    self.guidance = PoseGuidance(settings, self.candidates, self.obj_ids, support[0], object_names)
            else:
                ref = self.candidates.new_empty((0, 9))
                groups = self.obj_ids.new_empty(0)
            if self.guarded:
                from utils.guarded_pose_samples import GuardedPoseSamples
                self.pool = GuardedPoseSamples(n, len(features), self.generator, ref, groups,
                                               object_names=object_names, settings=settings)
            else:
                self.pool = PoseSamples(n, len(features), self.generator, ref, groups,
                                        object_names=object_names)

    def attach(self, rollouts):
        self.samples = deque(maxlen=rollouts)

    def reset(self, ids):
        self.paid[ids] = 0.
        self.stopped[ids] = False
        if self.reward_mode == 'rotation_delta':
            self.has_previous[ids] = False
        if self.pool is not None:
            self.pool.reset(ids)
        if self.guidance is not None:
            self.guidance.reset(ids)

    def _stepwise_reward(self, raw):
        # For equal source frequencies D=0 carries no evidence in either direction.
        limit = self.cfg['stepRewardClip']
        return ((style_reward(raw, self.mapping) - .2) * self.cfg['weight']).clamp(-limit, limit)

    def _score_and_collect(self, ids, pos, rot, distance, allowed=None):
        pose = pose_vector(pos, rot)
        if self.guarded:
            # Keep gathering policy frames even while scoring is disabled.
            # Missing scores must not dilute the success/failure gap metric.
            if allowed is None:
                allowed = self.pool.allowed(self.obj_ids[ids], distance)
            raw = distance.new_full(distance.shape, float('nan'))
            reward = torch.zeros_like(distance)
            active = allowed.nonzero(as_tuple=True)[0]
            if active.numel():
                scores = self.discriminator(self.features, self.obj_ids[ids[active]], pose[active])
                raw[active] = scores
                reward[active] = self._stepwise_reward(scores)
        elif self.updates:
            raw = self.discriminator(self.features, self.obj_ids[ids], pose)
            reward = self._stepwise_reward(raw)
        else:
            raw = distance.new_full(distance.shape, float('nan'))
            reward = torch.zeros_like(distance)
        self.pool.record(ids, pose, distance, raw)
        return reward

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
        inside = distance <= outer if self.pool is not None else distance < outer
        near = inside & ~self.stopped & ~done.bool()
        reward = torch.zeros_like(distance)
        ids = near.nonzero(as_tuple=True)[0]
        allowed = None
        if self.guarded:
            allowed = self.pool.allowed(self.obj_ids[ids], distance[ids])
        if ids.numel() and self.pool is not None:
            reward[ids] = self._score_and_collect(ids, p[ids], r[ids], distance[ids], allowed)
        elif ids.numel():
            gate = ((outer - distance) / (outer - inner)).clamp(0., 1.)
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
        # Signed rewards still pay penalties at the cap and never restore budget.
        self.paid.add_(reward.clamp_min(0.))
        diagnostics['Pose prior / near fraction'] = near.float().mean()
        diagnostics['Pose prior / cap fraction'] = (self.paid >= cap).float().mean()
        diagnostics['Pose prior / weighted reward'] = reward.mean()
        if self.guarded:
            diagnostics['Pose prior / scored fraction'] = allowed.sum() / len(distance)
            diagnostics['Pose prior / payouts outside trained groups'] = ((reward[ids] != 0) & ~allowed).sum()
        return reward

    def _loss(self, env_ids, poses):
        """Paired LSGAN regression with a gradient penalty on the reference pose."""
        choice = torch.randint(self.candidates.size(1), env_ids.shape, device=env_ids.device,
                               generator=self.generator)
        target = self.candidates[env_ids, choice]
        ref = pose_vector(target[:, :3, 3], target[:, :3, :3])
        return self._paired_loss(self.obj_ids[env_ids], ref, poses)

    def _paired_loss(self, obj_ids, ref, poses):
        ref = ref.detach().requires_grad_(True)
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
        if self.pool is not None:
            weighted_gap = (self._stepwise_reward(original) - self._stepwise_reward(rotated)).mean()
        elif self.reward_mode == 'rotation_delta':
            # Hypothetical correction from the turned pose back to the reference.
            limit = self.cfg['stepRewardClip']
            weighted_gap = (self.cfg['weight'] * gap).clamp(-limit, limit).mean()
        else:
            weighted_gap = self.cfg['weight'] * gap.mean()
        return torch.stack(((original - rotated).mean(), weighted_gap))

    def update(self):
        """Legacy runs use this rollout. Stepwise uses recent, settled outcomes."""
        result = {}
        if self.pool is not None:
            result = self.pool.advance()
            count = int(result['finished pose samples'])
        elif not self.samples:
            return {'samples': 0}
        else:
            env_ids, poses = (torch.cat(parts) for parts in zip(*self.samples))
            self.samples.clear()
            count = len(env_ids)
            size = min(self.cfg['batchSize'], count)
        result['samples'] = count
        stats = []
        synthetic = []
        for _ in range(self.cfg['updates']):
            if self.pool is not None:
                batch = self.pool.sample(self.cfg['batchSize'])
                if batch is None:
                    break
                objects, ref, policy, from_bank = batch
                synthetic.append(from_bank)
                loss, metrics = self._paired_loss(objects, ref, policy)
            else:
                idx = torch.randint(count, (size,), device=env_ids.device, generator=self.generator)
                loss, metrics = self._loss(env_ids[idx], poses[idx])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), 1., error_if_nonfinite=True)
            self.optimizer.step()
            if self.guarded:
                self.pool.mark_trained(from_bank)
            self.updates += 1
            stats.append(metrics)
        if self.guarded:
            result.update(self.pool.training_stats(len(stats)))
            result['pairs this rollout'] = sum(mask.numel() for mask in synthetic)
        if not stats:
            return result
        values = torch.cat((torch.stack(stats).mean(0), self._rotation_gaps())).tolist()
        result.update(zip(('loss', 'reference score', 'policy score', 'gradient penalty',
                           'rotation gap 90 deg', 'rotation reward gap 90 deg'), values))
        if synthetic:
            # Guarded plans split complete packs across updates. The last
            # batches may have different lengths when data is scarce.
            n_ref, n_near = torch.stack((torch.cat(synthetic).sum(), self.pool.near_pairs)).tolist()
            result['V4 references per update'] = n_ref / len(stats)
            if n_near:
                result['V4 fraction within 20cm'] = n_ref / n_near
        return result

    def state_dict(self):
        state = {'mode': self.cfg['mode'], 'mapping': self.mapping, 'rewardMode': self.reward_mode,
                'guardedStep': self.guarded, 'coldStartV4': self.cfg.get('coldStartV4', True),
                'useBackoff': self.cfg.get('useBackoff', True),
                'model': self.discriminator.state_dict(),
                'optimizer': self.optimizer.state_dict(), 'updates': self.updates,
                'generator': self.generator.get_state()}
        if self.guidance is not None:
            state['guidance_scale'] = self.guidance.scale.clone()
        return state

    def load_state_dict(self, state):
        if state['mode'] != self.cfg['mode']:
            raise ValueError('Checkpoint and configured pose prior modes differ')
        # Checkpoints created before the switch always used AMP.
        if state.get('mapping', 'amp') != self.mapping:
            raise ValueError('Checkpoint and configured pose prior mappings differ')
        if state.get('rewardMode', 'absolute') != self.reward_mode:
            raise ValueError('Checkpoint and configured pose prior reward modes differ')
        if self.pool is not None and state.get('useBackoff', True) != self.cfg['useBackoff']:
            raise ValueError('Checkpoint and configured backoff settings differ')
        if (state.get('guardedStep', False) != self.guarded or
                (self.guarded and state.get('coldStartV4', True) != self.cfg['coldStartV4'])):
            raise ValueError('Checkpoint and configured guarded step settings differ')
        self.discriminator.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates = int(state['updates'])
        self.generator.set_state(state['generator'].cpu())
        self.samples.clear()
        if self.guidance is not None:
            self.guidance.restore(state.get('guidance_scale'))
        if self.pool is not None:
            self.pool.clear()
        # Simulator episodes are never restored from a learner checkpoint.
        self.reset(slice(None))
