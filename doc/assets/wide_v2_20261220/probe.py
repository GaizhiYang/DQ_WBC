"""Apply one inference-only change to the same frozen Wide checkpoint."""
import os
import runpy
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd() / 'DQ_high-level'))
import train_multistate_DQ_teacher  # import Isaac Gym before torch
import torch
from modules import hybrid_grasp as hg
from utils.d1_piper_ik import rotation_vector

out = Path(sys.argv[sys.argv.index('--output_dir')+1]).resolve()
sweep = Path(__file__).resolve().parents[1] / 'shapes26_hard_20261219/sweep.py'
case = os.environ['CASE']
overrides = {
    'wide': {}, 'current': {}, 'nearest': {},
    'no_lock': {'lockDistance': 0.}, 'fixed03': {}, 'lower': {}, 'pause': {},
    'no_pos': {'positionLimit': 0.}, 'no_rot': {'rotationLimitDeg': 0.},
    'no_pose': {'positionLimit': 0., 'rotationLimitDeg': 0.},
    'zero_gap': {'approachLimit': 0.}
}
settings = overrides[case]
base_select = hg.HybridGraspMixin._select
base_encode = hg.HybridGraspMixin._encode_hybrid
base_decode = hg.decode_grasp
base_act = hg.HybridGraspMixin.act
decisions = []


def encode(self, states):
    values = base_encode(self, states)
    self.probe_distance = values[-1]
    return values


def select(self, tokens, query, valid, mode, saved_choice):
    assert saved_choice is None and self.deterministic
    near = tokens[:, 0, :, 10:13].norm(dim=-1).argmin(1)
    decisions.append({'nearest': near, 'valid': valid, 'distance': self.probe_distance})
    if case == 'nearest':
        mode = torch.where(mode == hg.FREE, near + 1, mode)
    if case == 'current':
        valid = valid & (mode == self.post_mode)
    result = base_select(self, tokens, query, valid, mode, saved_choice)
    if case == 'fixed03':
        # Preserve the spatial index selected by the original policy, re-read its
        # features at t+0.3 when a forecast exists. Leave the post-close head alone.
        force = (mode != self.post_mode) & valid
        choice = torch.where(force, result[0] % self.grasp_count + self.grasp_count, result[0])
        result = base_select(self, tokens, query, valid, mode, choice)
    return result


def decode(x, p, R, cmd, rc, post, settings, lim):
    a, c, r, w = base_decode(x, p, R, cmd, rc, post, settings, lim)
    if case == 'lower':
        active = (decisions[-1]['distance'] < .2) & ~post
        w[:, 2] -= .02 * active
        corrected = hg._toward(w - cmd, lim['eeDeltaPositionLimit'])
        a[:, :3] = torch.where(active[:, None], corrected, a[:, :3])
        decisions[-1]['changed'] = active
    if case == 'pause':
        streak = decisions[-2]['streak'] if len(decisions)>1 else torch.zeros_like(post, dtype=torch.long)
        changed = post & (streak < 2) & (a[:, 2] > 0)
        a[:, 2] = torch.where(changed, 0., a[:, 2])
        decisions[-1].update(changed=changed, streak=(streak+1)*post, actual_z=a[:, 2])
    def norm(v):
        return v.norm(dim=1)
    def angle(u, v):
        return norm(rotation_vector(u @ v.transpose(1, 2))) * 180 / torch.pi
    decisions[-1].update(dp=norm(c-p)*1000, dr=angle(r,R), gap=norm(w-c)*1000,
        cmd_pos=norm(w-cmd)*1000, cmd_rot=angle(r,rc), pre_rot=angle(R,rc),
        jaw_change=((R[:,:,1]*r[:,:,1]).sum(1).abs().clamp(0,1).acos()*180/torch.pi),
        dz=(c-p)[:,2]*1000, retreat_z=(w-c)[:,2]*1000, target_z=r[:,2,2],
        candidate_z=R[:,2,2], grip=a[:,6])
    return a,c,r,w


def act(self, inputs, role='policy'):
    self.hybrid_settings.update(settings)
    a, b, d = base_act(self, inputs, role)
    decisions[-1].update(h=d['horizon'], ix=d['choice']%self.grasp_count,
                         mode=d['mode'], prob=d['probabilities'].amax(1))
    return a,b,d


hg.HybridGraspMixin._encode_hybrid = encode
hg.HybridGraspMixin._select = select
hg.HybridGraspMixin.act = act
hg.decode_grasp = decode
runpy.run_path(str(sweep), run_name='__main__')
np.savez(out/'decisions.npz', **{k: torch.stack([d[k] for d in decisions]).cpu().numpy()
                                for k in decisions[0]})

