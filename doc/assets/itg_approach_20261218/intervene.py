"""Single-step action contrasts and one isolated motor-lag probe, Isaac Gym only.
Imported by trace.py after the simulator. Never used in training or deployment.
"""
import torch
import numpy as np
import re
from isaacgym.torch_utils import quat_rotate_inverse

def is_probe(mode):
    return bool(re.fullmatch(r'k(8|16)(vx|wz|arm)(p|m)|close(z|p|m)(0|4)',mode))

class Probe:
    def __init__(self, raw, mode):
        self.raw=raw
        self.close=mode.startswith('close')
        assert is_probe(mode)
        assert raw.cfg['env']['actionScaling']=='normalized'
        assert abs(float(raw.cfg['env']['eeDeltaPositionLimit'])-.02)<1e-6
        if self.close:
            self.kind='arm'
            self.direction={'p':1,'z':0,'m':-1}[mode[-2]]
            self.delay=int(mode[-1])
        else:
            self.post=int(re.match('k([0-9]+)',mode)[1])
            self.kind=re.sub('k[0-9]+','',mode)[:-1]
            self.direction=1 if mode[-1]=='p' else -1
            self.delay=0
        self.epoch=torch.full_like(raw.progress_buf,-1,dtype=torch.long)
        self.delta=torch.zeros_like(raw.actions[:,:9])
        self.old_width=torch.zeros_like(raw.gripper_dof_pos)
        self.new_width=torch.zeros_like(raw.gripper_dof_pos)
        self.ticks=0
        if self.delay:
            # Change only the physical target aperture for the first 4 low-level
            # ticks after the flag. Preserve the actor command and success rule.
            original=raw.set_gripper
            def set_width():
                old=raw.gripper_dof_pos.clone()
                original()
                go=self.go
                self.old_width[go]=old[go]
                self.new_width[go]=raw.gripper_dof_pos[go]
                raw.gripper_dof_pos[go]=old[go]
                self.ticks=self.delay
            raw.set_gripper=set_width
            self.go=self.epoch>=0

    def act(self,k,a):
        r=self.raw
        x=a[:,:9].clamp(-1,1)
        if self.close:
            go=(self.epoch<0)&(r.actions[:,6]>=0)&(x[:,6]<0)&(r.curr_dist<.2)&(k>0)
        else:
            go=torch.full_like(self.epoch,k+1==self.post,dtype=torch.bool)
        self.go=go
        if not go.any():return a
        self.epoch[go]=k
        y=x.clone()
        if self.kind=='arm':
            # 0.5 normalized = 1 cm before component clipping. Map belt-axis
            # world displacement to this robot's current mount rotation.
            step=torch.zeros_like(x[:,:3])
            step[:,1]=.50*self.direction*r.vel_line_forward_y_level02.sign()
            y[:,:3]=(x[:,:3]+quat_rotate_inverse(r._robot_root_states[:,3:7],step)).clamp(-1,1)
        else:
            j=7 if self.kind=='vx' else 8
            y[:,j]=(x[:,j]+.50*self.direction).clamp(-1,1)
        self.delta[go]=y[go]-x[go]
        b=a.clone();b[go,:9]=y[go]
        return b

    def after_low(self):
        if self.ticks:
            self.ticks-=1
            if self.ticks==0:
                self.raw.gripper_dof_pos[self.go]=self.new_width[self.go]

    def save(self,path):
        assert self.ticks==0
        def arr(x):return x.detach().cpu().numpy()
        np.savez(path/'nudge.npz',epoch=arr(self.epoch),delta=arr(self.delta),
                 old_width=arr(self.old_width),new_width=arr(self.new_width))

