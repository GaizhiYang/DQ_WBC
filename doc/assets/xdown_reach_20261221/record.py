"""Record the real Wide V3 policy inputs and choices. No action overrides."""
import sys, runpy
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('DQ_high-level').resolve()))
import train_multistate_DQ_teacher  # Isaac before PyTorch
from modules import hybrid_grasp as hg
import torch

folder = Path(sys.argv[sys.argv.index('--output_dir')+1]).resolve()
encode0, act0 = hg.HybridGraspMixin._encode_hybrid, hg.HybridGraspMixin.act
logs = []

def encode(self, states):
    result = encode0(self, states)
    _,_,_,valid,p,r,cmd,cmd_r,dist = result
    assert self.tcp_x_down and self.deterministic and p.shape[1:3] == (4,30)
    # Store two reference grasps. The other 28 are rigidly attached to the same object.
    logs.append(dict(p=p[:,:,:2].cpu().numpy().copy(),r=r[:,:,:2].cpu().numpy().copy(),
                     cmd_r=cmd_r.cpu().numpy().copy(),dist=dist.cpu().numpy().copy(),
                     valid=valid.cpu().numpy().copy()))
    return result

def act(self, inputs, role='policy'):
    a,b,info = act0(self,inputs,role)
    for k in ('choice','horizon','mode','center','target_rotation','waypoint'):
        logs[-1][k]=info[k].detach().cpu().numpy().copy()
    logs[-1]['grip']=a[:,6].detach().cpu().numpy().copy()
    return a,b,info

hg.HybridGraspMixin._encode_hybrid=encode
hg.HybridGraspMixin.act=act
runpy.run_path('doc/assets/shapes26_hard_20261219/sweep.py',run_name='__main__')
np.savez(folder/'record.npz', **{k:np.stack([l[k] for l in logs]) for k in logs[0]})
