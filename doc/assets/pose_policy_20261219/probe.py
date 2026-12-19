"""Matched candidate interventions on a frozen ESRA teacher. Run with run.sh."""
import os,sys,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()/'DQ_high-level'))
import eval_level03_multi as ev
import train_multistate_DQ_teacher as tt
import modules.esra as es
import numpy as np
import torch
native_fn=es.spatiotemporal_candidates
original_eval=ev.evaluate
original_policy=tt.Policy._compute_esra
MODE=os.environ['MODE']
PROBES=['native','order','unpair','quarter','half','unpair2']
assert MODE in PROBES
active=MODE
same=[]
calls=0
def intervene(p0,R0,pf,Rf,p,R):
    global calls
    calls+=1
    assert p.shape[1]==30
    if active=='order':
        p=p.roll(11,1)
        R=R.roll(11,1)
    elif active=='unpair':
        R=R.roll(11,1)
    elif active=='unpair2':
        R=R.roll(19,1)
    elif active=='quarter':
        R=torch.stack([R[...,1],-R[...,0],R[...,2]],dim=-1)
    elif active=='half':
        R=torch.stack([-R[...,0],-R[...,1],R[...,2]],dim=-1)
    return native_fn(p0,R0,pf,Rf,p,R)

def compare(self,states,batch_shape):
    global active
    assert self.deterministic and not self.esra_previous_attention
    assert self.transform_func is None
    if MODE!='native':
        return original_policy(self,states,batch_shape)
    outputs=[]
    for key in PROBES[1:]+['native']:
        active=key
        result=original_policy(self,states,batch_shape)
        outputs.append(result[0].clamp(-1,1))
    same.append(torch.stack([outputs[-1]]+outputs[:-1],1).detach().cpu().numpy().copy())
    return result
def run_eval(trainer,names,plan,args):
    assert trainer.agents.policy.esra_enabled
    result=original_eval(trainer,names,plan,args)
    print('intervention mode',MODE,'calls',calls)
    assert calls>0
    if MODE=='native':
        assert len(same)*len(PROBES)==calls
        np.savez_compressed(args.output_dir/'same.npz',labels=PROBES,actions=np.stack(same))
    return result
ev.evaluate=run_eval
es.spatiotemporal_candidates=intervene
tt.Policy._compute_esra=compare
runpy.run_path(str(here.parent/'shapes26_hard_20261219'/'sweep.py'),run_name='__main__')
