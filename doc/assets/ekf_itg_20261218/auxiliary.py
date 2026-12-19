"""Standalone PyTorch prototype, NOT registered with PPO or the simulator.
Time is in seconds except for low-level tick indices at 50 Hz.
"""
import torch
from torch import nn
from torch.nn.functional import log_softmax

# Respect 20 ms sampling: first entry at tick 8 is after 0.15s.
END_TICKS=(7,15,22,30,37,45)

@torch.no_grad()
def margins(eta, distance):
    """[N,3,C] seconds via frozen T and [N,3,C] metres. Same robot state.
    Each forecast must be in the frozen query frame before calling T.
    Returns two [N,3] features (seconds), each clipped as in transfer.py.
    """
    if eta.shape!=distance.shape or eta.ndim!=3 or eta.shape[1]!=3:
        raise ValueError('expected parallel [N,3,C] arrays')
    h=eta.new_tensor([.3,.6,.9])
    def best(t):
        return (h-t.amin(-1)).cummax(1).values.clamp(-1.,1.)
    return best(eta),best(distance/.8)

@torch.no_grad()
def teacher_inputs(reach, state, origin, yaw, offsets, future_world):
    """Frozen world prediction under the current measurement history.
    state: raw _margin_reach_state, [N,40]. offsets: object-frame [N,30,3].
    future_world: [N,3,7], directly from a world-frame RollingSE3Predictor.
    The caller excludes invalid EKF and episode boundary rows.
    """
    from replay import tquery
    eta,xyz=tquery(reach,state,origin,yaw,offsets,future_world)
    dist=(xyz-state[:,None,None,:3]).norm(dim=-1)
    return margins(eta,dist)

def head(width=128):
    """Attach to the last hidden layer of the actor, never to its actions."""
    return nn.Linear(width,7)

@torch.no_grad()
def compatible_bins(first_tick, observed_ticks, absorbing, valid):
    """Partial labels for valid pre-entry states.
    first_tick > 0: first entry after t. -1: no entry observed in the segment.
    absorbing: the actual episode is over and entry can no longer occur.
    A rollout cut or missing observations are NOT absorbing. We conservatively
    round exposure down to completed bins for cuts within a bin.
    """
    end=first_tick.new_tensor(END_TICKS)
    hit=(first_tick>0)&(first_tick<=observed_ticks)
    which=(first_tick[:,None]>end).sum(-1)
    bins=torch.arange(7,device=first_tick.device)
    exposed=(observed_ticks[:,None]>=end).sum(-1)
    exposed=torch.where(absorbing,torch.full_like(exposed,6),exposed)
    possible=torch.where(hit[:,None],bins==which[:,None],bins>=exposed[:,None])
    keep=valid&(first_tick!=0)&(hit|(exposed>0))
    return possible,keep

def objective(logits,possible,keep,teacher_prob=None,soft_fraction=.5):
    """Hard label or censored likelihood. Distillation is optional and detached.
    During PPO only this extra loss feeds the actor. The ordinary value/policy
    losses, terminal handling and ITG potential remain separate.
    """
    lp=log_softmax(logits.float(),-1)
    raw=-lp.masked_fill(~possible,-torch.inf).logsumexp(-1)
    if teacher_prob is not None:
        soft=-(teacher_prob.detach()*lp).sum(-1)
        raw=torch.where(possible.sum(-1)==1,(1.-soft_fraction)*raw+soft_fraction*soft,raw)
    return raw.masked_fill(~keep,0.).sum()/keep.sum().clamp_min(1)

def readout(logits):
    """By 0.30, 0.60, 0.90 s. Second value is a nominal shift proxy,
    not a learned probability that suppressing a command changes success.
    """
    p=logits.softmax(-1)
    return p.cumsum(-1)[:,1:6:2],p[:,1:6:2]

def sanity():
    eta=torch.tensor([[[.08,.23],[1.,.8],[.70,.21]],[[.51,.75],[.7,.6],[3.,3.]]],requires_grad=True)
    m,d=margins(eta,eta*.8)
    want=torch.tensor([[.22,.22,.69],[-.21,0.,0.]])
    assert torch.allclose(m,want,atol=1e-6) and torch.allclose(d,m,atol=1e-6)
    assert not m.requires_grad and not d.requires_grad
    y=torch.tensor([7,8,15,16,45,46,-1,-1,-1,0,11])
    observed=torch.tensor([7,8,15,16,45,47,6,21,21,23,45])
    done=torch.zeros_like(y,dtype=torch.bool);done[8]=True
    valid=torch.ones_like(done);valid[-1]=False
    ok,mask=compatible_bins(y,observed,done,valid)
    assert (ok[:6].long().argmax(-1)==torch.tensor([0,1,1,2,5,6])).all()
    assert ok.sum(-1)[6:9].tolist()==[7,5,1]
    assert mask.tolist()==[True]*6+[False,True,True,False,False]
    uniform=torch.zeros(len(y),7,requires_grad=True)
    loss=objective(uniform,ok,mask)
    expected=(7*torch.tensor(7.).log()+torch.tensor(7./5).log())/8
    assert torch.allclose(loss,expected)
    assert objective(uniform,ok,~(mask|~mask)).item()==0.
    logits=head()(torch.randn(len(y),128))
    t=torch.randn(len(y),7,requires_grad=True)
    loss=objective(logits,ok,mask,t.softmax(-1))
    assert torch.isfinite(loss)
    loss.backward()
    assert t.grad is None
    cdf,q=readout(logits)
    assert (cdf[:,1:]>=cdf[:,:-1]).all() and (q<=cdf).all()
    print('Boundary tests, prefix maxima, masking, censoring and detached teacher passed.')

def replay_checks(path):
    import numpy as np
    from replay import load,reach_model,predict
    from window import pack
    a=load(path)
    o=pack(path)
    net=reach_model(path.name.split('-')[0],'cpu')
    r=np.linspace(0,len(o['e'])-1,512,dtype=np.int64)
    k=o['k'].numpy()[r];e=o['e'].numpy()[r]
    hist=k[:,None]+np.arange(-4,1)
    t=torch.as_tensor
    w,_=predict(t(a.obj[hist,e[:,None]]),t(a.measuretime[hist,e[:,None]]),(.3,.6,.9))
    m,d=teacher_inputs(net,t(a.state[k,e]),t(a.org[k,e]),t(a.yaw[k,e]),t(a.grasps[e%45]),w)
    compare=o['m_ekf'][r].cummax(1).values.clamp(-1.,1.)
    err=(m-compare).abs().max().item()
    assert err<.00025 and torch.isfinite(d).all()
    print(path.name,'512 records, max clock difference (s)',err)

if __name__=='__main__':
    import sys
    from pathlib import Path
    torch.set_num_threads(2)
    sanity()
    for arg in sys.argv[1:]:replay_checks(Path(arg))
