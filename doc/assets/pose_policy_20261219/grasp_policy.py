"""Prototype actor head for Level02. Standalone, not registered in the live trainer.
One component = one object-local grasp, traced over H times. All 9 action coordinates
share one component. PPO observes the raw continuous draw, never a component label.
"""
from pathlib import Path
import sys,math
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Normal,Categorical,Independent,MixtureSameFamily

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'DQ_high-level'))
from utils.d1_piper_ik import rotation_vector

def canonical(R,ref):
    """Choose a representation of a parallel-jaw goal close to the commanded orientation.
    At a tie, choose sign of the largest-magnitude Y coordinate, independent of input order.
    Does not rotate the actual robot. R is [...,3,3] and ref broadcasts to this shape.
    """
    xy=(R[...,:2]*ref[...,:2]).sum((-2,-1))
    y=R[...,1]
    tie=y.gather(-1,y.abs().argmax(-1,keepdim=True)).squeeze(-1)
    flip=torch.where(xy.abs()<1.e-6,tie,xy)<0
    return torch.where(flip[...,None,None],R*R.new_tensor([-1,-1,1]),R)

class GraspActionHead(nn.Module):
    """A small shared head following a history and object encoder, independent of candidate order."""
    def __init__(self,context_dim=128,hidden=48):
        super().__init__()
        # 3+3 errors wrt command, 3+3 wrt measured TCP, time.
        self.geo=nn.Linear(13,hidden)
        self.robot=nn.Linear(context_dim,hidden,bias=False)
        self.time=nn.Linear(hidden,1)
        self.decode=nn.Sequential(nn.Linear(hidden,hidden),nn.ELU(),nn.Linear(hidden,11))
        self.common=nn.Linear(context_dim,10)
        self.log_std=nn.Parameter(torch.full((9,),math.log(.5)))
        self.register_buffer('lengths',torch.tensor([.1]*3+[.5]*3))
        self.register_buffer('times',torch.tensor([0.,.3,.6,.9]))
        # Keep initial action means modest.
        with torch.no_grad():
            self.common.weight.mul_(.01)
            self.common.bias.zero_()
            self.decode[-1].weight[2:].mul_(.01)
            self.decode[-1].bias[2:].zero_()

    def forward(self,context,p,R,tcp_p,tcp_R,cmd_p,cmd_R,forecast_ok,usable):
        """p [B,4,C,3], R [B,4,C,3,3] via spatiotemporal_candidates, corrected once.
        All poses in arm frame A. Finite input. forecast_ok [B], usable [B,C] boolean.
        context must not expose uncanonicalized candidates or their channel order.
        """
        B,H,C,_=p.shape
        assert H==4 and R.shape==(B,H,C,3,3) and usable.shape==(B,C)
        valid=forecast_ok.view(B,1,1)|(self.times[None,:,None]==0)
        # Replace invalid future geometry before encoding or computing scores.
        p=torch.where(valid[...,None],p,p[:,:1])
        R=torch.where(valid[...,None,None],R,R[:,:1])
        R=canonical(R,cmd_R[:,None,None])
        def error(center,orientation):
            t=p-center[:,None,None]
            r=rotation_vector(R@orientation[:,None,None].transpose(-1,-2))
            return torch.cat([t,r],-1)/self.lengths
        cmd=error(cmd_p,cmd_R)
        obs=error(tcp_p,tcp_R)
        h=self.times[None,:,None,None].expand(B,H,C,1)
        x=F.elu(self.geo(torch.cat([cmd.asinh(),obs.asinh(),h],-1))
                +self.robot(context)[:,None,None])
        alpha=self.time(x).squeeze(-1).masked_fill(~valid,-torch.inf).softmax(1)
        # Pool only over times of ONE grasp. Never average different grasps' commands.
        v=(alpha[...,None]*x).sum(1)
        anchor=(alpha[...,None]*cmd.tanh()).sum(1)
        out=self.decode(v)
        logit=out[...,0].masked_fill(~usable,-torch.inf)
        gain=out[...,1:2].sigmoid()
        common=self.common(context)
        free=common[:,1:]
        # A weak pose-dependent offset on normalized command increments, plus learned correction.
        offset=.25*gain*F.pad(anchor,(0,3))
        means=free[:,None]+offset+out[...,2:]
        means=torch.cat([means,free[:,None]],1)
        logits=torch.cat([logit,common[:,:1]],1)
        return dict(logits=logits,means=means,log_std=self.log_std.clamp(-20.,0.),
                    alpha=alpha,anchor=anchor,gain=gain)

    @staticmethod
    def distribution(o):
        gaussian=Independent(Normal(o['means'],o['log_std'].exp()),1)
        return MixtureSameFamily(Categorical(logits=o['logits']),gaussian)

    @staticmethod
    def act(o,taken_actions=None,deterministic=False):
        """For PPO replay use the actual stored raw action. The environment clips after sampling."""
        logits,mu=o['logits'],o['means']
        info={}
        if taken_actions is not None:
            a=taken_actions
        else:
            idx=logits.argmax(-1) if deterministic else Categorical(logits=logits).sample()
            b=torch.arange(len(mu),device=mu.device)
            a=mu[b,idx]
            if not deterministic:
                a=(a+o['log_std'].exp()*torch.randn_like(a)).detach()
            info['component']=idx
        per=Normal(mu,o['log_std'].exp()).log_prob(a[:,None]).sum(-1)
        logp=torch.logsumexp(F.log_softmax(logits,-1)+per,-1,keepdim=True)
        return a,logp,info
