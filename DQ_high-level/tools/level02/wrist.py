"""In-simulator diagnostic only. Set only joint 6's IK solution before the existing slew and limit logic."""
import math
import torch
from utils.d1_piper_ik import quat_to_matrix

def attach(raw,mode):
    ik=raw._piper_ik
    solve=ik.solve
    device=raw.device
    n=raw.num_envs
    held=torch.zeros(n,device=device,dtype=torch.bool)
    final=torch.zeros(n,device=device)
    goal=torch.zeros(n,3,device=device)
    count=[0]
    def align(pos,quat,previous):
        out=solve(pos,quat,previous)
        count[0]+=1
        if count[0]<5:
            return out
        if count[0]==5:
            # Retain the original object direction, so disturbances cannot turn the wrist after contact.
            goal.copy_(quat_to_matrix(raw._cube_root_states[:,3:7])[:,:,0])
            if mode=='along':
                goal.copy_(torch.stack((-goal[:,1],goal[:,0],torch.zeros_like(goal[:,2])),1))
        # The local y-axis closes. Align the local x axis with the projected reference.
        rot=quat_to_matrix(raw._robot_root_states[:,3:7])@ik.forward(out)[1]
        v=(rot.transpose(1,2)@goal[...,None]).squeeze(-1)
        angle=out[:,5]+torch.atan2(v[:,1],v[:,0])
        options=angle[:,None]+math.pi*torch.arange(-3,4,device=device)[None,:]
        allowed=(options>=ik.lower[5])&(options<=ik.upper[5])
        cost=(options-previous[:,5:6]).abs().masked_fill(~allowed,float('inf'))
        target=options.gather(1,cost.argmin(1,keepdim=True)).flatten()
        target=torch.where(v[:,:2].norm(dim=1)<.2,previous[:,5],target)
        final.copy_(torch.where(held,final,target))
        held.logical_or_((raw.curr_dist<.20)&(raw.actions[:,6]<0))
        out[:,5]=final
        return out
    ik.solve=align
