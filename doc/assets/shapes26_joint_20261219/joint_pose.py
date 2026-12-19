"""Offline reference only, no simulator imports. Input matrices are corrected Piper TCP poses."""
import math
import torch

@torch.no_grad()
def best_pose(tcp_p, tcp_R, obj_p, obj_R, bank, valid):
    """Both poses in ONE frame [B,3], [B,3,3]. bank [B,K,4,4] TCP in object, m.
    valid [B,K] bool, with finite padding. Outputs (score, id, p_target, R_target).
    The last three outputs are for inspection. Fallback -1 means no valid pose.
    """
    inv = obj_R.transpose(-1,-2)
    p = (inv @ (tcp_p-obj_p).unsqueeze(-1)).squeeze(-1)
    R = inv @ tcp_R
    G = bank[..., :3, :3]
    d2 = (bank[..., :3, 3]-p[:,None]).square().sum(-1)
    diag = (G * R[:,None]).sum(-2)
    # Maximize tr(R^T G S) over S in {I, diag(-1,-1,1)}. Keep +Z directed.
    xy = diag[...,0]+diag[...,1]
    cos = ((diag[...,2]+xy.abs()-1)*.5).clamp(-1.,1.)
    theta2 = torch.acos(cos).square()
    wide = 1/(1 + d2/.30**2 + theta2/(math.pi/3)**2)
    fine = 1/(1 + d2/.03**2 + theta2/(math.pi/6)**2)
    scores = (.4*wide + .6*fine).masked_fill(~valid,-1.)
    best,idx = scores.max(1)
    row=torch.arange(len(idx), device=idx.device)
    sign = torch.where(xy[row,idx]<0,-torch.ones_like(best),torch.ones_like(best))
    symmetry = torch.stack((sign,sign,torch.ones_like(sign)),dim=-1)
    target_R = obj_R @ (G[row,idx]*symmetry[:,None,:])
    target_p = obj_p + (obj_R @ bank[row,idx,:3,3:4]).squeeze(-1)
    missing=best<0
    return (best.clamp_min(0),idx.masked_fill(missing,-1),
            torch.where(missing[:,None],tcp_p,target_p),
            torch.where(missing[:,None,None],tcp_R,target_R))

@torch.no_grad()
def advance(score,record,stopped,near_close_edge,already_lifted):
    """Use post-action states. On reset record = initial score and stopped = False.
    near_close_edge = (prev_cmd >= 0) & (cmd < 0) & (tcp_object_dist < .2)
    Pass the first output to the reward manager before its scale is applied, e.g. 0.5.
    Persist returned record and stopped for non-reset environments only.
    """
    frozen = stopped | near_close_edge | already_lifted
    delta = (score-record).clamp_min(0).masked_fill(frozen,0.)
    return delta, torch.where(frozen,record,torch.maximum(record,score)), frozen

