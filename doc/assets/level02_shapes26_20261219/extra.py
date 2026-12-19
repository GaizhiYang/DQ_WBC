"""Additional diagnostics for the trained policy. No weight updates."""
import os
import torch
from modules.reachability import query_frame,intercept_time

def instrument(raw,checkpoint):
    data,counts=[],[0]
    mode=os.getenv('PROBE26','')
    if not mode and str(checkpoint)=='25000': mode='cross'
    if mode=='repeat':
        future=raw._future_object_observations
        def repeat(ids,current):
            obs=future(ids,current).clone()
            assert obs.shape[1]==19
            valid=obs[:,-1]>0
            obs[valid,:18]=current[valid].repeat(1,3)
            counts[0]+=int(valid.sum())
            return obs
        raw._future_object_observations=repeat
    elif mode=='cross':
        assert raw.margin_enabled and raw.margin_goal=='position'
        assert raw.margin_intercept_max_time==8
    else:
        assert not mode
    def observe(k):
        if mode!='cross' or k<4 or k>36:
            return
        ids=raw.margin_all_ids
        rob=raw._robot_root_states
        state=raw._margin_reach_state(ids)
        origin,yaw=query_frame(rob[:,:3],rob[:,3:7],raw.margin_arm_offset)
        p,q=raw._margin_privileged_future(ids)
        times=torch.cat([raw._margin_times(raw._margin_query_model(),state[s],origin[s],yaw[s],p[s],q[s],s)[0]
                         for s in ids.split(384)])
        n,h,c=times.shape
        assert c==30 and h==16
        grid=raw.margin_horizons
        margins=grid[None,:,None]-times
        best,index=margins.max(2)
        reached=best>=0
        hi=reached.int().argmax(1)
        lo=(hi-1).clamp_min(0)
        valid=reached.any(1)&(hi>0)
        order=torch.arange(n,device=times.device)
        j0,j1=index[order,lo],index[order,hi]
        g=raw.margin_grasp_in_object
        if g.ndim==4: g=g[:,:,:3,3]
        assert g.shape==(n,c,3)
        jump=(g[order,j0]-g[order,j1]).norm(dim=-1)
        tau=intercept_time(best,grid,8.)
        alt=intercept_time(margins.transpose(1,2).reshape(-1,h),grid,8.).reshape(n,c).amin(1)
        error=(tau-raw.margin_priv_intercept).abs()
        data.append(torch.stack((tau,alt,valid.float(),(j0!=j1).float(),jump,error,
                                 times[:,0].amin(1),j1.float(),index[:,0].float()),dim=-1).cpu().numpy())
    def finish(folder):
        import numpy as np
        if mode=='cross':
            np.save(folder/'crossings.npy',np.stack(data))
        if mode=='repeat':
            assert counts[0]>0
            print('forecast rows replaced',counts[0])
    return observe,finish
