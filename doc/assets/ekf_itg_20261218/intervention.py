"""Policy-input-only intervention. E/F/G/T share the same sensor perturbation.
The physical actor, current pose, candidate list and reward are untouched.
No use of privileged table controls or realized future in the policy adapter.
"""
import sys,os
from pathlib import Path
import torch
import numpy as np
from modules.reachability import query_frame,quat_to_matrix,yaw_matrix
from utils.object_pose import pose_to_rpy_observation
from replay import from_arm,predict
from fuse import causal,HS,at
from gate import feat,restore
class Adapter:
    def __init__(self,raw,control):
        self.r=raw
        self.hold=control=='pause'
        if self.hold:
            self.when=None
            return
        self.kind,mm=control.split('_')
        self.sigma=int(mm)/1000.
        self.rng=np.random.RandomState(int(os.environ['TEST_SEED'])+1829)
        self.n=raw.num_envs
        self.dev=raw.margin_all_ids.device
        self.gate=None if self.kind in ('ekf','fast','half') else restore(os.environ['WEIGHTS'],self.kind,self.dev)
        self.stats=[]
        self.hist=[]
        self.m=raw._margin_query_model()

    def setup(self):
        r=self.r
        if self.hold:return
        assert not self.hist
        original=r._future_object_observations
        @torch.no_grad()
        def wrap(ids,curr):
            base=original(ids,curr)
            if not len(ids):return base
            p=r.object_pose_predictor
            now=r.gym.get_sim_time(r.sim)
            if len(ids)!=self.n:
                # Completed slots can be reset by the evaluator. They are never scored twice.
                return base
            assert torch.equal(ids,r.margin_all_ids)
            if self.hist and now<=self.hist[-1][0]:
                # OBS recomputation without a new sensor timestamp must not
                # advance the window or introduce a second noise sample.
                assert now==self.hist[-1][0]
                return self.last
            rob=r._robot_root_states
            o,y=query_frame(rob[:,:3],rob[:,3:7],r.margin_arm_offset)
            R=quat_to_matrix(rob[:,3:7])
            rel=r._current_object_pose_in_arm_frame().clone()
            w=from_arm(rel[:,None],o,R)[:,0]
            shock=torch.as_tensor(self.rng.normal(size=(self.n,3))*self.sigma,dtype=w.dtype,device=w.device)
            w[:,:3]+=shock
            rel[:,:3]+=at(R.transpose(1,2),shock)
            self.hist.append((now,w,rel))
            self.hist=self.hist[-6:]
            dst=base.clone()
            n=len(self.hist)
            alpha=base.new_zeros((self.n,3))
            delta=base.new_zeros((self.n,3,3))
            if n>=5:
                ts=torch.as_tensor([z[0] for z in self.hist],device=w.device,dtype=torch.float64)[None,:].expand(self.n,-1)
                valid=p.valid
                arm=p.future_poses
                if self.sigma:
                    arm,_=predict(torch.stack([z[2] for z in self.hist[-5:]],1),ts[:,-5:],HS)
                    pose=pose_to_rpy_observation(arm.reshape(-1,7)).reshape(self.n,-1)
                    dst[valid,:18]=pose[valid]
                if n>=6 and self.kind!='ekf':
                    state=r._margin_reach_state(ids)
                    offsets=r.margin_grasp_in_object[:,:,:3,3]
                    d,z=causal(self.m,state,o,y,offsets,torch.stack([v[1] for v in self.hist],1),ts)
                    if self.kind=='fast':alpha[:]=1.
                    elif self.kind=='half':alpha[:]=.5
                    else:alpha=self.gate(feat(d,self.kind))
                    # Only change before EE and measured object become close.
                    # This is a current measurement, not a future-contact mask.
                    distance=(rel[:,:3]-at(R.transpose(1,2),r.ee_pos-o)).norm(dim=-1)
                    go=valid & (distance>.15)
                    alpha=alpha*go.float()[:,None]
                    # Use A_ekf * W_ekf^-1 as the implicit future ego rotation.
                    # Only the delta of the chosen grasp point is transported.
                    # Keep the original orientation channels and the validity bit.
                    deltaW=at(yaw_matrix(y)[:,None],d['g_fast']-d['g_ekf'])
                    relative_R=quat_to_matrix(arm[:,:,3:])@quat_to_matrix(z['ekf'][:,:,3:]).transpose(-1,-2)
                    delta=at(relative_R,deltaW)*alpha.unsqueeze(-1)
                    assert torch.isfinite(delta).all()
                    dst[:,:18].view(self.n,3,6)[:,:,:3]+=delta
            self.stats.append(torch.cat((alpha,delta.flatten(1),shock),dim=-1))
            self.last=dst
            r.future_object_obs[ids]=dst
            return dst
        r._future_object_observations=wrap
    def act(self,k,a):
        if self.hold:
            if k<5:return a
            x=self.r
            if self.when is None:
                self.when=torch.full((x.num_envs,),-1,dtype=torch.long,device=x.margin_all_ids.device)
                rng=np.random.RandomState(int(os.environ['TEST_SEED'])+941)
                self.threshold=torch.as_tensor(rng.uniform(.25,.50,x.num_envs),dtype=torch.float32,device=self.when.device)
            go=(self.when<0)&((x.ee_pos-x._cube_root_states[:,:3]).norm(dim=-1)<=self.threshold)&(k>=5)
            self.when[go]=k
            y=a.clone()
            y[go,:6]=0.
            y[go,7:9]=0.
            return y
        assert len(self.stats)==k+1,(len(self.stats),k)
        return a
    def finish(self,data):
        if self.hold:
            data.update(when=self.when.cpu().numpy(),threshold=self.threshold.cpu().numpy())
            return
        assert len(self.stats)==len(data['ticks'])
        data['adapter']=torch.stack(self.stats).cpu().numpy()

