"""Diagnostic only. Re-evaluate the same frozen reach network on carrier replay.
Measurements are never fed to the policy. The reference moves the current
object rigidly with the carrier and does not simulate a successful grasp.
"""
import numpy as np
import torch
from modules.reachability import (query_frame,yaw_from_quat,planar_carrier_future,
    quat_multiply,intercept_time)
MARKS=(4,5,8,9,12,13)
class Shadow:
    def __init__(self,raw):
        self.raw=raw
        assert raw.eval and raw.margin_goal=='position' and raw.margin_learner is not None
        self.ids=raw.margin_all_ids
        self.h=raw.margin_horizons
        assert len(self.h)==16 and abs(float(self.h[-1])-4.5)<1e-6
        self.car,self.states=[],{}
        self.model=raw._margin_query_model()
        self.version=[p._version for p in self.model.parameters()]
    def tick(self,k):
        raw,ids=self.raw,self.ids
        t=raw._table_root_states
        self.car.append(torch.stack([t[:,0],t[:,1],yaw_from_quat(t[:,3:7]),raw.progress_buf.float()],-1))
        if k in MARKS:
            r=raw._robot_root_states
            origin,yaw=query_frame(r[:,:3],r[:,3:7],raw.margin_arm_offset)
            vel,w=raw._margin_table_twist(ids)
            self.states[k]=[v.clone() for v in [origin,yaw,raw._margin_reach_state(ids),raw._cube_root_states[:,:7],
                 t[:,:3],vel,w,raw.margin_priv_intercept,raw.ee_pos]]
    def export(self,time,path):
        assert self.version==[p._version for p in self.model.parameters()]
        car=torch.stack(self.car,dim=1)
        assert len(time)==car.size(1) and time[-1]>=time[max(MARKS)]+4.5
        assert torch.all(car[:,1:,3]>=car[:,:-1,3]), 'unexpected mid-wave reset'
        h=self.h
        hh=h.cpu().numpy()
        times=np.asarray(time)
        out=[]
        for k in MARKS:
            origin,yaw,s,obj,t,v,w,tau,ee=self.states[k]
            def delta(query):
                query=times[k]+query
                left=np.maximum(0,np.searchsorted(times,query,side='right')-1)
                right=left+1
                f=torch.tensor((query-times[left])/(times[right]-times[left]),device=car.device,dtype=car.dtype)[None,:]
                xy=(1-f[:,:,None])*car[:,left,:2]+f[:,:,None]*car[:,right,:2]-t[:,None,:2]
                a=car[:,left,2]
                d=car[:,right,2]-a
                angle=a+f*torch.atan2(d.sin(),d.cos())-car[:,k:k+1,2]
                return xy,angle
            dx,ang=delta(hh.astype(float))
            x,y=(obj[:,:2]-t[:,:2]).unbind(-1)
            local=torch.stack((ang.cos()*x[:,None]-ang.sin()*y[:,None],
                              ang.sin()*x[:,None]+ang.cos()*y[:,None]),-1)
            xyz=torch.cat((t[:,None,:2]+dx+local,obj[:,None,2:3].expand(-1,len(h),1)),-1)
            half=ang/2
            turn=torch.stack((torch.zeros_like(half),torch.zeros_like(half),half.sin(),half.cos()),-1)
            rot=quat_multiply(turn,obj[:,None,3:7].expand_as(turn))
            def estimate(ht):
                return planar_carrier_future(obj[:,:3],obj[:,3:7],t,car[:,k,2],v,w,ht)
            def query(poses):
                p,q=poses
                ts,goals=self.raw._margin_times(self.model,s,origin,yaw,p,q,self.ids)
                return ts.amin(-1),goals
            forecast=estimate(h)
            nominal,goals=query(forecast)
            ref,_=query((xyz,rot))
            # Reuse the actor's 0.9 s horizon as a sensitivity test, without label fitting.
            damped,_=query(estimate(-.9*torch.expm1(-h/.9)))
            # Fixed-point inputs and reference distances in the current query frame.
            distance=(goals[:,0]-s[:,None,:3]).norm(dim=-1).amin(-1)
            tau2=intercept_time(h[None,:]-nominal,h,8.)
            z=dict(cv=nominal,ref=ref,damp=damped,tau=tau,tau_check=tau2,dist=distance,
                   e_cv=(forecast[0]-xyz).norm(dim=2),e_flat=(obj[:,None,:3]-xyz).norm(dim=2),
                   speed=v.norm(dim=1),rate=w,ee_object=(obj[:,:3]-ee).norm(dim=1),
                   dx=dx[:,:,0],dy=dx[:,:,1])
            out.append({key:value.detach().cpu().numpy() for key,value in z.items()})
        data={key:np.stack([row[key] for row in out]) for key in out[0]}
        err=np.abs(data['tau']-data['tau_check'])
        assert np.isfinite(data['ref']).all() and np.max(data['e_cv'][:,:,0])<1e-4
        print('SHADOW',path.name,'tau median/p99/max',np.percentile(err,[50,99,100]),flush=True)
        np.savez_compressed(path,**data,h=hh,marks=np.asarray(MARKS),times=times)
