"""Diagnostic on the same two frozen states. No branch is executed as an action.
Counterfactual carriers share the measured transition. They diverge 0.30 s after
its endpoint and smoothly retain all, half or none of the last local twist.
Run from repository root using reproduce.sh simulate. See branch_design.txt.
"""
import numpy as np, os
import probe, forecast
from probe import torch,ev
from forecast import MARKS
from modules.reachability import planar_carrier_future,quat_multiply, yaw_from_quat

def warped(u,f):
    # Linearly brake between 0.3 s and 0.9 s on the common continuation.
    inc=(u-.30).clamp(0.,.60)
    return u-f*(inc.square()/1.20+(u-.90).clamp_min(0.))
def carry(obj,base,yaw,newbase,newyaw):
    angle=newyaw-yaw
    x,y=(obj[:,:2]-base[:,:2]).unbind(-1)
    turn=torch.stack((torch.zeros_like(x),torch.zeros_like(y),
                      (.5*angle).sin(),(.5*angle).cos()),-1)
    result=obj.clone()
    result[:,0]=newbase[:,0]+angle.cos()*x-angle.sin()*y
    result[:,1]=newbase[:,1]+angle.sin()*x+angle.cos()*y
    result[:,3:7]=quat_multiply(turn,obj[:,3:7])
    return result
class Branch(forecast.Shadow):
    def export(self,time,path):
        # Retain the unmodified native replay and its consistency checks.
        super().export(time,path)
        with np.load(path,allow_pickle=False) as f:z=dict(f)
        h=self.h
        branch={'keep':0.,'half':.5,'stop':1.}
        results={label:[] for label in branch}
        raw=[]
        for k in MARKS:
            origin,yaw,s,obj,t,v,w,tau,ee=self.states[k]
            final=k if k%2 else k+1
            _,_,_,_,t1,v1,w1,_,_=self.states[final]
            heading=self.car[k][:,2]; heading1=self.car[final][:,2]
            # Always carry the object's measured local pose at this endpoint.
            future0=carry(obj,t,heading,t1,heading1)
            assert torch.max((future0[:,2]-obj[:,2]).abs()).item()<1.e-6
            if k==final:
                assert torch.max((future0-obj).abs()).item()<1.e-5
            after=h-(time[final]-time[k])
            assert after[1:].min()>0
            raw.append(torch.cat([t[:,:2],heading[:,None],v,w.view(-1,1),obj[:,:7]],dim=1).cpu().numpy())
            for label,f in branch.items():
                u=warped(after.clamp_min(0.),f)
                assert torch.all(torch.diff(u)>=-1.e-6)
                p,rot=planar_carrier_future(future0[:,:3],future0[:,3:7],t1,heading1,v1,w1,u)
                p[:,0]=obj[:,:3]
                rot[:,0]=obj[:,3:7]
                tq,_=self.raw._margin_times(self.model,s,origin,yaw,p,rot,self.ids)
                results[label].append(tq.amin(-1).cpu().numpy())
        assert self.version==[p._version for p in self.model.parameters()]
        for label in branch:
            z[label]=np.stack(results[label],axis=0)
            assert np.isfinite(z[label]).all()
            assert np.max(abs(z[label][:,:,0]-z['cv'][:,:,0]))<.002
            assert np.max(abs(z[label][:,:,:2]-z['keep'][:,:,:2]))<.002
        assert np.max(abs(z['keep'][1::2]-z['cv'][1::2]))<.002
        z['motion_record']=np.stack(raw,axis=0)
        np.savez_compressed(path,**z)
        print('BRANCH',path.name,'stable prefix, max keep at endpoint',
              np.max(abs(z['keep'][1::2]-z['cv'][1::2])),flush=True)
if __name__=='__main__':
    assert probe.SELECT==['standard'] and os.environ.get('ITG_FORECAST')=='standard'
    forecast.Shadow=Branch
    ev.main()
