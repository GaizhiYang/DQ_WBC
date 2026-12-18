"""One-step lookahead study for EKF x ITG. Analytic filters and frozen reach head.
causal() has no access to label data. For the same candidate (by default the
previous forecast's fastest one at each ABSOLUTE deadline), trade off a stable
rolling EKF with short-memory motion. Estimation features include revisions
observed since the previous planning step. No error labels input online.
"""
import os,sys
import numpy as np
from pathlib import Path
import torch
from replay import (predict,load,reach_model,quat_to_matrix,query_frame,
                    to_query_frame,yaw_matrix,write_csv)
from modules.pose_prediction import matrix_to_quaternion,se3_log_batch,se3_exp_batch
from modules.reachability import physical_lower_bound

HS=(.3,.6,.9)
TICKS=np.array([15,30,45])
def at(a,b):
    return (a@b.unsqueeze(-1)).squeeze(-1)
def relative(x0,x1):
    # Translation-difference first, avoids numerical cancellation.
    rot=quat_to_matrix(x0[...,3:]).transpose(-1,-2)
    xi=torch.zeros(*x0.shape[:-1],4,4,device=x0.device,dtype=x0.dtype)
    xi[...,3,3]=1.
    xi[...,:3,:3]=rot@quat_to_matrix(x1[...,3:])
    xi[...,:3,3]=at(rot,x1[...,:3]-x0[...,:3])
    return se3_log_batch(xi.reshape(-1,4,4)).reshape(*x0.shape[:-1],6)

def advance(x,delta):
    r=quat_to_matrix(x[...,3:])
    M=se3_exp_batch(delta.reshape(-1,6)).reshape(*delta.shape[:-1],4,4)
    pos=x[...,:3]+at(r,M[...,:3,3])
    q=matrix_to_quaternion((r@M[...,:3,:3]).reshape(-1,3,3)).reshape(*pos.shape[:-1],4)
    return torch.cat((pos,q),-1)
def velocity(poses,times):
    dt=times[:,1:]-times[:,:-1]
    assert (dt>0).all()
    return relative(poses[:,:-1],poses[:,1:])/dt.float().unsqueeze(-1)

def extrapolate(x,v):
    return advance(x[:,None],v[:,None]*x.new_tensor(HS)[None,:,None])

def forecast(poses,times):
    # When the last observation arrived, the previous plan already existed.
    prev,mu=predict(poses[:,:-1],times[:,:-1],HS,times[:,-1]-times[:,-2])
    ekf,_=predict(poses[:,1:],times[:,1:],HS)
    x=poses[:,-1]
    v=velocity(poses,times)
    fast=extrapolate(x,v[:,-1])
    # Two-frame displacement with orientation held.
    cv=x[:,None].expand_as(ekf).clone()
    dt=(times[:,-1]-times[:,-2]).float()
    cv[...,:3]+=(x[:,:3]-poses[:,-2,:3])[:,None]*x.new_tensor(HS)[None,:,None]/dt[:,None,None]
    # Local unsmoothed increment and direct fast extrapolation.
    return dict(prev=prev,ekf=ekf,cv=cv,fast=fast),mu,v

def along(pose,off):
    return pose[...,:3]+at(quat_to_matrix(pose[...,3:]),off)
def pose_to_Q(pose,off,o,y):
    return to_query_frame(along(pose,off),o,y)
def pick(m,s,o,y,offs,poses):
    # Same old plan at t+h, no new target measurements used in the index.
    g=to_query_frame(along(poses[:,:,None],offs[:,None]),o,y)
    t=m(s,g.flatten(1,2)).reshape(g.shape[:-1])
    idx=t.argmin(-1)
    return offs[torch.arange(len(s),device=s.device)[:,None],idx],idx

@torch.no_grad()
def causal(m,s,o,y,offs,poses,times):
    z,mu,v=forecast(poses,times)
    off,idx=pick(m,s,o,y,offs,z['prev'])
    g={k:pose_to_Q(x,off,o,y) for k,x in z.items()}
    t={k:m(s,x) for k,x in g.items()}
    h=s.new_tensor(HS)[None,:].expand(len(s),-1)
    data=dict(idx=idx,off=off,ee=s[:,:3],h=h,innov=relative(mu,poses[:,-1]),v=v)
    for k in t:
        data['g_'+k]=g[k]
        data['m_'+k]=h-t[k]
        data['r_'+k]=(g[k]-s[:,None,:3]).norm(dim=-1)
    return data,z

def noisy_stream(a,sig,seed):
    rng=np.random.RandomState(seed)
    x=a.obj.copy()
    if sig!=0:
        # Synthetic zero-mean translational noise, same measured world
        # history reused across time, all methods share the identical draw.
        x[:,:,:3]+=rng.normal(size=x[:,:,:3].shape)*sig
    return x

@torch.no_grad()
def extract(p,sig,device,seed_noise=None):
    a=load(p)
    key,mode,seed,per,_=p.name.split('-')
    m=reach_model(key,device)
    obj=noisy_stream(a,sig,int(seed)+1829 if seed_noise is None else seed_noise)
    def ts(x):return torch.as_tensor(x,device=device)
    k,e=np.nonzero(a.ok & np.roll(a.ok,1,axis=0) & ((a.ticks[:,None]+TICKS[0])<a.contact[None]))
    assert k.min()>=5
    total={}
    for i in range(0,len(k),512):
        r,j=k[i:i+512],e[i:i+512]
        tr=a.ticks[r,None]+TICKS
        end=np.minimum(tr,len(a.low))-1
        known=tr<a.contact[j,None]
        distant=tr<a.far[j,None]
        s=ts(a.state[r,j]);offs=ts(a.grasps[j%45])
        b=ts(a.base[r,j]);o,y=query_frame(b[:,:3],b[:,3:7],a.offset)
        hist=r[:,None]+np.arange(-5,1)
        time=ts(a.measuretime[hist,j[:,None]])
        meas=ts(obj[hist,j[:,None]])
        data,z=causal(m,s,o,y,offs,meas,time)
        # Validation side ONLY
        gt=ts(a.low[end,j[:,None],:7])
        g=pose_to_Q(gt,data['off'],o,y)
        data.update(g_gt=g,m_gt=data['h']-m(s,g),k=r,e=j,known=known,far=distant,s=s,sig=np.full(len(r),sig,dtype=np.float32))
        # Did the actual arm ever enter a 5 cm ball around this moving
        # candidate by h? This is a policy outcome, not an optimality label.
        tt=np.minimum(a.ticks[r,None]+np.arange(0,TICKS[-1]+1),len(a.low))-1
        f=ts(a.low[tt,j[:,None],:10])
        actual=along(f[:,None,:,:7],data['off'][:,:,None])
        dist=(actual-f[:,None,:,7:10]).norm(dim=-1)
        dist=dist.masked_fill(torch.arange(TICKS[-1]+1,device=device)[None,None,:]>ts(TICKS)[None,:,None],float('inf'))
        data.update(min5=dist.amin(-1),end5=dist[:,np.arange(3),TICKS])
        for k0,val in data.items():
            total.setdefault(k0,[]).append(val if isinstance(val,np.ndarray) else val.cpu().numpy())
    d={k0:np.concatenate(vals) for k0,vals in total.items()}
    assert np.isfinite(d['m_gt'][d['known']]).all()
    if not sig and (p/'diag.npz').is_file():
        with np.load(p/'diag.npz') as vs:
            f=vs['known'][:,0]
            assert np.all(vs['k'][f]==d['k']) and np.all(vs['e'][f]==d['e'])
            for v in ('gt','ekf','prev','cv'):
                valid=d['known']
                err=np.abs(d['m_'+v]+vs[v+'_same'][f]-d['h'])[valid].max()
                assert err<.00025,(err,v)
    np.savez(p/('f%03d.npz'%int(round(1000*sig))),**d)
    print(p.name,sig,len(k),d['known'].sum(),'wrong%',*[round(100*((d['m_'+v]>=0)!=(d['m_gt']>=0))[d['known']].mean(),3) for v in ('prev','ekf','cv','fast')],flush=True)

if __name__=='__main__':
    torch.set_num_threads(int(os.environ.get('REPLAY_THREADS','3')))
    for path in sys.argv[1:]:
        for q in os.getenv('NOISE','0 5').split():
            extract(Path(path),float(q)/1000,os.getenv('REPLAY_DEVICE','cpu'))

