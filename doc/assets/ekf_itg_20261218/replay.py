"""Offline geometry, timestamp and EKF/ITG replay. Does not step a robot.
Input measured sequence (world plus arm frame for comparison). Ground truth
continuations used only for validation, never for a causal feature.
"""
from pathlib import Path
import sys, os, csv
import numpy as np
import torch
here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(Path(os.environ.get('SRC',root))/'DQ_high-level'))
from modules.reachability import (build_reach_model,query_frame,quat_to_matrix,to_query_frame,
                                 intercept_time, yaw_matrix)
from modules.pose_prediction import RollingSE3Predictor, matrix_to_quaternion
from types import SimpleNamespace

CHECK={'w2':('esra_itg_w2_level02_shapes45_s44_1',30000),
       'cart':('esra_itg_pos_shapes45_s44',25000),
       'old':('esra_itg_pos_level02_shapes45_s44_2',20000)}
def reach_model(key,device):
    name,k=CHECK[key]
    p=root/'DQ_high-level/DQ_teacher/d1-piper-pick-shapes-ekf'/name/'checkpoints'/('agent_%d.pt'%k)
    d=torch.load(p,map_location='cpu',weights_only=False)['reach_learner']
    m=build_reach_model(d['config'])
    m.load_state_dict(d['target'],strict=True)
    return m.eval().to(device)

def records(p):
    with (p/'episodes.csv').open() as f:
        rows=sorted(csv.DictReader(f),key=lambda r:int(r['env_id']))
    assert all(i==int(r['env_id']) and int(r['wave'])==0 for i,r in enumerate(rows))
    return rows

def load(p):
    with np.load(p/'sample.npz') as d:
        a=SimpleNamespace(**dict(d))
    a.rec=records(p)
    a.steps=np.array([int(r['steps']) for r in a.rec])
    a.n=len(a.steps)
    assert a.obj.shape==(len(a.ticks),a.n,7)
    assert np.all(np.diff(a.ticks)>0)
    assert all(r['object']==a.names[i%45] for i,r in enumerate(a.rec))
    a.pre=np.arange(len(a.ticks))[:,None]<a.steps[None,:]
    a.ok=a.valid&a.pre
    assert a.valid.shape==a.pre.shape
    assert np.all(np.abs(a.measuretime-a.measuretime[0:1]-a.ticks[:,None]*.02)[a.pre]<.001)
    # Last available sample at an episode's exit is excluded.
    a.stop=a.ticks[a.steps]
    dist=np.linalg.norm(a.low[:,:,:3]-a.low[:,:,7:10],axis=-1)
    def first(q):
        return np.where(q.any(0),q.argmax(0)+1,len(q)+1)
    a.far=np.minimum(a.stop,first(dist<.15))
    a.contact=np.minimum(a.stop,first((dist<.20)&(a.low[:,:,10:12].max(-1)>.5)))
    return a

def candidates(pose,offset):
    # pose[N,H,7] and offsets[N,C,3] expressed in the object frame
    return pose[:,:,None,:3]+(quat_to_matrix(pose[...,3:])[:,:,None]@offset[:,None,:,:,None]).squeeze(-1)

def predict(obs,times,horizons,lead=None,history=5):
    # shape [N,L,7] timestamp matrix [N,L]. No future samples.
    n=obs.shape[0]
    p=RollingSE3Predictor(n,obs.device,history=history,horizons=horizons,q_scale=10.,r_scale=.0001)
    assert obs.shape[1]==history
    for i in range(history):
        p.push(obs[:,i],times[:,i])
    p.predict(lead)
    assert p.valid.all()
    return p.future_poses,p.current_poses

def from_arm(pose,org,rotation):
    # For the diagnostic "naively frozen old arm" only, this rotation belongs to time t.
    xyz=org[:,None,:]+(rotation[:,None]@pose[...,:3,None]).squeeze(-1)
    q=matrix_to_quaternion((rotation[:,None]@quat_to_matrix(pose[...,3:])).reshape(-1,3,3))
    return torch.cat((xyz,q.reshape(*xyz.shape[:-1],4)),-1)

def tquery(m,s,org,yaw,off,pose):
    g=to_query_frame(candidates(pose,off),org,yaw)
    n,h,c,_=g.shape
    return m(s,g.reshape(n,h*c,3)).reshape(n,h,c),g

def write_csv(p,rows):
    with Path(p).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# All estimates are evaluated from the same *current* robot state at the same deadlines.
# Negative lead never used. The history of the old estimate ends one sample earlier.
@torch.no_grad()
def compare(p,device='cpu'):
    a=load(p)
    n=a.n
    m=reach_model(p.name.split('-')[0],device)
    def tensor(x):return torch.as_tensor(x,device=device)
    k,e=np.nonzero(a.ok & np.roll(a.ok,1,axis=0) & (a.ticks[:,None]<a.contact[None]))
    assert k.min()>=5
    hs=np.array([15,30,45])
    assert (hs*.02==np.array([.3,.6,.9])).all()
    print('Comparing',p.name,len(k),'states')
    stats=[];tests=[];out={}
    for i in range(0,len(k),384):
        r,j=k[i:i+384],e[i:i+384]
        rows=np.arange(len(r))
        tr=a.ticks[r,None]+hs
        end=np.minimum(tr,len(a.low))-1
        known=tr<a.contact[j,None]
        distant=tr<a.far[j,None]
        s=tensor(a.state[r,j]);off=tensor(a.grasps[j%45])
        base=tensor(a.base[r,j]);o,y=query_frame(base[:,:3],base[:,3:7],a.offset)
        rot=quat_to_matrix(base[:,3:])
        hist=r[:,None]+np.arange(-5,1)
        time=tensor(a.measuretime[hist,j[:,None]])
        obj=tensor(a.obj[hist,j[:,None]])
        rel=tensor(a.relative[hist,j[:,None]])
        horizon=tuple(hs*.02)
        pred,_=predict(obj[:,1:],time[:,1:],horizon)
        past,mu=predict(obj[:,:5],time[:,:5],horizon,time[:,-1]-time[:,-2])
        arm,_=predict(rel[:,1:],time[:,1:],horizon)
        saved=tensor(a.forecast[r,j])
        frozen=from_arm(saved,o,rot)
        gt=tensor(a.low[end,j[:,None],:7])
        hold=obj[:,-1:, :].expand_as(gt)
        dt=(time[:,-1]-time[:,-2]).float()
        v=(obj[:,-1,:3]-obj[:,-2,:3])/dt[:,None]
        cv=hold.clone()
        cv[:,:,:3]+=v[:,None]*tensor(hs*.02).float()[None,:,None]
        def times(z):
            return tquery(m,s,o,y,off,z)[0]
        priv=tensor(a.priv[r,j])
        true0=times(priv).amin(-1)
        tau=intercept_time(.3*torch.arange(16,device=device)[None,:]-true0,
                           .3*torch.arange(16,device=device),8.)
        check_time=(tau-tensor(a.tau[r,j])).abs()
        p0=from_arm(rel[:,-1:],o,rot)
        tests.append([x.max().item() for x in [check_time,(p0[:,0,:3]-obj[:,-1,:3]).abs(),
                      (arm[:,:,:3]-saved[:,:,:3]).abs(),
                      (quat_to_matrix(arm[:,:,3:])-quat_to_matrix(saved[:,:,3:])).abs(),
                      (tensor(a.low[a.ticks[r]-1,j,:3])-obj[:,-1,:3]).abs()]])
        data=dict(k=r,e=j,known=known,far=distant,tau=tau,t0=true0[:,0],dt=dt,
                  d=tensor(a.distance[r,j]),speed=v.norm(dim=-1),
                  innovation=(obj[:,-1,:3]-mu[:,:3]).norm(dim=-1))
        # All variants share a candidate when measuring the cost of a revision.
        Tprev=times(past)
        ids=Tprev.argmin(-1,keepdim=True)
        for key,z in dict(gt=gt,ekf=pred,prev=past,cv=cv,naive=frozen,hold=hold,priv=priv[:,1:4]).items():
            t=Tprev if key=='prev' else times(z)
            data[key]=t.amin(-1)
            data[key+'_same']=t.gather(-1,ids).squeeze(-1)
            data[key+'_xyz']=(z[...,:3]-gt[...,:3]).norm(dim=-1)
        for key,val in data.items():
            out.setdefault(key,[]).append(val if isinstance(val,np.ndarray) else val.cpu().numpy())
    out={key:np.concatenate(vals) for key,vals in out.items()}
    errors=np.max(tests,axis=0)
    print('max errors (tau, W, EKF pos, EKF rot, time align)',errors)
    if not np.all(errors<np.array([.002,.0001,.0001,.0004,.0001])):
        raise RuntimeError('check timing and alignment')
    np.savez(p/'diag.npz',**out,checks=errors)
    summary(out)

def summary(o):
    h=np.array([.3,.6,.9])
    for key,mask in [('all',o['known']),('far',o['far']),
                     ('critical',o['known']&(abs(o['prev']-h)<.2)),
                     ('changed',o['known']&np.isin(o['k'],[9,10,17,18])[:,None])]:
        if not mask.any():continue
        print(key,mask.sum(),'mean errors by method (cm, ms, sign miss %)')
        for v in ['ekf','cv','prev','hold','priv','naive']:
            print(v,*[np.round(k[mask].mean(),2) for k in [o[v+'_xyz']*100,abs(o[v]-o['gt'])*1000,((o[v]<=h)!=(o['gt']<=h))*100]])
    print('coverage above force cutoff by h',o['known'].sum(0))
    print('pre-15cm',o['far'].sum(0))

if __name__=='__main__':
    torch.set_num_threads(int(os.environ.get('REPLAY_THREADS','3')))
    for p in sys.argv[1:]:compare(Path(p),os.getenv('REPLAY_DEVICE','cpu'))

