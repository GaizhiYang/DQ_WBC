"""Test a short-horizon loss forecast against *real movements in simulation*,
independent of the reach-time proxy. Same architectures and fitted budget.
No agent or environment reads the outcome or future while acting."""
import os,sys,torch,argparse
from pathlib import Path
import numpy as np
import torch.nn as nn
from replay import (load,reach_model,query_frame,tquery,candidates,write_csv,
                    quat_to_matrix,to_query_frame)
from fuse import HS,forecast,TICKS
from pause import concatenate,qstats
from window import TRAIN
VARIANTS=['h','range','current_T','geom','ekf_T','fast_T','both_T','T_rev','geom_state','geom_T','geom_full','geom_Tnow','geom_fast']
def sample_path(p,case,seed):
    return Path(p)/(case+'-'+str(seed)+'-12-read')
def effect_path(p,case,seed):
    return Path(p)/(case+'-'+str(seed)+'-12-pause')/'effect.npz'
def stackh(x):return x[:,None,:].expand(-1,3,-1)
def as3(x):return x.unsqueeze(-1)
def mag(x):return x.norm(dim=-1,keepdim=True)
@torch.no_grad()
def encode(p,case,seed):
    path=sample_path(p,case,seed)
    a=load(path)
    d=dict(np.load(effect_path(p,case,seed)))
    r,j=d['k'],d['e']
    m=reach_model(case.split('-')[0],'cpu')
    f=torch.as_tensor
    s=f(a.state[r,j]);offs=f(a.grasps[j%45])
    o,y=query_frame(f(a.base[r,j,:3]),f(a.base[r,j,3:]),a.offset)
    hist=r[:,None]+np.arange(-5,1)
    times=f(a.measuretime[hist,j[:,None]])
    meas=f(a.obj[hist,j[:,None]])
    z,mu,v=forecast(meas,times)
    h=f(np.tile(HS,(len(r),1))).float()
    # Current range, finite difference and geometrically closest grasp,
    # independent of any learned timing model.
    ee_prev=f(a.ee[r-1,j])
    ee=f(a.ee[r,j])
    obj=meas[:,-1,:3]
    d0=mag(ee-obj)
    d1=mag(ee_prev-meas[:,-2,:3])
    dt=(times[:,-1]-times[:,-2]).float()[:,None]
    closing=(d1-d0)/dt
    now=meas[:,-1:, :]
    tc,gg=tquery(m,s,o,y,offs,now)
    t0=tc.amin(-1)
    sep=gg[:,0]-s[:,None,:3]
    g0=sep.norm(dim=-1).amin(-1,keepdim=True)
    cur=to_query_frame(obj,o,y)-s[:,:3]
    prev=to_query_frame(meas[:,-2,:3],o,y)-to_query_frame(ee_prev,o,y)
    relv=(cur-prev)/dt
    eevel=(s[:,:3]-to_query_frame(ee_prev,o,y))/dt
    geo=[stackh(v0) for v0 in (g0,cur,relv,eevel)]
    nxt={}
    for key in ('ekf','fast','prev'):
        t,g=tquery(m,s,o,y,offs,z[key])
        nxt[key]=h-t.amin(-1)
        assert torch.max(torch.abs(nxt[key]-f(d['m_'+key])))<.00025
        vec=to_query_frame(z[key][...,:3],o,y)-s[:,None,:3]
        geo.extend([mag(vec),vec,(g-s[:,None,None,:3]).norm(dim=-1).amin(-1,keepdim=True)])
    # No raw actor logits or commanded action after t are included.
    # Reserve identically wide tensors in all ablations; unused channels = 0.
    range_now=stackh(torch.cat((d0,closing),dim=-1))
    tc=as3(h-t0)
    me,mf,mp=[nxt[v] for v in ('ekf','fast','prev')]
    def timing(z):return torch.stack((z,z.cummax(1).values),dim=-1)
    t_rev=torch.stack((me-mp,mf-me,f(d['u_full']),f(d['q_full'])),dim=-1)
    xs=[as3(h),range_now,torch.cat(geo,dim=-1),tc,timing(me),timing(mf),
        timing(mp),t_rev,stackh(s)]
    return dict(x=torch.cat(xs,dim=-1),groups=torch.repeat_interleave(
                    torch.arange(len(xs)),torch.tensor([x.shape[-1] for x in xs])),out=d)

def group_for(key):
    G={'h':[0],'range':[0,1],'current_T':[0,1,3],
       'geom':[0,1,2],'ekf_T':[0,1,3,4],'fast_T':[0,1,3,5],
       'both_T':[0,1,3,4,5],'T_rev':[0,1,3,4,5,6,7],
       'geom_state':[0,1,2,8],'geom_T':[0,1,2,3,4],
       'geom_full':[0,1,2,3,4,5,6,7],'geom_Tnow':[0,1,2,3],
       'geom_fast':[0,1,2,3,5]}
    return G[key]
def ds_encoded(p,cases,seed):
    parts=[encode(p,case,seed) for case in cases]
    y=concatenate([z['out'] for z in parts])
    y['case']=np.concatenate([np.full(len(z['out']['e']),case) for case,z in zip(cases,parts)])
    return torch.cat([z['x'] for z in parts]),parts[0]['groups'],y

def fit1(x,y,z,runs=(99,199,299),epochs=32):
    # Estimate expected cost with a three-class distribution over
    # harmful, neutral and helpful outcomes of a single withheld command.
    mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.002)
    x=((x-mu)/sd).clamp(-6,6);z=((z-mu)/sd).clamp(-6,6)
    xx=x.flatten(0,1);yy=y.flatten()
    preds=[]
    for s in runs:
        torch.manual_seed(s)
        net=nn.Sequential(nn.Linear(xx.shape[-1],32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,3))
        opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.005)
        for ep in range(epochs):
            for ix in torch.randperm(len(xx)).split(512):
                logits=net(xx[ix])
                loss=nn.functional.cross_entropy(logits,yy[ix]+1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():preds.append(net(z).softmax(-1))
    return torch.stack(preds).mean(0).numpy()

def report(row,loss,x):
    harm=loss>0
    if x.ndim==3:score=x[:,:,2];net=x[:,:,2]-x[:,:,0]
    else:score=net=x
    return dict(**row,n=loss.size,rate=harm.mean(),gain=(loss<0).mean(),auc=qstats(loss,score),
           mse=np.mean((net-loss)**2),brier=np.mean((score-harm)**2),
           mean=float(score.mean()),mean_net=float(net.mean()),
           base_auc=np.mean([qstats(loss[:,j],score[:,j]) for j in range(3)]))
def run(p,cases,save,train_seed=38101,test_seed=38137,targets=('cand5','obj10','obj15')):
    x,ids,dev=ds_encoded(p,cases,train_seed)
    z,idx,test=ds_encoded(p,cases,test_seed)
    assert torch.equal(ids,idx)
    print('fit episodes',len(x),'test',len(z),'width',x.shape[-1])
    all_rows=[];outputs={}
    for target in targets:
        train_y=torch.as_tensor(dev[target+'_loss']).long()
        loss=test[target+'_loss']
        predictions={key:test['u_'+key] for key in ('point','static','full')}
        for key in VARIANTS:
            keep=(ids[:,None]==torch.tensor(group_for(key))[None]).any(dim=1).float()
            pred=fit1(x*keep,train_y,z*keep)
            predictions[key]=pred
        for name,pr in predictions.items():
            outputs[target+'_'+name]=pr
            for case in ['all']+list(cases):
                sl=np.ones(len(loss),bool) if case=='all' else test['case']==case
                row=report(dict(label=target,model=name,case=case),loss[sl],pr[sl])
                all_rows.append(row)
                if case=='all':print(target,name,*[round(row[k],4) for k in ('auc','base_auc','brier','mse')],flush=True)
    if save:write_csv(save,all_rows)
    np.savez(p/('physical_%s.npz'%test_seed),**outputs,**{k:test[k] for k in ('obj','case','e','k','distance','cand5_loss','obj10_loss','obj15_loss','s0','s1')})
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('p',type=Path)
    parser.add_argument('--cases',nargs='+',default=TRAIN)
    parser.add_argument('--save',type=Path)
    parser.add_argument('--test_seed',type=int,default=38137)
    parser.add_argument('--targets',nargs='+',default=['cand5','obj10','obj15'])
    a=parser.parse_args()
    torch.set_num_threads(2)
    run(a.p,a.cases,a.save,38101,a.test_seed,a.targets)

