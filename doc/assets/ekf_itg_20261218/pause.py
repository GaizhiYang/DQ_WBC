"""A single randomized distance trigger per episode. Measure the physical
response to a single suppressed arm increment and zero base commands. Ground
truth endpoint, evaluation-only interventions; no T used to select triggers.
"""
from pathlib import Path
import torch,os,sys,math
import numpy as np
from window import pack,assess,load_models,TRAIN
from replay import load,quat_to_matrix,write_csv
from fuse import TICKS
def labels(a):
    d=np.linalg.norm(a.low[:,:,:3]-a.low[:,:,7:10],axis=-1)
    def first(m):
        q=(np.arange(len(d))[:,None]+1<=a.stop[None,:]) & m
        return np.where(q.any(0),q.argmax(0)+1,10**6)
    # All 30 candidate positions are held in the object frame. Transform
    # the end-effector instead of expanding the entire world-pose history.
    near=torch.zeros(d.shape)
    for i in range(0,len(a.low),50):
        obs=torch.from_numpy(a.low[i:i+50])
        rot=quat_to_matrix(obs[...,3:7])
        x=(rot.transpose(-1,-2)@(obs[...,7:10]-obs[...,:3]).unsqueeze(-1)).squeeze(-1)
        off=torch.from_numpy(a.grasps[np.arange(a.n)%45])
        near[i:i+50]=(x[:,:,None,:]-off[None,:,:,:]).norm(dim=-1).amin(-1)
    return dict(obj15=first(d<.15),obj10=first(d<.10),cand5=first(near.numpy()<.05),
                lift=np.array([int(round(float(r['first_lift_s'])/.02)) if r['first_lift_s'] else 10**6 for r in a.rec]))
def initcheck(a,b):
    assert a.names.tolist()==b.names.tolist()
    assert np.array_equal(a.ticks[:min(len(a.ticks),len(b.ticks))],b.ticks[:min(len(a.ticks),len(b.ticks))])
    return max(np.max(np.abs(getattr(a,key)[0]-getattr(b,key)[0])).item()
                for key in ('obj','state','ee','base','relative','priv'))
def success(a):
    return np.array([r['success']=='True' for r in a.rec])
def totals(p,q,a=None,b=None):
    a=load(p) if a is None else a
    b=load(q) if b is None else b
    err=initcheck(a,b)
    s,t=success(a),success(b)
    u,v=[np.array([r['ever_lifted']=='True' for r in obj.rec]) for obj in (a,b)]
    return dict(ref=p.name,other=q.name,n=a.n,init_max=err,
            ref_lift=int(u.sum()),alt_lift=int(v.sum()),
            ref_ok=int(s.sum()),alt_ok=int(t.sum()),lost=int((s & ~t).sum()),gained=int((t & ~s).sum()))
def to_np(x):return x.detach().cpu().numpy()
def pause_data(p,path,models):
    pair=path.parent/(path.name[:-4]+'pause')
    a=load(path);b=load(pair)
    sums=totals(path,pair,a,b)
    e=np.arange(a.n);k=b.when
    # Stop at the first eligible state, no choice based on outcome.
    x=np.linalg.norm(a.ee-a.obj[:,:,:3],axis=2)
    found=((x<=b.threshold[None,:])&a.pre&(np.arange(len(x))[:,None]>=5))
    eligible=found.any(0)
    kt=found.argmax(0)
    match=eligible&(kt==k)
    assert np.all(kt[match]<a.steps[match])
    eq0=initcheck(a,b)
    assert eq0<.0001,eq0
    # Simulations are batched. Report and remove any pre-intervention drift
    # at the instant of intervention from the conditional analysis only.
    idx=np.where(match)[0]
    drift=np.full(a.n,np.inf)
    drift[idx]=np.maximum.reduce([np.max(np.abs(getattr(a,key)[kt[idx],idx]-getattr(b,key)[kt[idx],idx]),-1)
               for key in ('state','obj','ee','base','relative')])
    ok=match&(drift<1.e-4)
    sums.update(eligible=int(eligible.sum()),matched_k=int(match.sum()),matched=int(ok.sum()),max_drift=float(drift[idx].max()))
    print(sums,flush=True)
    il,ir=labels(a),labels(b)
    d=pack(path)
    est=assess(d,models)
    tab=np.full(a.pre.shape,-1,dtype=int)
    tab[to_np(d['k']),to_np(d['e'])]=np.arange(len(d['k']))
    ix=tab[kt,e]
    sums['risk_available']=int((ok&(ix>=0)).sum())
    valid=ok&(ix>=0)
    ii=ix[valid];ee=e[valid];kk=kt[valid]
    # Input-only risk predictions from current and past states. We keep
    # events after the intervention even if a contact truncates the forecast label.
    ticks=a.ticks[kk]
    dl=ticks[:,None]+TICKS
    z=dict(e=ee,k=kk,obj=ee%45,idx=ii,clock=ticks,dt=a.ticks[kk+1]-ticks,
           distance=x[kk,ee],thresh=b.threshold[ee],s0=success(a)[ee],s1=success(b)[ee])
    for target in il:
        z[target+'_t0']=il[target][ee]-ticks
        z[target+'_t1']=ir[target][ee]-ticks
        z[target+'_y0']=(il[target][ee,None]<=dl).astype(int)
        z[target+'_y1']=(ir[target][ee,None]<=dl).astype(int)
        z[target+'_loss']=z[target+'_y0']-z[target+'_y1']
    for name,score in est.items():
        z['u_'+name]=to_np(score[ii,:,1])
        z['q_'+name]=to_np(1.-score[ii,:,0])
    for name in ('ekf','fast','prev','cv'):
        z['m_'+name]=to_np(d['m_'+name][ii])
        z['r_'+name]=to_np(d['r_'+name][ii])
    # Physical paired actions as actually executed.
    z.update(command_0=a.action[kk+1,ee],command_1=b.action[kk+1,ee])
    np.savez(pair/'effect.npz',**z)
    return sums,z


def pack_runs(p,paths,save=None):
    models=load_models(p)
    runs=[];values=[]
    for path in paths:
        if not (path.parent/(path.name[:-4]+'pause')/'pass').exists():continue
        row,z=pause_data(p,path,models)
        runs.append(row)
        values.append(z)
    if save and runs:write_csv(save,runs)
    return runs,values

def qstats(y,x):
    # Ties are assigned the average rank. AUC uses a binary, positive-harm event.
    from scipy.stats import rankdata
    hit=(y>0).ravel();n=hit.sum()
    auc=(rankdata(x.ravel())[hit].sum()-n*(n+1)/2)/(n*(len(hit)-n)) if 0<n<len(hit) else float('nan')
    return auc

def effect_table(z):
    rows=[]
    for kind in ['cand5','obj15','obj10','lift']:
        loss=z[kind+'_loss']
        for key in ['point','fast','static','kin','norev','full']:
            a=z['u_'+key]
            for j,h in enumerate([.3,.6,.9,0]):
                x=a[:,j] if j<3 else a.ravel()
                y=loss[:,j] if j<3 else loss.ravel()
                auc=qstats(y,x)
                for name,mask in [('all',x>=0),('low',x<.2),('mid',(x>=.2)&(x<.8)),('high',x>=.8),('above',x>=.5),('below',x<.5)]:
                    if not mask.any():continue
                    yy=y[mask]
                    rows.append(dict(label=kind,method=key,h=h,bin=name,n=len(yy),score=x[mask].mean(),
                                     lost=int((yy>0).sum()),gained=int((yy<0).sum()),net=yy.mean(),
                                     harm_rate=(yy>0).mean(),auc=auc))
    return rows

def concatenate(values):
    return {k:np.concatenate([v[k] for v in values]) for k in values[0]}
def print_stats(z):
    print('n',len(z['e']))
    tbl=effect_table(z)
    for key in ('cand5','obj10','obj15','lift'):
        y=z[key+'_loss']
        print(key,'missed',np.sum(y>0,axis=0),'gained',np.sum(y<0,axis=0))
        for tag in ('low','high','above','below'):
            l=[r for r in tbl if r['label']==key and r['h']==0 and r['method']=='full' and r['bin']==tag]
            if l:print(tag,l[0]['n'],round(l[0]['net'],3),end=' ')
        print(' AUC',[(r['method'],round(r['auc'],3)) for r in tbl if r['label']==key and r['h']==0 and r['bin']=='all'])
    return tbl

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('p',type=Path)
    ap.add_argument('paths',nargs='+',type=Path)
    ap.add_argument('--save',type=Path)
    ap.add_argument('--table',type=Path)
    a=ap.parse_args()
    torch.set_num_threads(2)
    runs,vals=pack_runs(a.p,a.paths,a.save)
    if vals:
        tbl=print_stats(concatenate(vals))
        if a.table:write_csv(a.table,tbl)

