"""First hitting time of the *moving* set of grasp points. No delayed
trajectories used in fitting the seven-bin head. Held-out interventions
are an independent physical check on a nominal 150 ms shift of the CDF.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from student import from_log, INITS, encoder, write_csv
from physical import TRAIN, sample_path, report
from pause import labels, qstats, concatenate
from replay import load, candidates
from evidence import cluster
# The low-level recorder samples at 20ms. 0.15s covers ticks 1..7.
LIMITS=torch.tensor([7,15,22,30,37,45])
TESTS=['range','history','relative_cv','relative_ekf','t_only','relative_t0',
       'relative_dist','relative_cvclock','relative_ekfclock','relative_ekf_dist']
GROUPS={'range':(), 'history':(0,), 'relative_cv':(0,1),'relative_ekf':(0,2),
        't_only':(3,), 'relative_t0':(0,2,4),'relative_dist':(0,2,5),
        'relative_cvclock':(0,2,6),'relative_ekfclock':(0,2,3),
        'relative_ekf_dist':(0,2,3,5)}
def arrival_class(dt_ticks):
    return (dt_ticks[...,None]>LIMITS.to(dt_ticks.device)).long().sum(-1)
def by_deadline(prob):
    cdf=prob.cumsum(-1)
    return cdf[...,1:6:2],prob[...,1:6:2]
@torch.no_grad()
def one(p,case,seed,train,extras=False):
    # Paired interventions never enter the training feature reader.
    # Training uses every eligible row in the normal command trajectories.
    d=from_log(p,case,seed,ordinary_only=True)
    path=sample_path(p,case,seed)
    a=load(path)
    with np.load(path/'diag.npz') as curr:
        e=curr['e'];k=curr['k']
    y=labels(a)['cand5'][e]-a.ticks[k]
    # After an earlier encounter the event is in the past.
    use=np.flatnonzero(y>0)
    t=torch.as_tensor
    hist=d['all_x'][:,0,1:d['width']]
    f=d['all_x'][:,:,d['width']:].flatten(1)
    # Same relative arm frame as the actor. A simple linear extrapolation
    # holds orientation, uses the last measured relative displacement and dt.
    arm=t(a.relative[k,e]);prev=t(a.relative[k-1,e])
    horizons=arm.new_tensor([.3,.6,.9])
    dt=t((a.measuretime[k,e]-a.measuretime[k-1,e])).float()
    v=(arm[:,:3]-prev[:,:3])/dt[:,None]
    cv=arm[:,None].expand(-1,3,-1).clone()
    cv[:,:,:3]+=v[:,None]*horizons[None,:,None]
    ee=hist[:,12:15] # distance x3, current x3, differences x6, EE position x3
    assert (arm[:,:3]-ee-hist[:,3:6]).abs().max()<1.e-5
    sep=cv[:,:,:3]-ee[:,None]
    dc=(candidates(cv,t(a.grasps[e%45]))-ee[:,None,None]).norm(dim=-1).amin(-1)
    cf=torch.cat((sep,sep.norm(dim=-1,keepdim=True),dc[:,:,None]),-1).flatten(1)
    clocks=[d['targets'][b][:,:,0] for b in ('slack','static_clock','distance_clock','cv_clock')]
    # Reserve equal width in all conditions.
    inputs=[hist,cf,f,*clocks]
    groups=torch.repeat_interleave(torch.arange(len(inputs)),torch.tensor([x.shape[1] for x in inputs]))
    x=torch.cat(inputs,-1)
    if extras:
        # Extra fields are used by transfer.py to form equal-width controls.
        # The binary outcome is a training label only, *never* an input.
        ok=t([r['success']=='True' for r in a.rec])[e]
        x=torch.cat((x,d['targets']['cv_distance_clock'][:,:,0]),-1)
    if train:
        cls=arrival_class(t(y[use]))
        if extras:cls=torch.stack((cls,ok[use].long()),dim=-1)
        return x[use],groups,cls,np.full(len(use),case)
    pair=dict(np.load(p/(case+'-'+str(seed)+'-12-pause')/'effect.npz'))
    r=pair['idx']
    assert np.array_equal(y[r],pair['cand5_t0'])
    # A single test pair in cart-hard already entered at the trigger tick.
    fresh=y[r]>0
    pair={key:val[fresh] for key,val in pair.items()}
    r=r[fresh]
    return x[r],groups,arrival_class(t(y[r])),dict(case=np.full(len(r),case),obj=e[r]%45,
           e=e[r],t0=pair['cand5_t0'],t1=pair['cand5_t1'],loss=pair['cand5_loss'],
           s0=pair['s0'],s1=pair['s1'],dt=pair['dt'],distance=pair['distance'])
def data(p,seed,train,extras=False):
    trials=[one(p,case,seed,train,extras) for case in TRAIN]
    return (torch.cat([v[0] for v in trials]),trials[0][1],torch.cat([v[2] for v in trials]),
            np.concatenate([v[3] for v in trials]) if train else concatenate([v[3] for v in trials]))
def fit(x,y,z,epochs=24,seeds=INITS):
    mu=x.mean(0);sd=x.std(0).clamp_min(.001)
    x=((x-mu)/sd).clamp(-6,6);z=((z-mu)/sd).clamp(-6,6)
    outputs=[]
    for seed in seeds:
        torch.manual_seed(seed)
        net=nn.Sequential(encoder(x.shape[-1]),nn.Linear(16,7))
        optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005)
        for ep in range(epochs):
            for ix in torch.randperm(len(x)).split(1024):
                optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.cross_entropy(net(x[ix]),y[ix])
                loss.backward()
                optimizer.step()
        with torch.no_grad():outputs.append(net(z).softmax(-1))
    return torch.stack(outputs).mean(0)
def info(d,prob,tag,slice_name='all',ix=None,regime='mixed'):
    ix=np.ones(len(prob),bool) if ix is None else ix
    p=prob[ix]
    arrived,critical=by_deadline(p)
    gt=d['t0'][ix,None]<=np.array([15,30,45])
    late=d['loss'][ix]
    y=arrival_class(torch.as_tensor(d['t0'][ix])).numpy()
    p=p.numpy()
    f=arrived.numpy();q=critical.numpy()
    return dict(train=regime,name=tag,case=slice_name,n=len(p),
        logloss=-np.log(p[np.arange(len(p)),y].clip(1.e-8)).mean(),
        arrival_brier=((f-gt)**2).mean(),arrival_auc=qstats(gt,f),
        lost_auc=qstats(late,q),lost_within_h=np.mean([qstats(late[:,j],q[:,j]) for j in range(3)]),
        lost_brier=((q-(late>0))**2).mean(),avg_pred=q.mean(),avg_loss=(late>0).mean())
def plan(p,dest,test_seed=38137):
    x,g,y,domain=data(p,38101,True)
    z,g2,lab,d=data(p,test_seed,False)
    assert torch.equal(g,g2)
    print('ordinary states',len(x),'test',len(z),'input',x.shape,'histogram',torch.bincount(y),flush=True)
    rows=[];pred={}
    for name in TESTS:
        keep=(g[:,None]==torch.tensor(GROUPS[name])[None]).any(1)
        if name=='range':keep[:3]=True
        probs=fit(x*keep,y,z*keep)
        pred[name]=probs.numpy()
        row=info(d,probs,name)
        print(name,*[round(row[k],5) for k in ('arrival_brier','lost_auc','lost_within_h','lost_brier')],flush=True)
        rows.append(row)
        for case in TRAIN:rows.append(info(d,probs,name,case,d['case']==case))
    # Same nominal split by target type; no delayed examples in any fit.
    for held in ('switch','hard'):
        case='w2-switch' if held=='switch' else 'cart-hard'
        use=np.isin(domain,['w2-belt','cart-cart'])
        for name in ('history','relative_cv','relative_ekf','relative_dist','relative_ekfclock'):
            keep=(g[:,None]==torch.tensor(GROUPS[name])[None]).any(1)
            key='base_only_'+name
            if key not in pred:pred[key]=fit(x[use]*keep,y[use],z*keep).numpy()
            rows.append(info(d,torch.as_tensor(pred[key]),name,case,d['case']==case,'base_only'))
    write_csv(dest/'passage.csv',rows)
    np.savez_compressed(p/('passage_%d.npz'%test_seed),**pred,**d)
    diffs=[]
    obj=d['obj']
    for key,refs in [('relative_ekf',['history','relative_cv','range']),
                     ('relative_ekfclock',['relative_ekf','relative_dist','relative_cvclock','relative_t0']),
                     ('relative_ekf_dist',['relative_ekf','relative_dist','relative_ekfclock'])]:
        for target in ('arrival','lost'):
            def err(name):
                f,q=by_deadline(torch.as_tensor(pred[name]))
                vals=(f.numpy()-(d['t0'][:,None]<=np.array([15,30,45]))) if target=='arrival' else (q.numpy()-(d['loss']>0))
                return np.mean(vals**2,axis=-1)
            for ref in refs:
                diff=err(key)-err(ref)
                avg,l,h=cluster(np.bincount(obj,weights=diff,minlength=45),np.bincount(obj,minlength=45))
                diffs.append(dict(metric=target,method=key,reference=ref,brier_diff=avg,lo=l,hi=h))
    write_csv(dest/'passage_delta.csv',diffs)
if __name__=='__main__':
    torch.set_num_threads(2)
    ap=argparse.ArgumentParser()
    ap.add_argument('p',type=Path);ap.add_argument('dest',type=Path)
    ap.add_argument('--test_seed',type=int,default=38137)
    args=ap.parse_args()
    plan(args.p,args.dest,args.test_seed)
