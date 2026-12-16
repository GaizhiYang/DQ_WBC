"""Compare alternative reference motions using matched query states.
Every loss in a contrast is evaluated on the same two valid endpoints.
A wave-object stratified bootstrap resamples whole episode trajectories.
"""
from pathlib import Path
import sys
import numpy as np
from paired import HERE,save,col
from envelope import split_data,hard,lower
from calibrate import step_delta

def audit(z):
    x=z['motion_record']
    assert x.shape==(6,1440,13)
    assert np.isfinite(x).all()
    assert np.allclose(np.linalg.norm(x[...,3:5],axis=-1),z['speed'],atol=1.e-6)
    assert np.allclose(x[...,5],z['rate'].reshape(6,-1),atol=1.e-6)
    assert np.max(abs(np.linalg.norm(x[...,9:13],axis=-1)-1))<1.e-3
    for k in ('keep','half','stop'):
        assert np.isfinite(z[k]).all() and np.min(z[k])>=0 and np.max(z[k])<=8
        assert np.max(abs(z[k][...,:2]-z['keep'][...,:2]))<.002
        assert np.max(abs(z[k][...,0]-z['cv'][...,0]))<.002
    assert np.max(abs(z['keep'][1::2]-z['cv'][1::2]))<.002
    assert np.max(abs(z['stop'][:, :, 5:]-z['stop'][:, :, 5:6]))<.002
def predictions(z,h,models):
    q=z['cv'].astype(float)
    t={k:models[k] for k in ['full','soft4','one','static','fixed06','cap09']}
    t['soft2']=lower(q,h,2.)
    t['soft8']=lower(q,h,8.)
    f={k:step_delta(v)-.01 for k,v in t.items()}
    f['half_weight']=f['full']*.5
    return f
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[];risks=[];contrasts=[];limits=[]
    eps=.15
    for group in ('standard','fresh','early','hard','cross43','away43','toward43','still','branch'):
        mk,h,z,models,ref,epi=split_data(group)
        pred=predictions(z,h,models)
        valid=z['valid'][::2]&z['valid'][1::2]
        gaps=(models['full']-models['soft4'])[::2]
        mark=gaps>=eps
        bywave=z['wave'][::2]
        paths={'native':ref}
        if group=='branch':
            audit(z)
            for k in ['keep','half','stop']:paths[k]=hard(z[k].astype(float),h)
        costs={}
        for name,target in paths.items():
            y=step_delta(target)-.01
            a=abs(pred['full']-y)
            b=abs(pred['soft4']-y)
            costs[name]=a-b
            for wave,which in [('all',valid),('0',valid&(bywave==0)),('1',valid&(bywave==1))]:
                for part,flag in [('all',which),('marked',which&mark),('other',which&~mark)]:
                    if not flag.any():continue
                    row=dict(split=group,reference=name,wave=wave,subset=part,pairs=int(flag.sum()),
                             episodes=int(flag.any(0).sum()),fraction=flag.sum()/which.sum(),
                             hard_mae=a[flag].mean(),soft4_mae=b[flag].mean(),
                             gain=(a-b)[flag].mean(),wins=int((a[flag]-b[flag]>1.e-8).sum()),
                             losses=int((b[flag]-a[flag]>1.e-8).sum()),
                             hard_share=(a[flag].sum()/a[which].sum() if a[which].sum()>1.e-8 else ''),
                             gain_share=((a-b)[flag].sum()/(a-b)[which].sum() if abs((a-b)[which].sum())>1.e-8 else ''))
                    risks.append(row)
                    if group=='branch':
                        for model,estimate in pred.items():
                            e=(estimate-y)[flag]
                            rows.append(dict(reference=name,wave=wave,subset=part,score=model,n=len(e),
                                mae=abs(e).mean(),bias=e.mean(),rmse=np.sqrt(np.mean(e**2)),p95=np.quantile(abs(e),.95),
                                signs=(np.sign(estimate[flag])==np.sign(y[flag])).mean()))
        if group!='branch':continue
        assert np.unique(col(epi['r'],'scene',int)).tolist()==[31871,31872]
        obj=epi['obj']
        strata=np.stack([np.flatnonzero((obj==k)&(bywave[0]==w)) for w in (0,1) for k in sorted(set(obj))])
        assert strata.shape==(90,16) and len(np.unique(strata))==1440
        parts={'all':valid,'marked':mark&valid,'other':(~mark)&valid}
        # Post hoc two-world bound. The predictor for each transition must
        # give the same number under both possible continuations.
        keep=step_delta(paths['keep'])-.01
        stop=step_delta(paths['stop'])-.01
        for part,mask in parts.items():
            a=keep[mask];b=stop[mask]
            bound=abs(a-b)/2.
            lo=np.minimum(a,b);hi=np.maximum(a,b)
            risk0=abs(pred['full'][mask]-a).mean()
            risk1=abs(pred['full'][mask]-b).mean()
            for label,score in pred.items():
                guess=score[mask]
                cost0=abs(guess-a)
                cost1=abs(guess-b)
                avg=(cost0+cost1)/2.
                excess=np.maximum(lo-guess,0.)+np.maximum(guess-hi,0.)
                assert np.allclose(avg-bound,excess,rtol=1.e-10,atol=1.e-12)
                delta0=risk0-cost0.mean()
                delta1=risk1-cost1.mean()
                pstar=-delta0/(delta1-delta0) if abs(delta0-delta1)>1.e-10 else None
                limits.append(dict(subset=part,model=label,n=len(a),bound=bound.mean(),balanced_mae=avg.mean(),
                    excess=excess.mean(),inside=np.mean(excess<1.e-8),opposite=int((a*b<0.).sum()),
                    opposite005=int(((a*b<0.)&(np.minimum(abs(a),abs(b))>.005)).sum()),
                    keep_mae=cost0.mean(),stop_mae=cost1.mean(),
                    crossing_with_hard=pstar if pstar is not None and 0<=pstar<=1 else ''))
        # Aggregate across anchors of each episode before resampling.
        numer=[];denom=[];labels=[]
        for key,d in list(costs.items())+[('stop-keep',costs['stop']-costs['keep'])]:
            for label,f in parts.items():
                labels.append((key,label))
                numer.append(np.where(f,d,0.).sum(0))
                denom.append(f.sum(0))
        x=np.stack(numer,axis=1)[strata.ravel()]
        n=np.stack(denom,axis=1)[strata.ravel()]
        rng=np.random.default_rng(287413);rep=6000
        samples=[]
        for _ in range(rep//200):
            w=rng.multinomial(16,np.full(16,1./16),size=(200,len(strata))).reshape(200,-1).astype(float)
            count=w@n
            assert count.min()>0
            samples.append((w@x)/count)
        boot=np.concatenate(samples,0)
        point=x.sum(0)/n.sum(0)
        def record(key,label,mu,values):
            a,b=np.quantile(values,[.025,.975])
            contrasts.append(dict(reference=key,contrast=label,mean_gain=mu,q025=a,q975=b,rep=rep))
        for j,(key,label) in enumerate(labels):
            record(key,label,point[j],boot[:,j])
            if label=='other':
                assert labels[j-1]==(key,'marked')
                record(key,'marked-other',point[j-1]-point[j],boot[:,j-1]-boot[:,j])
    save(out/'branch_limits.csv',limits)
    save(out/'branch_scores.csv',rows)
    save(out/'branch_contrasts.csv',contrasts)
    save(out/'branch_risk.csv',risks)
    for r in contrasts:
        if r['contrast'] in ('all','marked-other'):
            print(r['reference'],r['contrast'],np.round([1000*r[x] for x in ('mean_gain','q025','q975')],3))
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
