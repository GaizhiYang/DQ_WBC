"""Exploratory cross-fitted marginal value of waiting rules under block randomization.
Only pre-action covariates enter the model. No treatment or policy effect claims
across checkpoint pairs. See value_design.txt.
"""
import sys,csv
from pathlib import Path
from paired import read,save,HERE,np,col,deadline

def predict(x,train,arm,y,valid):
    mean=x[train].mean(0)
    sd=x[train].std(0)
    assert sd.min()>1.e-9
    xx=(x-mean)/sd
    ii=train&arm
    design=xx[ii]
    xbar=design.mean(0)
    ybar=y[ii].mean(0)
    design=design-xbar
    coef=np.linalg.solve(design.T@design+50*np.eye(x.shape[1]),design.T@(y[ii]-ybar))
    return np.clip(ybar+(xx[valid]-xbar)@coef,0,1)

def study(model,folds):
    a=read('trial',model)
    r=a['r']
    n=len(r)
    fold=np.array([folds[o] for o in a['obj']])
    assert n==4320 and len(set(fold))==11
    w=col(r,'random_wait',int).astype(bool)
    event=col(r,'fired',int).astype(bool)
    y=np.column_stack([a['s'],deadline(a['h'],6)]).astype(float)
    fields=['before_step_s','origin_m','nearest_m','width_m','previous','proposal',
            'relative_mps','vx_EE','vy_EE','vz_EE']
    x=np.column_stack([col(r,'trigger_'+s) for s in fields])
    assert np.array_equal(np.isfinite(x).all(1),event)
    mu=np.full((2,n,2),np.nan)
    for ff in sorted(set(fold)):
        train=event&(fold!=ff)
        valid=event&(fold==ff)
        assert not set(a['obj'][train])&set(a['obj'][valid])
        for i,z in enumerate([~w,w]):
            mu[i,valid]=predict(x,train,z,y,valid)
    assert np.isfinite(mu[:,event]).all()
    # No intervention ever takes place on episodes without a trigger.
    # Their causal difference is zero under no cross-environment interference.
    mu[:,~event]=0.
    adv=mu[1]-mu[0]
    influence=adv+2*w[:,None]*(y-mu[1])-2*(~w)[:,None]*(y-mu[0])
    anchor=2*(2*w[:,None].astype(float)-1)*(y-1.)
    aa=np.array([y[w,0].mean()-y[~w,0].mean(),y[w,1].mean()-y[~w,1].mean()])
    assert np.allclose(aa,anchor.mean(0))
    rules={'original':np.zeros(n,bool),'wait':event,'relative_ge_015':x[:,6]>=.15,
           'distance_ge_003':x[:,2]>=.03,'gain_gt_0':adv[:,0]>0.,'gain_gt_003':adv[:,0]>.03}
    out=[];detail=[]
    for rule,action in rules.items():
        assert not (action&~event).any()
        for name,k in [('final',0),('by6',1)]:
            def summary(sub):
                mask=action&sub
                return dict(model=model,rule=rule,outcome=name,n=int(sub.sum()),would_wait=int(mask.sum()),
                   wait_fraction=mask.sum()/sub.sum(),treated=int((mask&w).sum()),original=int((mask&~w).sum()),
                   expected_pp=100.*(adv[mask,k].sum()/sub.sum()),aipw_pp=100.*(influence[mask,k].sum()/sub.sum()),
                   ipw_centered_pp=100.*(anchor[mask,k].sum()/sub.sum()))
            total=summary(np.ones(n,bool))
            out.append(total)
            per=[]
            for g in sorted(set(fold)):per.append(dict(fold=g,**summary(fold==g)))
            assert abs(sum(z['aipw_pp']*z['n'] for z in per)/n-total['aipw_pp'])<1e-9
            detail.extend(per)
    return out,detail

def main(out):
    folds={r['object']:int(r['fold']) for r in csv.DictReader((HERE/'families.csv').open())}
    results=[];details=[]
    for m in ('I30','B30'):
        r,d=study(m,folds)
        results.extend(r)
        details.extend(d)
    save(out/'trial_value.csv',results)
    save(out/'trial_value_folds.csv',details)
    for z in results:
        print(z['model'],z['rule'],z['outcome'],z['would_wait'],'pred %.3f AIPW %.3f centered %.3f'%
              (z['expected_pp'],z['aipw_pp'],z['ipw_centered_pp']))
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
