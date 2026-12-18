"""Cheap test of a distance-dependent forecast rule on frozen ITG trajectories.
Development seeds 26517 (fit) and 28181 (exploration). Seed 31907 reserved for a
new natural-speed comparison after the formulas and bandwidth were fixed.
This targets observed candidate entry, not optimal time, reward or policy quality.
"""
from pathlib import Path
import numpy as np
from analyse import load,output,MAIN

def main():
    raw=load('timing_inputs')
    cal=raw[MAIN,26517,20000,'natural','I']
    def select(x):
        return x[np.isfinite(x['y05'])&(x['y05']<=4.5)]
    tr=select(cal)
    def coef(z):
        t=tr['y05']
        order=np.argsort(t/np.maximum(z,1.e-9))
        k=order[np.searchsorted(np.cumsum(z[order]),.5*z.sum())]
        return t[k]/z[k]
    params={k:coef(tr[k]) for k in ('d','ITG','T0','FIX','ONE','p70')}
    # Baseline using elapsed step and distance only; per-step affine regression.
    Ks=[4,8,12,16,20]
    def features(x,k):
        return np.column_stack([np.ones(len(x)),x['d']]+([x[k]] if k else []))
    models={}
    keys=['','T0','ITG','FIX','ONE','p70']
    for k in keys:
        for step in Ks:
            f=tr[tr['k']==step]
            models[step,k]=np.linalg.lstsq(features(f,k),f['y05'],rcond=None)[0]
    tables=[];thresholds=[]
    for (ver,seed,k,mode,m),allx in sorted(raw.items()):
        if ver!=MAIN or seed==26517:continue
        results={}; D=allx['d']*params['d']
        w=np.clip((allx['d']-1.)/.4,0,1)
        results['distance']=D
        for key in keys[1:]:
            z=allx[key]*params[key]
            results[key]=z
            results['switch_'+key]=(1-w)*D+w*z
        for key in keys:
            pred=np.zeros(len(allx))
            for step in Ks:
                j=allx['k']==step
                pred[j]=features(allx[j],key)@models[step,key]
            results['step_d'+('+'+key if key else '')]=np.maximum(pred,0)
        results['time_only']=np.array([np.median(tr['y05'][tr['k']==s]) for s in Ks])[allx['k']//4-1]
        for subset in ('observed','capped','held','obs03','obs10'):
            y=allx['y03' if subset=='obs03' else 'y10' if subset=='obs10' else 'y05']
            valid=np.isfinite(y)&(y<=4.5)
            if subset=='held':valid&=(allx['held']==1)
            if subset=='capped':
                y=np.where(valid,y,4.5);valid=np.ones_like(valid)
            target=y[valid];idx=allx['id'][valid];err={}
            for key,z in results.items():
                if subset=='capped':z=np.minimum(z,4.5)
                e=z[valid]-target
                err[key]=np.abs(e)
                tables.append(dict(seed=seed,case=mode,subset=subset,method=key,n=len(idx),episodes=np.unique(idx).size,
                                   mae=np.mean(abs(e)),bias=np.mean(e),rmse=np.sqrt(np.mean(e**2))))
            if subset=='observed':
                for left,right in [('switch_ITG','distance'),('switch_ITG','switch_ONE'),('switch_ITG','switch_p70'),
                                   ('step_d+ITG','step_d'),('step_d+ITG','step_d+ONE'),('step_d+ITG','step_d+p70')]:
                    delta=err[left]-err[right]
                    total=np.bincount(idx,weights=delta);n=np.bincount(idx)
                    bb=[];rng=np.random.default_rng(1218)
                    for _ in range(20):
                        ids=rng.integers(0,len(total),size=(100,len(total)))
                        bb.extend(total[ids].sum(1)/n[ids].sum(1))
                    thresholds.append(dict(seed=seed,case=mode,first=left,second=right,n=len(idx),diff=np.mean(delta),
                                           lo=np.quantile(bb,.025),hi=np.quantile(bb,.975)))
    output('gate.csv',tables);output('gate_differences.csv',thresholds)
if __name__=='__main__':main()

