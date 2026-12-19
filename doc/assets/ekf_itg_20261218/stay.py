"""Stress test the event definition without changing the rollout.
Use the first *start* of a continuous 160ms stay with the SAME grasp index.
Regressors get no future or pause labels. Per-episode scores are at trigger.
"""
from pathlib import Path
import sys,torch,numpy as np
from transfer import pick
from passage import TRAIN,data,fit,info,arrival_class,by_deadline,write_csv,qstats,concatenate,cluster
from replay import load
from settle import events
TYPES=('r5_once','r3_once','r5_160ms','r3_160ms')
def ordered(p,case,seed,training):
    path=p/(case+'-'+str(seed)+'-12-read')
    a=load(path)
    if not (path/'settle.npz').exists():np.savez(path/'settle.npz',**events(a))
    with np.load(path/'settle.npz') as tab:o=dict(tab)
    if training:
        with np.load(path/'diag.npz') as d:
            k=d['k'];e=d['e']
        t=a.ticks[k]
        sel=o['r5_once'][e]>t
        return {key:(o[key][e]-t)[sel] for key in TYPES}
    alt=path.parent/(path.name[:-4]+'pause')
    with np.load(alt/'effect.npz') as d:
        e=d['e'];t=d['clock']
    sel=o['r5_once'][e]>t
    with np.load(alt/'settle.npz') as other:
        return {key:np.stack((o[key][e]-t,other[key][e]-t),1)[sel] for key in TYPES}
def run(p,dest,seeds):
    x,g,truth,domain=data(p,38101,True,True)
    y=concatenate([ordered(p,c,38101,True) for c in TRAIN])
    assert torch.equal(truth[:,0],arrival_class(torch.tensor(y['r5_once'])))
    held=[data(p,s,False,True) for s in seeds]
    z=torch.cat([v[0] for v in held])
    d=concatenate([v[-1] for v in held])
    split=np.concatenate([np.full(len(v[0]),s) for v,s in zip(held,seeds)])
    outcomes=concatenate([ordered(p,c,s,False) for s in seeds for c in TRAIN])
    assert np.array_equal(d['t0'],outcomes['r5_once'][:,0]) and np.array_equal(d['t1'],outcomes['r5_once'][:,1])
    cuts=[(str(s),split==s) for s in seeds]
    if len(seeds)>1:cuts.append(('pooled',split>0))
    rows=[];pred={};stats=[]
    for typ in TYPES:
        target=arrival_class(torch.tensor(y[typ]))
        times=outcomes[typ]
        gt=dict(d,t0=times[:,0],t1=times[:,1])
        a,b=(v[:,None]<=np.array([15,30,45]) for v in times.T)
        gt['loss']=a.astype(int)-b
        print(typ,torch.bincount(target).tolist(),flush=True)
        stored={}
        for name in ('rel','geometry','both','cv_both'):
            if typ=='r5_once' and (p/'transfer.npz').exists():
                with np.load(p/'transfer.npz') as f:
                    assert np.array_equal(f['seed'],split)
                    prob=torch.tensor(f[name])
            else:
                prob=fit(pick(x,name),target,pick(z,name))
            pred[typ+'_'+name]=prob.numpy()
            f,q=by_deadline(prob.numpy())
            stored[name]=((f-a)**2).mean(-1)
            for group,i in cuts:
                row=info(gt,prob,name,ix=i)
                risk=q[i].sum(-1)
                row.update(seed=group,event=typ,hold_proxy_auc=qstats(d['s0'][i],f[i,-1]),
                    hold_lost_auc=qstats(d['s0'][i]&~d['s1'][i],risk),
                    hold_given_entry=qstats(d['s0'][i&(d['t0']<=45)],f[i&(d['t0']<=45),-1]))
                rows.append(row)
        for group,i in cuts:
            for ref in ('rel','geometry','cv_both'):
                diff=(stored['both']-stored[ref])[i]
                ids=d['obj'][i]
                avg,lo,hi=cluster(np.bincount(ids,weights=diff,minlength=45),np.bincount(ids,minlength=45))
                stats.append(dict(seed=group,event=typ,reference=ref,arrival_brier_diff=avg,lo=lo,hi=hi))
    write_csv(dest/'stay.csv',rows)
    write_csv(dest/'stay_delta.csv',stats)
    np.savez_compressed(p/'stay.npz',**pred,**d,**outcomes,seed=split)
if __name__=='__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]),Path(sys.argv[2]),[int(n) for n in sys.argv[3:]] or [38137,38189])
