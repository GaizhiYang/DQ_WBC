"""Four-way speed crossover. Run python speed.py RAW_ROOT [EXPORT]."""
from pathlib import Path
import sys
import numpy as np
import near
near.seed=31003
x={}; state={}
for speed in ('slow','fast'):
    near.setting=speed
    for method in ('G','I'):
        data,flags,initial,grasps,t=near.analyze(method)
        x[method,speed]={**data,**{k:v.astype(int) for k,v in flags.items()}}
        state[method,speed]=initial
for m in ('G','I'):
    u,v=state[m,'slow'],state[m,'fast']
    assert np.allclose(np.delete(u,[11,18,-1],1),np.delete(v,[11,18,-1],1),atol=1e-6)
    assert np.max(abs(u[:,11]-v[:,11]))<.0011
    assert np.allclose(abs(u[:,-1]),.3) and np.allclose(abs(v[:,-1]),.5)
    assert np.allclose(np.sign(u[:,-1]),np.sign(v[:,-1]))
for speed in ('slow','fast'):
    np.testing.assert_array_equal(state['G',speed],state['I',speed])
    np.testing.assert_array_equal(x['G',speed]['object'],x['I',speed]['object'])
objects=x['I','fast']['object']
for item in x.values():np.testing.assert_array_equal(item['object'],objects)

def ci(a,labels):
    names,groups=np.unique(labels,return_inverse=True)
    draws=np.random.default_rng(20261218).integers(0,len(names),(10000,len(names)))
    bootstrap=np.bincount(groups,weights=a)[draws].sum(1)/np.bincount(groups)[draws].sum(1)
    return np.quantile(bootstrap,[.025,.975])
rows=[]
for key in ['held','lift','rise5','force_2_120ms','center20','near_close','close_3cm',
            'first20','first_both','close_time','close_from20','duration',
            'force_minus40_abs_y_cm','force_minus40_lag_cm','force_minus40_cand_lag_cm',
            'pre_lag_cm','pre_abs_y_cm','pre_cand_cm','pre_vxy','pre_abs_vy','pre_abs_z_cm']:
    cols=[x[a,b][key] for a,b in [('G','slow'),('I','slow'),('G','fast'),('I','fast')]]
    valid=np.isfinite(np.stack(cols)).all(0)
    gs,ws,gf,wf=[v[valid] for v in cols]
    contrast=(wf-gf)-(ws-gs)
    lo,hi=ci(contrast,objects[valid])
    row=dict(metric=key,n=valid.sum())
    for k,col in zip(['Gslow','Islow','Gfast','Ifast'],[gs,ws,gf,wf]):
        row[k+'_mean']=col.mean()
        row[k+'_med']=np.median(col)
    row.update(G_fast_minus_slow=(gf-gs).mean(),I_fast_minus_slow=(wf-ws).mean(),
               interaction=contrast.mean(),lo=lo,hi=hi)
    rows.append(row)
near.write('speed_crossover.csv',rows)
