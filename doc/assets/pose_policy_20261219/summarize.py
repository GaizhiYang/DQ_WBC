"""Paired differences conditional on the 26 objects and frozen teacher, not training seed intervals."""
from pathlib import Path
import gzip,csv
import numpy as np
D=Path(__file__).resolve().parent
def read(f):
    with gzip.open(D/f,'rt') as a:return list(csv.DictReader(a))
def save(f,a):
    with (D/f).open('w',newline='') as t:
        w=csv.DictWriter(t,fieldnames=a[0],lineterminator='\n');w.writeheader();w.writerows(a)
rows=read("paired.csv.gz")
s=read("same_state.csv.gz")
objects=np.array([r['object'] for r in rows])
names=list(dict.fromkeys(objects))
assert len(names)==26 and len(rows)==1560
modes=[k for k in ('native','order','unpair','unpair2','quarter','half') if k in rows[0]]
grid=np.stack([np.where(objects==name)[0] for name in names])
assert grid.shape==(26,60)
hold=np.array([[int(r[k]) for k in modes] for r in rows],np.int32)
diff=hold-hold[:,:1]
rng=np.random.default_rng(20261219)
boot=[]
for batch in range(100):
    idx=grid[np.arange(26)[:,None],rng.integers(0,60,(100,26,60))]
    boot.append(diff[idx].mean((1,2))*100)
low,high=np.percentile(np.vstack(boot),[2.5,97.5],axis=0)
tot=[]
for i,k in enumerate(modes):
    stats=dict(mode=k,ok=hold[:,i].sum(),n=len(rows),hold_pct=100*hold[:,i].mean(),
               lost=(diff[:,i]<0).sum(),won=(diff[:,i]>0).sum(),
               diff_pp=100*diff[:,i].mean(),bootlo=low[i],boothi=high[i],
               physics_failed=sum(r[k+'_reason']=='physics_failed' for r in rows))
    print(k,stats['ok'],stats['lost'],stats['won'],*(round(stats[z],3) for z in ('hold_pct','diff_pp','bootlo','boothi')))
    tot.append(stats)
save('summary.csv',tot)
poses=np.load(D.parents[2]/'DQ_high-level/data/asset/d1_shapes/inputs_v1.npz')
objtable=[]
for j,name in enumerate(names):
    g=poses['grasp/'+name]
    R=g[...,:3,:3].astype(float)
    diag=(R*np.roll(R,11,axis=0)).sum(-2)
    gap=np.degrees(np.arccos(np.clip((diag[...,2]+abs(diag[...,0]+diag[...,1])-1)*.5,-1,1)))
    jaw=np.degrees(np.arccos(np.clip(abs(diag[...,0]),0,1))) # raw X before correction
    objtable.append(dict(object=name,shift11_pose_med=np.median(gap),shift11_jaw_med=np.median(jaw),
                         **{k:hold[grid[j],i].sum() for i,k in enumerate(modes)}))
save('by_object.csv',objtable)
same=[]
for phase in ['until_close','near','step_before']:
    for k in ('order','unpair','unpair2','quarter','half'):
        records=[r for r in s if r['stage']==phase and r['mode']==k]
        assert len(set(r['env_id'] for r in records))==len(records)
        for name in ['all']+names:
            chosen=records if name=='all' else [r for r in records if r['object']==name]
            row=dict(phase=phase,mode=k,object=name,n=len(chosen))
            for key in ['mm','deg','rms']:
                qs=np.percentile([float(r[key]) for r in chosen],[25,50,75,90])
                row.update({key+str(q):v for q,v in zip([25,50,75,90],qs)})
            same.append(row)
save('same_summary.csv',same)

