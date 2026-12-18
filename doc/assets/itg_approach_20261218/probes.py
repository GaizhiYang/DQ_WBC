"""Independent checks using 50 Hz rigid transforms and paired counterfactual trajectories.
Run with the original replay scratch path after extras.sh. No second training seed is implied.
"""
import sys,csv
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from analyse import output
from extract import read_one
here=Path(__file__).resolve().parent
def load_csv(name):
    return np.genfromtxt(name,delimiter=',',names=True,encoding='utf8',dtype=None)
def norm(x):return np.linalg.norm(x,axis=-1)
def closest_50hz(path,states,rows):
    low=states['low'];n=low.shape[1];g=np.load(path/'grasps.npy')
    assert g.shape==(45,30,3) and low.shape[-1]==20
    total=states['t'][rows['steps']]
    assert len(total)==n
    # Transform the EE to each object's instantaneous local frame rather than
    # reusing the orientation at the start or end of a high-level control step.
    whole=np.full(n,np.inf);prior=whole.copy();oncmd=whole.copy()
    pre=np.rint(np.nan_to_num(rows['pre_s'],nan=-1.)*50).astype(int)
    for a in range(0,len(low),20):
        z=low[a:a+20].astype(float)
        e=Rotation.from_quat(z[:,:,12:16].reshape(-1,4)).inv().apply(
            (z[:,:,:3]-z[:,:,3:6]).reshape(-1,3)).reshape(len(z),n,3)
        d=norm(e[:,:,None,:]-g[np.arange(n)%45][None,:,:,:]).min(-1)
        it=1+a+np.arange(len(z))[:,None]
        live=it<=total
        whole=np.minimum(whole,np.where(live,d,np.inf).min(0))
        prior=np.minimum(prior,np.where(live&~(rows['force10']<=it*.02+1e-6),d,np.inf).min(0))
        oncmd=np.minimum(oncmd,np.where(it==pre,d,np.inf).min(0))
    valid=np.isfinite(rows['pre_g'])
    assert np.allclose(oncmd[valid],rows['pre_g'][valid],atol=5e-5)
    assert (whole<=rows['min_g']+5e-5).all()
    return whole,prior
def point(vec,vy):
    # Shortest positive root of ||p+v*t||^2 = .70^2*t^2, per candidate.
    bb=vec[:,:,1]*vy[:,None];aa=.7**2-vy[:,None]**2
    return ((bb+np.sqrt(bb**2+aa*(vec**2).sum(-1)))/aa).min(1)
def branch(root,mode,snap,rows):
    changed='up' if mode=='slow' else 'down'
    counter=root/('4d6083a-I20000-28181-'+changed)
    alt=load_csv(root/'reduced'/(counter.name+'.csv.gz'))
    base=np.load(counter/'wave0.npz')
    assert np.array_equal(base['high'][:9],snap['high'][:9])
    assert np.array_equal(base['t'][:9],snap['t'][:9])
    assert np.array_equal(base['8'],snap['8']) or np.allclose(base['8'],snap['8'],atol=5e-5)
    assert np.all(rows['steps']>8) and np.all(alt['steps']>8)
    t0=snap['t'][8]*.02
    z=snap['high'][8].astype(float)
    g=np.load(counter/'grasps.npy')
    vec=np.einsum('nij,ncj->nci',Rotation.from_quat(z[:,13:17]).as_matrix(),
                  g[np.arange(len(z))%45])+z[:,None,10:13]-z[:,None,:3]
    assert np.min(norm(vec))>.1
    dt0=rows['cand05']-t0;dt1=alt['cand05']-t0
    assert np.nanmin(dt0)>0 and np.nanmin(dt1)>0
    # At k=8, forecast using the new speed before moving. The actor
    # receives no hint. Its first action is still based on pre-change observations.
    before=snap['8'].astype(float);after=snap['alt'].astype(float)
    assert np.allclose(before[:,0],after[:,0],atol=5e-5)
    assert np.allclose(abs(alt['belt_end']),.5 if mode=='slow' else .3)
    h=np.clip(np.rint(before[:,0]/.3).astype(int),0,15)
    ids=np.arange(len(h))
    dp=point(vec,alt['belt_end'])-point(vec,rows['belt_end'])
    ans=[]
    for i in ids:
        ans.append(dict(variant=changed,id=i,object=rows['object'][i],axis=int(rows['y'][i]),start_s=t0,
                        t_control=dt0[i],t_variant=dt1[i],held_control=rows['held'][i],held_variant=alt['held'][i],
                        T0=0.,D=0.,FIX=after[i,3]-before[i,3],ONE=after[i,h[i]]-before[i,h[i]],
                        ITG=after[i,-1]-before[i,-1],point=dp[i]))
    return ans

def summary(samples):
    res=[]
    for case in ('up','down','all'):
        g=[s for s in samples if s['variant']==case or case=='all']
        if not g:continue
        for capped in (False,True):
            a,b=(np.array([s[k] for s in g]) for k in ('t_control','t_variant'))
            valid=np.isfinite(a+b)&(a<=4.5)&(b<=4.5)
            j=np.ones_like(valid) if capped else valid
            def cap(x):return np.where(np.isfinite(x),np.minimum(x,4.5),4.5)
            y=(cap(b)-cap(a))[j]
            moved=np.abs(y)>.139
            for k in ('D','T0','FIX','ONE','ITG','point'):
                pred=np.array([s[k] for s in g])[j]
                res.append(dict(case=case,cap=int(capped),method=k,eligible=len(g),both_near=valid.sum(),n=len(y),
                                actual_mean=y.mean(),actual_md=np.median(y),pred_mean=pred.mean(),pred_md=np.median(pred),
                                mae=np.mean(abs(pred-y)),median_abs=np.median(abs(pred-y)),changed=moved.sum(),
                                direction_correct=np.sum((pred[moved]*y[moved])>0),
                                speed_sign_correct=np.sum((np.array([1 if r['variant']=='up' else -1 for r in g])[j][moved]*y[moved])>0),
                                correlation=np.corrcoef(y,pred)[0,1] if np.std(pred)>1.e-8 else ''))
    output('branch.csv',res)

def main(root):
    sensors=[];cases=[];checks=[]
    for p in sorted((root/'zoom').glob('*/pass')):
        path=p.parent;mode=path.name.split('-')[-1];seed=path.name.split('-')[-2]
        ref=root/path.name
        with np.load(path/'wave0.npz') as z, np.load(ref/'wave0.npz') as original:
            assert np.array_equal(z['t'][:9],original['t'][:9]) and np.array_equal(z['high'][:9],original['high'][:9])
            rows=load_csv(root/'reduced'/(path.name+'.csv.gz'))
            with (path/'episodes.csv').open() as f:
                rep=sorted(csv.DictReader(f),key=lambda r:int(r['env_id']))
            held=np.array([int(r['success']=='True') for r in rep]);steps=np.array([int(r['steps']) for r in rep])
            checks.append(dict(seed=seed,case=mode,episodes=len(held),n_equal_steps=(steps==rows['steps']).sum(),
                n_equal_success=(held==rows['held']).sum(),same_prefix=1,readout_checked=1,
                original_success=rows['held'].sum(),repeat_success=held.sum()))
            # PhysX can change a few late contacts between replays. Use each
            # replay's own event times and outcome, never splice mismatched rows.
            rows=read_one(path)[0]
            assert np.array_equal(rows['held'],held) and np.array_equal(rows['steps'],steps)
            if mode=='natural':
                whole,prior=closest_50hz(path,z,rows)
                for i in range(len(held)):
                    sensors.append(dict(seed=seed,id=i,object=rows['object'][i],held=rows['held'][i],min_high=rows['min_g'][i],
                                        min_50hz=whole[i],min_before_force=prior[i]))
            else:cases+=branch(root,mode,z,rows)
    output('repeat.csv',checks)
    if sensors:
        output('nearest_50hz.csv',sensors)
        bins=[]
        for seed in ('26517','28181','pooled'):
            take=[x for x in sensors if seed=='pooled' or x['seed']==seed]
            for name in sorted(set(x['object'] for x in take)):
                g=[x for x in take if x['object']==name]
                r=dict(seed=seed,object=name,n=len(g),held=sum(x['held'] for x in g))
                for k in ('min_high','min_50hz','min_before_force'):
                    a=np.array([x[k] for x in g]);y=np.array([x['held'] for x in g])
                    r[k+'_md']=np.median(a)
                    for level in (2,3,5):
                        j=a<level/100.
                        r[k+'_n%d'%level]=j.sum();r[k+'_held%d'%level]=y[j].sum()
                bins.append(r)
        output('nearest_objects.csv',bins)
    if cases:
        output('branch_samples.csv',cases);summary(cases)
if __name__=='__main__':main(Path(sys.argv[1]))

