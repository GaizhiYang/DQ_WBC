"""CPU feasibility study. Does not export or change any grasp bank."""
from pathlib import Path
import csv,sys,itertools
import numpy as np
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'xdown_reach_20261221'))
from audit import objects, poses, solve_paths, ik, transform

def screen(entry,pool,distances,heights,offset):
    dist,h,yaw=np.array(list(itertools.product(distances,heights,np.arange(8)*45+offset))).T
    return evaluate(entry,pool,dist,h,yaw,np.zeros_like(dist))

def evaluate(entry,pool,dist,h,yaw,lateral):
    r=(Rotation.from_euler("z",yaw,degrees=True)*Rotation.from_quat(entry["orientation"])).as_matrix()
    pos=np.stack([dist,lateral,h-.54+entry['height']+.002],axis=1)
    t=transform(r,pos)[:,None]@pool[None]
    sol=solve_paths(t.reshape(-1,4,4),allow_flip=False)
    q=sol['q']
    ok=sol['valid'] & (np.abs(np.diff(q,axis=1)).max(2)<[.59,.83]).all(1)
    near=np.minimum(q-ik.lower.numpy(),ik.upper.numpy()-q).min((1,2))<np.deg2rad(5)
    return ok.reshape(len(dist),-1),(ok & ~near).reshape(len(dist),-1)

def spread(pool):
    p=pool[:,:3,3]
    y,z=pool[:,:3,1],pool[:,:3,2]
    # A nearly coincident center and axes add little new geometric coverage.
    return np.maximum.reduce([np.linalg.norm(p[:,None]-p[None,:],axis=2)/.003,
        np.arccos(np.clip(abs(y@y.T),0,1))/np.deg2rad(5),
        np.arccos(np.clip(z@z.T,-1,1))/np.deg2rad(5)])

def choose(good,gap,fixed):
    selected=[]
    coverage=np.zeros(len(good),int)
    for _ in range(30):
        ids=np.setdiff1d(np.arange(60),selected)
        if fixed:
            n2=sum(i<30 for i in selected)
            if n2==15:ids=ids[ids>=30]
            if len(selected)-n2==15:ids=ids[ids<30]
        if selected:
            novelty=gap[np.ix_(ids,selected)].min(axis=1)
            if (novelty>=1).any():
                ids=ids[novelty>=1]
                novelty=novelty[novelty>=1]
        else:novelty=np.zeros(len(ids))
        # Lexicographic gain on the worst served layouts first. Keep V3 when tied.
        gain=[good[coverage==n][:,ids].sum(0) for n in range(5)]
        ix=np.lexsort([novelty,ids>=30,*gain[::-1]])[-1]
        best=ids[ix]
        selected.append(best)
        coverage+=good[:,best]
    assert len(set(selected))==30
    if fixed:assert sum(k<30 for k in selected)==15
    return np.array(selected)

def main():
    rows=[]
    rng=np.random.default_rng(20261221)
    probe=[rng.uniform(a,b,256) for a,b in ((.35,.56),(.30,.60),(0,360),(-.10,.10))]
    for name,entry in objects.items():
        x,y,top=poses[name]
        pool=np.concatenate([x,y])
        top=np.r_[top,np.zeros(30,bool)]
        gap=spread(pool)
        _,train=screen(entry,pool,[.35,.42,.51],[.32,.45,.58],0)
        options=dict(v2=np.arange(30),v3=np.arange(30,60),
                     fixed=choose(train,gap,True),adaptive=choose(train,gap,False))
        ok,good=screen(entry,pool,[.38,.46,.54],[.36,.50,.55],22.5)
        ok_rand,good_rand=evaluate(entry,pool,*probe)
        for key,ids in options.items():
            assert len(set(ids))==30
            rand=good_rand[:,ids].sum(1)
            c=good[:,ids].sum(1)
            f=ok[:,ids].sum(1)
            rows.append(dict(object=name,mode=key,layouts=len(c),from_v2=(ids<30).sum(),top=top[ids].sum(),
                paths=f.sum(),no_path=(f==0).sum(),valid5=c.sum(),none5=(c==0).sum(),few5=(c<5).sum(),
                random_n=len(rand),random_valid5=rand.sum(),random_none5=(rand==0).sum(),
                random_few5=(rand<5).sum(),random_no_path=(~ok_rand[:,ids].any(1)).sum(),
                v2_indices=' '.join(map(str,sorted(ids[ids<30]))),
                v3_indices=' '.join(map(str,sorted(ids[ids>=30]-30)))))
    with (HERE/'comparison.csv').open('w',newline='') as dest:
        w=csv.DictWriter(dest,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for key in options:
        subset=[r for r in rows if r['mode']==key]
        print(key,{k:int(sum(r[k] for r in subset)) for k in list(rows[0])[2:-2]})
if __name__=='__main__': main()
