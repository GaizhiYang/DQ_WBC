"""Post hoc analysis of Lipschitz envelopes. Only current q enters a prediction.
Lower and upper bound the first crossing as functions on [0,8]^(K+1).
Upper is a diagnostic offline calculation, with no policy hook.
"""
from pathlib import Path
import sys
import numpy as np
from paired import save,HERE
from shadow_metrics import collect,solve
from calibrate import soft,step_delta

def hard(q,h):
    # Strictly positive denominator on an actual crossing from below.
    m=h-q
    hit=m>=0
    k=hit.argmax(-1)
    j=np.maximum(k-1,0)
    a=np.take_along_axis(m,j[...,None],-1)[...,0]
    b=np.take_along_axis(m,k[...,None],-1)[...,0]
    frac=-a/np.where(k>0,b-a,1.)
    return np.where(hit.any(-1),h[j]+(h[k]-h[j])*frac,q[...,-1])
def lower(q,h,beta=4.):
    return np.minimum(hard(q,h),(h+beta*np.maximum(q-h,0)).min(axis=-1))
def upper(q,h,beta=4.):
    # Sup_d H(min(q+d,8)) - beta*d. H is monotone; include right limits
    # at each knot margin, clipping transition and 0. Between breakpoints
    # the crossing is affine or convex, or in the nonincreasing tail.
    assert np.min(q)>=0 and np.max(q)<=8 and beta>=1 and h[0]==0 and h[-1]<8
    shape=q.shape
    q=q.reshape(-1,len(h))
    m=h-q
    row=np.arange(len(q))
    best=hard(q,h)
    for d in np.hstack([np.maximum(m,0.),8.-q]).T:
        hit=m>d[:,None]
        k=hit.argmax(-1)
        j=np.maximum(k-1,0)
        lo=h[j]-np.minimum(q[row,j]+d,8.)
        hi=m[row,k]-d
        frac=-lo/np.where(k>0,hi-lo,1.)
        cross=h[j]+(h[k]-h[j])*frac
        limit=np.where(hit.any(-1),cross,np.minimum(q[:,-1]+d,8.))
        best=np.maximum(best,limit-beta*d)
    return best.reshape(shape[:-1])
def numerical():
    # Independent grid check. Rounding d up decreases H(q-d), increases H(q+d).
    # Thus each extremum on the 0.01 grid differs by at most beta*0.01.
    rng=np.random.default_rng(165932)
    h=np.arange(16)*.3
    u=rng.uniform(0.,8.,(512,len(h)))
    u[0,:]=8.;u[0,1]=.3
    u[1,:]=2.5;u[1,0]=0
    u[2,:]=.4
    u[3,:]=h
    u[4,:]=8.;u[4,15]=4.5
    u[5,:]=8.;u[5,1]=.3+1.e-7;u[5,2]=.6-1.e-7
    u[6:100,:]=np.linspace(0,8,94)[:,None]
    u[100:180,:]=np.clip(h+rng.uniform(-.03,.03,(80,len(h))),0,8)
    u[180:260,:]=np.clip(h+rng.uniform(-1.e-7,1.e-7,(80,len(h))),0,8)
    p=np.clip(u+rng.uniform(-.01,.01,u.shape),0,8)
    h0=hard(u,h)
    d=np.linspace(0.,8.,801)
    down=np.stack([hard(np.maximum(u-z,0.),h) for z in d])
    up=np.stack([hard(np.minimum(u+z,8.),h) for z in d])
    rows=[]
    for b in (1.,2.,4.,8.):
        lo=lower(u,h,b);hi=upper(u,h,b)
        assert (lo<=h0+1.e-10).all() and (hi>=h0-1.e-10).all()
        assert np.max(abs(soft(u,h,b)-lo))<1.e-8
        assert np.max(abs(lo[6:100]-u[6:100,0]))<1.e-9
        assert np.max(abs(hi[6:100]-u[6:100,0]))<1.e-9
        gap_l=(down+b*d[:,None]).min(0)-lo
        gap_u=hi-(up-b*d[:,None]).max(0)
        for g in (gap_l,gap_u):assert g.min()>-1.e-8 and g.max()<.01*b+1.e-8
        for f in (lower,upper):
            assert np.max(abs(f(u,h,b)-f(p,h,b))-b*np.max(abs(p-u),axis=1))<1.e-8
        rows.append(dict(beta=b,grids=len(u),perturbations=len(d),tolerance_s=.01*b,
                         lower_grid_gap_s=gap_l.max(),upper_grid_gap_s=gap_u.max()))
    return rows

def both(q,h):
    lo=lower(q,h);hi=upper(q,h)
    assert np.max(abs(lo-soft(q,h,4)))<1e-7
    return dict(hard=hard(q,h),soft4=lo,upper4=hi,mid4=.5*(lo+hi))
def split_data(split):
    return collect(split,prefix='check' if split in ['fresh','hard','early','branch'] else 'speed')

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    save(out/'envelope_checks.csv',numerical())
    rows=[]
    for split in ['standard','fresh','hard','early','cross43','away43','toward43','still','branch']:
        marks,h,z,orig,ref,epi=split_data(split)
        a=both(z['cv'].astype(float),h)
        b=both(z['ref'].astype(float),h)
        assert np.max(abs(a['hard']-orig['full']))<1.e-7
        assert np.max(abs(b['hard']-ref))<1.e-7
        valid=z['valid'][::2]&z['valid'][1::2]
        for unit in ['state','shaping']:
            if unit=='state':
                def measure(v):return v[::2][z['valid'][::2]]
            else:
                def measure(v):return step_delta(v)[valid]-.01
            y=measure(ref)
            for name in a:
                p,r=measure(a[name]),measure(b[name])
                diff=p-y
                shift=p-r
                bias=r-y
                assert np.allclose(shift+bias,diff)
                cancel=np.abs(shift)+np.abs(bias)-np.abs(diff)
                assert np.min(cancel)>-1.e-10
                rows.append(dict(split=split,unit=unit,score=name,n=len(diff),
                    total_mae=np.abs(diff).mean(),bias_total=diff.mean(),same_score_path_mae=np.abs(shift).mean(),
                    replay_score_mae=np.abs(bias).mean(),mean_cancellation=cancel.mean(),
                    same_sign=np.mean(np.sign(p)==np.sign(y)),p95=np.quantile(abs(diff),.95)))
    save(out/'envelope.csv',rows)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
