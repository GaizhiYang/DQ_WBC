"""Compute diagnostic-only errors w.r.t. replay of the rigid carrier path.
No use of realized future data in the environment, the fitted policy or training.
"""
import numpy as np,csv,sys
from pathlib import Path
from paired import read,col,HERE,RAW,save
def solve(q,h):
    m=h-q
    possible=m>=0
    k=possible.argmax(-1)
    j=np.maximum(k-1,0)
    lo=np.take_along_axis(m,j[...,None],axis=-1)[...,0]
    hi=np.take_along_axis(m,k[...,None],axis=-1)[...,0]
    t=h[j]+(h[k]-h[j])*np.clip(-lo/np.maximum(hi-lo,1e-6),0.,1.)
    return np.where(possible.any(-1),t,q[...,-1]).clip(0.,8.)
def signals(q,h):
    t0=q[...,0]
    mono=solve(q,h)
    one_idx=np.abs(h-t0[...,None]).argmin(-1)
    one=np.take_along_axis(q,one_idx[...,None],-1)[...,0]
    soft=np.minimum(mono,(h+4.*np.maximum(q-h,0)).min(-1))
    cap=solve(q[...,np.minimum(np.arange(len(h)),3)],h)
    return dict(static=t0,fixed06=q[...,2],one=one,full=mono,soft4=soft,cap09=cap)
def collect(mode,which='45',prefix='speed'):
    name=f'{prefix}{which}_{mode}'
    data=read(name,'I'+which)
    w=col(data['r'],'wave',int)
    ev=col(data['r'],'closure_s')
    lift=col(data['r'],'first_lift_s')
    stores=[]
    for j in sorted(set(w)):
        with np.load(RAW/name/f'shadow_{j}.npz',allow_pickle=False) as disk:
            z=dict(disk)
        h=z.pop('h').astype(float)
        marks=z.pop('marks')
        clock=z.pop('times')
        assert np.allclose(h,np.arange(16)*.3) and np.array_equal(marks,[4,5,8,9,12,13])
        assert (np.diff(clock)>.13998).all() and (np.diff(clock)<.16002).all()
        rows=w==j
        assert (col(data['r'],'env_id',int)[rows]==np.arange(rows.sum())).all()
        assert np.allclose(data['t'][rows],clock[data['n'][rows]])
        live=data['n'][rows][None,:]>marks[:,None]
        limit=np.fmin(lift[rows],ev[rows])
        z['valid']=live & ((clock[marks,None]<limit[None,:]-1e-6)|(~np.isfinite(limit[None,:])))
        z['wave']=np.broadcast_to(w[rows][None,:],live.shape)
        stores.append(z)
    a={k:np.concatenate([z[k] for z in stores],axis=1) for k in stores[0]}
    assert np.max(np.abs(a['cv'][:,:,0]-a['ref'][:,:,0]))<.002
    estimates=signals(a['cv'].astype(float),h)
    estimates['damped09']=solve(a['damp'].astype(float),h)
    actual=solve(a['ref'].astype(float),h)
    # Replay is used for the offline reference only.
    err=np.abs(a['tau']-estimates['full'])[a['valid']]
    print(name,'on-policy tau self-check',np.quantile(err,[.5,.99,1.]))
    assert (err<.002).all()
    return marks,h,a,estimates,actual,data
def main(out):
    out.mkdir(exist_ok=True,parents=True)
    stats,herrors=[],[]
    for p in sorted(RAW.glob('speed45_*')):
        if not (p/'shadow_0.npz').is_file():continue
        mode=p.name.split('_')[-1]
        marks,h,a,est,ref,data=collect(mode)
        N=ref.shape[1]
        for label,idx in [('all',[0,2,4]),('4',[0]),('8',[2]),('12',[4])]:
            for wave in ['all',0,1]:
                valid=a['valid'][idx].copy()
                if wave!='all':valid&=a['wave'][idx]==wave
                # Same pre-contact phase on both transition ends for reward comparison.
                v=valid & a['valid'][np.array(idx)+1]
                if not v.any():continue
                hdr=dict(motion=mode,step=label,wave=wave,n=int(valid.sum()),n_pairs=int(v.sum()))
                for k in (1,2,3,5,7,10,15):
                    f=dict(**hdr,horizon_s=round(h[k],2))
                    for signal in ('e_cv','e_flat'):
                        vec=a[signal][idx,:,k][valid]*1000.
                        f.update({signal+'_mean_mm':vec.mean(),signal+'_p50_mm':np.median(vec),signal+'_p90_mm':np.quantile(vec,.9)})
                    herrors.append(f)
                for model,d in est.items():
                    e=(d-ref)[idx][valid]
                    de=((d-ref)[idx]-.99*(d-ref)[np.array(idx)+1])[v]
                    x=np.abs(e)
                    s=np.abs(de)/8.
                    diff=np.abs((d-est['full'])[idx][valid])
                    rawref=ref[idx][valid]
                    pred=d[idx][valid]
                    err=dict(**hdr,variant=model,mae_s=x.mean(),bias_s=e.mean(),median_s=np.median(x),p90_s=np.quantile(x,.9),
                             over150ms=(x>.15).mean(),over1s=(x>1.).mean(),F_mae=s.mean(),F_p95=np.quantile(s,.95),
                             F_over02=(s>.2).mean(),vs_full_mae_s=diff.mean(),mean_ref=rawref.mean(),mean_estimate=pred.mean(),
                             estimated_beyond=(pred>4.5).mean(),ref_beyond=(rawref>4.5).mean())
                    stats.append(err)
                    if label=='all' and wave=='all':
                        print(mode,model,*[round(err[s],5) for s in ['mae_s','bias_s','F_mae','over150ms','vs_full_mae_s']])
    save(out/'shadow_errors.csv',stats)
    save(out/'forecast_errors.csv',herrors)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
