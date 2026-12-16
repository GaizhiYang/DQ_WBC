"""Check hard / soft equality condition on recorded inputs; locate disagreement."""
import sys,numpy as np
from pathlib import Path
from paired import HERE,save
from shadow_metrics import collect
def main(out):
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for group in ('standard','fresh','hard','early','still','cross43','away43','toward43'):
        mark,h,a,est,y,_=collect(group,prefix='check' if group in ('fresh','hard','early') else 'speed')
        valid=a['valid'][::2]
        v=valid & a['valid'][1::2]
        q=a['cv'][::2].astype(float)
        dq=np.diff(q,axis=-1)/np.diff(h)
        up=np.max(dq,axis=-1)
        norm=np.max(np.abs(dq),axis=-1)
        nohit=np.all(h<q,axis=-1)
        difference=est['full'][::2]-est['soft4'][::2]
        shift=est['full'][::2]-est['one'][::2]
        match=up<=.75
        assert np.min(difference)>=-1.e-6
        assert np.max(np.abs(difference[match]))<1e-5
        assert np.max(np.abs(est['soft4']-est['full']))<1e-4 if group=='still' else True
        def F(t):return (t[::2]-.99*t[1::2])/8.-.01
        ref=F(y)
        for name,which in [('all',np.ones_like(valid)),('rate_le075',match),('rate_gt075',~match),
                ('no_root',nohit),('root',~nohit),('gap_gt150ms',abs(shift)>.15),('gap_le150ms',abs(shift)<=.15),
                ('changed',difference>1.e-5)]:
            active=valid&which
            if not active.any(): continue
            ok=v&which
            d=dict(split=group,subset=name,n=active.sum(),fraction=active.sum()/valid.sum(),pairs=ok.sum(),
                   strong_contraction=np.mean(norm[active]<1.),rate_le075=np.mean(match[active]),
                   nonmono=np.mean(up[active]>1.+1.e-4),fallback=np.mean(nohit[active]),soft4_changed=np.mean(difference[active]>1e-5),
                   soft4_shift_abs=np.mean(abs(difference[active])),soft4_shift_gt150ms=np.mean(difference[active]>.15),
                   one_gap_abs=np.mean(abs(shift[active])),one_gap_gt150ms=np.mean(abs(shift[active])>.15))
            for key in ('full','soft4','one'):
                e=est[key]-y
                d[key+'_time_mae']=np.abs(e[::2][active]).mean()
                if ok.any():d[key+'_F_mae']=np.abs((F(est[key])-ref)[ok]).mean()
            rows.append(d)
            if name=='all' or (name in ('rate_gt075','gap_gt150ms') and group in ('fresh','hard')):
                print(group,name,d['n'],*[round(float(d[k]),4) for k in ['rate_le075','nonmono','fallback','soft4_changed','soft4_shift_gt150ms','one_gap_gt150ms','full_time_mae','soft4_time_mae','one_time_mae','full_F_mae','soft4_F_mae','one_F_mae']])
    save(out/'regimes.csv',rows)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
