"""Where do the replay improvements come from? Exploratory follow-ups only.
The rule reads only present and four-step-old privileged *commands*.
Replay is confined to assessment of the selected signals.
"""
import sys
from pathlib import Path
from paired import np,HERE,save
from shadow_metrics import collect
def shape(u):
    return -.01+(u[::2]-.99*u[1::2])/8.

def example(out,marks,h,a,est,ref,d,v,tail,err):
    # Upper median hard-search error in its top 5%. Selection does not read
    # the soft score, object ID or episode success.
    ix=np.argwhere(tail)
    i,j=ix[np.argsort(err[tail],kind='stable')[len(ix)//2]]
    p=2*i
    r=d['r'][j]
    e0=shape(est['full'])[i,j]
    e1=shape(est['soft4'])[i,j]
    er=shape(ref)[i,j]
    rows=[]
    for k in [p,p+1]:
        bars=h-a['cv'][k,j]
        costs=h+4*np.maximum(-bars,0.)
        for b in range(len(h)):
            rows.append(dict(scene=r['scene'],env_id=r['env_id'],object=r['object'],step=marks[k],horizon_s=h[b],
                         q_cv_s=a['cv'][k,j,b],q_replay_s=a['ref'][k,j,b],online_margin_s=bars[b],
                         replay_margin_s=h[b]-a['ref'][k,j,b],cost_s=costs[b],hard_s=est['full'][k,j],
                         soft4_s=est['soft4'][k,j],ref_s=ref[k,j],hard_reward=e0,soft4_reward=e1,ref_reward=er))
    save(out/'tail_example.csv',rows)
    print('Example',r['scene'],r['env_id'],r['object'],marks[p],e0,e1,er)
def main(out):
    records=[];comparison=[]
    for split in ('standard','fresh','hard','early','cross43','away43','toward43','still'):
        marks,h,a,est,ref,d=collect(split,prefix='check' if split in ('fresh','early','hard') else 'speed')
        valid=a['valid'][::2]&a['valid'][1::2]
        eh=abs(shape(est['full'])-shape(ref))
        es=abs(shape(est['soft4'])-shape(ref))
        diff=est['full']-est['soft4']
        ch=(diff[::2]>1.e-5)|(diff[1::2]>1.e-5)
        top=valid&(eh>=np.percentile(eh[valid],95))
        if split=='fresh':example(out,marks,h,a,est,ref,d,valid,top,eh)
        for subset,mask in [('all',valid),('changed',valid&ch),('same',valid&~ch),('high5',top),('rest95',valid&~top)]:
            q=eh[mask]-es[mask]
            g=(eh[valid]-es[valid]).sum()
            records.append(dict(split=split,subset=subset,count=mask.sum(),improved=(q>1.e-6).sum(),
                worse=(q< -1.e-6).sum(),near_ties=(abs(q)<=1.e-6).sum(),hard_mae=eh[mask].mean() if mask.any() else '',
                soft4_mae=es[mask].mean() if mask.any() else '',total_gain=q.sum(),
                contribution_to_MAE=q.sum()/valid.sum(),share_if_net_gain=q.sum()/g if g>1.e-5 else ''))
        # Only ticks 8/9 and 12/13 have four-step-old snapshots.
        v=valid[1:]
        base=est['full'][2:]
        smooth=est['soft4'][2:]
        truth=shape(ref[2:])
        dv=np.abs(a['speed'][2:].astype(float)-a['speed'][:-2])
        dr=np.abs(a['rate'][2:].astype(float)-a['rate'][:-2])
        gate=np.clip(dv/.10+dr/.15,0.,1.)
        dynamic=shape((1.-gate)*base+gate*smooth)
        fixed=(1.-gate[::2])*shape(base)+gate[::2]*shape(smooth)
        switching=-.99*(gate[1::2]-gate[::2])*(smooth[1::2]-base[1::2])/8.
        assert np.allclose(dynamic,fixed+switching)
        r=dict(split=split,pairs=v.sum(),mean_gate=gate[::2][v].mean(),
            mean_gate_change=abs(gate[::2]-gate[1::2])[v].mean(),abs_switch_mean=abs(switching[v]).mean())
        for name,y in [('hard',shape(base)),('soft4',shape(smooth)),('equal',shape(.5*(base+smooth))),
                       ('state_blend',dynamic),('fixed_within_step_only',fixed)]:
            gap=abs(truth-y)[v]
            r[name+'_mae']=gap.mean()
            r[name+'_p95']=np.quantile(gap,.95)
        comparison.append(r)
    save(out/'tail_errors.csv',records)
    save(out/'state_blend.csv',comparison)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
