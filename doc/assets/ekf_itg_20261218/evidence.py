"""Produce compact tables. Intervals resample entire object IDs, keeping
both noise levels, all worlds, horizons and frames for each object together."""
from pathlib import Path
import numpy as np
import torch,os,sys
from replay import write_csv,load,reach_model
from gate import NAMES,TRAIN,evalset,read,restore
from window import pack,assess,target,category,load_models
from pause import totals
def diagnostics(p,dest):
    rows=[];checks=[];revisions=[]
    for path in sorted(p.glob('*-12-read')):
        if not (path/'diag.npz').exists():continue
        with np.load(path/'diag.npz') as st:o=dict(st)
        h=np.array([.3,.6,.9])
        mask=o['known']
        a=load(path)
        name=path.name
        checks.append(dict(run=name,episodes=a.n,states=len(o['k']),n=mask.sum(),ticks=a.ticks[-1],
                      dt_min=np.diff(a.ticks).min(),dt_max=np.diff(a.ticks).max(),valid_start=np.flatnonzero(a.valid[:,0])[0],
                      err_tau=o['checks'][0],err_pose=o['checks'][1],err_EKFpos=o['checks'][2],err_EKFrot=o['checks'][3],sync=o['checks'][4],
                      ok=sum(r['success']=='True' for r in a.rec),flag_lines=sum('env_step=' in line and 'failed=' in line for line in Path(str(path)+'.log').read_text().splitlines())))
        for suf in ['','_same']:
            prev,ekf,gt=[(o[k+suf]<=h) for k in ('prev','ekf','gt')]
            flips=(ekf!=prev)&mask
            revisions.append(dict(run=name,fixed=int(bool(suf)),n=mask.sum(),changed=flips.sum(),
                fixed_error=(flips&(ekf==gt)).sum(),new_error=(flips&(ekf!=gt)).sum(),
                errors_unchanged=(~flips&mask&(ekf!=gt)).sum(),new_total=(mask&(ekf!=gt)).sum()))
        for scope,sub in [('clean',mask),('far',o['far']),('critical',mask&(np.abs(o['prev']-h)<.1))]:
            for j in (0,1,2,3):
                z=(sub&(np.arange(3)==j)[None]) if j<3 else sub
                if not z.any():continue
                for key in ('naive','hold','cv','prev','ekf','priv'):
                    row=dict(run=name,scope=scope,h=h[j] if j<3 else 'all',n=z.sum(),method=key,object_cm=o[key+'_xyz'][z].mean()*100)
                    for suf in ('','_same'):
                        v,w=o[key+suf],o['gt'+suf]
                        row['mae_ms'+suf]=np.abs(v-w)[z].mean()*1000
                        row['wrong_pct'+suf]=((v<=h)!=(w<=h))[z].mean()*100
                    rows.append(row)
    write_csv(dest/'forecasts.csv',rows);write_csv(dest/'reconstruction.csv',checks)
    write_csv(dest/'revisions.csv',revisions)

def cluster(x,y):
    ids=np.random.RandomState(1218).randint(0,45,(5000,45))
    numer,denom=x[ids].sum(1),y[ids].sum(1)
    pts=numer/np.maximum(denom,1)
    return [x.sum()/y.sum(),*np.quantile(pts,[.025,.975])]

def rollup(p,dest):
    groups={}
    def add(key,ids,numer,den):
        data=groups.setdefault(key,np.zeros((2,45),dtype=np.float64))
        for i,v in enumerate([numer,den]):
            data[i]+=np.bincount(ids,weights=v,minlength=45)
    models=load_models(p)
    controls={k:restore(p,k) for k in NAMES[4:]}
    for case in TRAIN:
        path=p/(case+'-38137-12-read')
        m=reach_model(case.split('-')[0],'cpu')
        for q in (0,5):
            data=read(path,q)
            trial=evalset(data,m,controls,data['known'])
            wd=pack(path,q)
            est=assess(wd,models)
            truth=category(target(wd))
            print('test',case,q,flush=True)
            for key,base in [('time','ekf'),('time','xyz'),('time','blind'),('time','no_rev'),('risk','time')]:
                diff=(trial[key]['wrong'].float()-trial[base]['wrong'].float())*100
                add(('wrong_pp',key,base),data['e'].numpy()%45,diff.sum(-1).numpy(),data['known'].sum(-1).numpy())
            for base in ('point','static','fast','kin','norev','priv'):
                for name in ('urgent','ordinal'):
                    def loss(k):
                        e=(est[k]-truth)**2
                        return e[:,:,1] if name=='urgent' else e.sum(-1)
                    diff=(loss('full')-loss(base))*wd['known']
                    add((name,'full',base),wd['e'].numpy()%45,diff.sum(-1).numpy(),wd['known'].sum(-1).numpy())
    summary=[]
    for (n,k,b),v in groups.items():
        mean,lower,upper=cluster(v[0],v[1])
        summary.append(dict(metric=n,a=k,b=b,diff=mean,lo=lower,hi=upper,n=int(v[1].sum())))
    write_csv(dest/'paired_diff.csv',summary)

def closed(p,dest):
    from scipy.stats import binomtest
    trials=[]
    for x in sorted(p.glob('*-12-*')):
        if not (x/'pass').is_file() or x.name.endswith('-read') or x.name.endswith('-pause'):continue
        ref=x.parent/('-'.join(x.name.split('-')[:4])+'-read')
        if x.name.endswith('_5') and not x.name.endswith('ekf_5'):
            ref=x.parent/(x.name.rsplit('-',1)[0]+'-ekf_5')
        if not (ref/'pass').exists():continue
        a,b=load(ref),load(x)
        v=totals(ref,x,a,b)
        # For forecast-only noise vs clean, actor first changes at index 4 (first valid).
        # In a paired blend test the first difference can only be at index 5.
        k=4 if ref.name.endswith('read') and x.name.endswith('_5') else 5
        v.update(pre_action_max=np.abs(a.action[:k+1]-b.action[:k+1]).max(),
                 pre_state_max=np.abs(a.state[:k+1]-b.state[:k+1]).max())
        print(v,flush=True)
        n=v['gained']+v['lost']
        v['p_paired']=binomtest(v['gained'],n,.5).pvalue if n else 1.
        if '_5' in ref.name:
            assert np.array_equal(a.adapter[:6,:,-3:],b.adapter[:6,:,-3:])
        trials.append(v)
    if trials:write_csv(dest/'closed.csv',trials)
if __name__=='__main__':
    torch.set_num_threads(2)
    p=Path(sys.argv[1]);dest=Path(sys.argv[2])
    for method in sys.argv[3:] or ['diagnostics','rollup','closed']:
        globals()[method](p,dest)

