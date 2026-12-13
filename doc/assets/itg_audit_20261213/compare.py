"""Evaluate potential signals on the same frozen rollouts. No policy interventions."""
import numpy as np
from audit import D, tau, shape, stdrows
import csv, sys
from pathlib import Path
import json

def summarize(folder):
    z=np.load(folder/'grid_0.npz',allow_pickle=False)
    m=z['m'].astype(float)[:,:,::4]
    h=z['h'][::4].astype(float)
    t=h-m
    base=tau(m,h)
    t0=t[:,:,0]
    k=np.rint(np.nan_to_num(t0)/.30).clip(0,15).astype(int)
    single=np.take_along_axis(t,k[:,:,None],axis=2)[:,:,0]
    live,lift,close=z['flags'].transpose(2,0,1)
    mask=live & ~np.maximum.accumulate(lift,0) & np.vstack((live[1:],np.zeros_like(live[:1])))
    assert (abs(base[1:]-z['tau'][1:])[mask]<.002).all()
    init=np.arange(len(mask))[:,None]==0
    full=shape(base[:-1],base[1:])
    above=m>=0
    reentry=(np.maximum.accumulate(above,axis=-1)&~above&np.maximum.accumulate(above[:,:,::-1],axis=-1)[:,:,::-1]).any(-1)
    tau_bias={b:tau(h-(t+b).clip(0,8),h) for b in [-.02,.02]}
    policyinfo=json.loads((folder/'summary.json').read_text())
    assert policyinfo['environment']['deterministic_policy'] and policyinfo['environment']['scalers_unchanged']
    metrics={}
    cases={'all':mask,'first':mask&init,'later':mask&~init,'far_later':mask&~init&(z['dist'][:-1]>.5),
           'near':mask&(z['dist'][:-1]<.2),'command':mask&close}
    for key,q in cases.items():
        g={'n':int(q.sum()),'n_reentry':int(reentry[:-1][q].sum()),
           'n_missing':int((base[:-1][q]>4.5).sum()),'n_large_step':int((abs(np.diff(base,axis=0)[q])>1).sum()),
           'n_large_step_static':int((abs(np.diff(t0,axis=0)[q])>1).sum())}
        for b,v in tau_bias.items():
            dev=abs((v[:-1]-base[:-1])[q])
            g['bias_'+str(b)]=dict(over_1=int((dev>1).sum()),p95=np.quantile(dev,.95))
        for name,v in [('static',t0),('fixed06',t[:,:,2]),('fixed09',t[:,:,3]),('single',single),('dynamic',base)]:
            err=(v[:-1]-base[:-1])[q]
            s=shape(v[:-1],v[1:])[q]
            f=full[q]
            g[name]=dict(mae=np.mean(abs(err)),p95=np.quantile(abs(err),.95),med=np.median(abs(err)),
                         within_015=np.mean(abs(err)<=.15),rmse=np.mean(err**2)**.5,
                         F_mae=np.mean(abs(s-f)),F_corr=np.corrcoef(s,f)[0,1],F_rms=np.mean(s*s)**.5,
                         F_sign_agree=np.mean(np.sign(s)==np.sign(f)),F_02=int((abs(s)>.2).sum()))
        metrics[key]=g
    with open(folder/'episodes.csv') as f: r=stdrows(csv.DictReader(f))
    cases=[]
    for i,j in zip(*np.where(mask&close&(abs(full)>.2))):
        cases.append([j,r[j]['object'],i,r[j]['success'],*base[i-1:i+2,j],*t0[i-1:i+2,j],*single[i-1:i+2,j],full[i,j]])
    with open(folder/'spikes.csv','w') as f:
        w=csv.writer(f)
        w.writerow('env_id object step_pre held prev_tau pre_tau post_tau prev_T0 pre_T0 post_T0 prev_single pre_single post_single F'.split())
        w.writerows(cases)
    metrics['large_command_held']=sum(k[3]=='True' for k in cases)
    (folder/'alternatives.json').write_text(json.dumps(metrics,allow_nan=False,indent=2)+'\n')
    for key,g in metrics.items():
        if not isinstance(g,dict): continue
        print(key,*[g[k] for k in list(g.keys())[:6]],'bias counts',g['bias_-0.02']['over_1'],g['bias_0.02']['over_1'])
        for n in ['static','fixed06','fixed09','single','dynamic']:
            print(n,' '.join('%.5g'%v for v in g[n].values()))
if __name__=='__main__':
    summarize(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else D/'level03')
