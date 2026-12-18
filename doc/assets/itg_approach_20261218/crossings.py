"""Does each grid have just one feasible interval? Test small model offsets.
No new simulator calls or policy training. For the mean-over-offsets diagnostic
only, use offsets from -150 to +150 ms (one typical control period), step 50 ms.
"""
from pathlib import Path
import sys
import numpy as np
from analyse import D,output
from extract import save
from score_actions import table,boot
# Float32 grid matches the model's registered horizons.
H=np.array([round(i*.3,6) for i in range(16)],dtype=np.float32).astype(float)
def cross(t,offset=0):
    # Add offset to the predicted seconds for every horizon. First crossing
    # of h - T. Retain the original end-of-grid and terminal range conventions.
    margin=H-(t+offset)
    ok=margin>=0.
    k=ok.argmax(1);j=np.maximum(0,k-1);r=np.arange(len(k))
    alpha=(-margin[r,j]/np.maximum(margin[r,k]-margin[r,j],1e-6)).clip(0,1)
    return np.where(ok.any(1),H[j]+alpha*(H[k]-H[j]),H[-1]-margin[:,-1]).clip(0.,8.)
def score(t):
    shifts=np.stack([cross(t,s*.05) for s in range(-4,5)])
    tau=shifts[4]
    smooth=shifts[1:8].mean(axis=0)
    delta=np.maximum(shifts[5]-tau,tau-shifts[3])
    other=np.maximum(shifts[2:].mean(axis=0)-smooth,smooth-shifts[:-2].mean(axis=0))
    return tau,smooth,delta,other

def compress(category,case,step,seed,k,idx,u,y=None):
    # Store a float32 round-trippable version of all query times, regardless
    # of whether a later reach was observed. rec[16] is the simulator readout.
    n=len(idx)
    data={'group':np.repeat(category,n),'case':np.repeat(case,n),'step':np.repeat(step,n),
          'seed':np.repeat(seed,n),'k':np.repeat(k,n),'id':idx,
          'y05':np.full(n,np.nan) if y is None else y}
    for i in range(17):data['tau' if i==16 else 's'+str(i)]=u[:,i]
    for row in zip(*data.values()):
        yield {k:(format(v,".9g") if isinstance(v,np.floating) else v) for k,v in zip(data,row)}
def build(root):
    specs=[(20000,26517,'natural'),(20000,31907,'natural'),(20000,28181,'slow'),(20000,28181,'fast')]
    specs+=[(n,28181,'natural') for n in (5000,10000,15000,20000)]
    for step,seed,mode in specs:
        tag=f'4d6083a-I{step}-{seed}-{mode}'
        part=np.genfromtxt(root/'reduced'/(tag+'.times.csv.gz'),delimiter=',',names=True,encoding='utf8',dtype=None)
        with np.load(root/tag/'wave0.npz') as w:
            for k in (4,8,12,16,20):
                sub=part[part['k']==k];a=w[str(k)][sub['id']]
                assert np.allclose(a[:,-1],sub['ITG'])
                yield from compress('trajectory',mode,step,seed,k,sub['id'],a,sub['y05'])
        if mode in ('slow','fast'):
            with np.load(root/'zoom'/tag/'wave0.npz') as w:
                alternate='fast' if mode=='slow' else 'slow'
                assert np.allclose(w['8'][:,0],w['alt'][:,0],atol=2e-5)
                for vel,name in ((mode,'8'),(alternate,'alt')):
                    yield from compress('same',mode+'_'+vel,step,seed,8,np.arange(900),w[name])
    for k in (8,16):
        prefix='4d6083a-I20000-28181-'
        for case in ('policy','vxp','vxm','wzp','wzm','armp','armm'):
            source=root/(prefix+'natural') if case=='policy' else root/'actions'/(prefix+'k'+str(k)+case)
            with np.load(source/'wave0.npz') as w:
                yield from compress('action',case,20000,28181,k,np.arange(900),w[str(k)])

def summarise(x):
    t=np.column_stack([x['s'+str(i)] for i in range(16)]).astype(np.float32).astype(float)
    tau,sm,dx,ds=score(t)
    assert np.max(np.abs(tau-x['tau']))<2e-6
    out=[];actions=[]
    keys=sorted(set(zip(x['group'],x['case'],x['step'],x['seed'])))
    for group,case,step,seed in keys:
        if group=='action':continue
        sel=(x['group']==group)&(x['case']==case)&(x['step']==step)&(x['seed']==seed)
        for k in ([0,4,8,12,16,20] if group=='trajectory' else [8]):
            idx=sel&(x['k']==k) if k else sel
            m=H-t[idx];a,b,d,e=tau[idx],sm[idx],dx[idx],ds[idx]
            ids=x['id'][idx];y=x['y05'][idx];valid=(np.isfinite(y))&(y>0)&(y<=4.5)
            possible=m>=0;flip=np.diff(possible.astype(int),axis=1)
            reversal=(flip<0).any(1)
            outrow=dict(group=group,case=case,step=step,seed=seed,k=k,n=len(a),episodes=len(np.unique(ids)),
                        drop_any=(np.diff(m,axis=1)<-.0001).any(1).sum(),
                        drop_gt50ms=(np.diff(m,axis=1)<-.05).any(1).sum(),
                        none=(~possible.any(1)).sum(),back_to_infeasible=reversal.sum(),
                        second_entry=((flip>0).sum(1)>1).sum(),
                        p95=np.quantile(d,.95),shift_gt300ms=(d>.30).sum(),shift_gt1s=(d>1).sum(),
                        smooth_p95=np.quantile(e,.95),smooth_gt300ms=(e>.30).sum(),smooth_gt1s=(e>1).sum())
            if group=='trajectory':
                capped=np.where(valid,y,4.5)
                outrow.update(observed=valid.sum(),mae=np.mean(abs(a[valid]-y[valid])),smooth_mae=np.mean(abs(b[valid]-y[valid])),
                              cap_mae=np.mean(abs(a-capped)),smooth_cap_mae=np.mean(abs(b-capped)))
            out.append(outrow)
    for k in (8,16):
        norm=table('action')
        idx=(x['group']=='action')&(x['k']==k)
        ref=norm[norm['k']==k]
        assert np.array_equal(x['case'][idx],ref['mode']) and np.array_equal(x['id'][idx],ref['id'])
        assert np.allclose(x['tau'][idx],ref['ITG'],atol=1.e-6)
        enabled=ref['before20']==1;assert enabled.all()
        held=ref['held'].reshape(7,-1)
        j=np.arange(held.shape[1]);a0=ref['ITG'].reshape(7,-1).argmin(0);a1=sm[idx].reshape(7,-1).argmin(0)
        y0=held[a0,j];y1=held[a1,j];diff=y1-y0
        lo,hi=boot(diff*100,j)
        actions.append(dict(k=k,n=len(j),different_action=(a0!=a1).sum(),previous=y0.sum(),smooth=y1.sum(),
                            gains=(diff>0).sum(),losses=(diff<0).sum(),delta_pp=100*diff.mean(),lo=lo,hi=hi))
    output('crossings.csv',out);output('smooth_choices.csv',actions)
if __name__=='__main__':
    if len(sys.argv)>1:
        assert sys.argv[1]=='--build'
        save(D/'grid_samples.csv.gz',build(Path(sys.argv[2])))
    summarise(table('grid'))

