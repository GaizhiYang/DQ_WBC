"""Frozen teacher calibration on Level03 replay. NumPy + SciPy. No policy learning.
Fit a simplex over bounded-sensitivity lateness scores once, then evaluate.
Input for prediction is the current privileged 16-point search only.
Future carrier poses are used exclusively to construct the offline target.
"""
from pathlib import Path
import csv,sys,numpy as np
from scipy.optimize import minimize
from paired import HERE,RAW,save
from shadow_metrics import collect,solve
def soft(q,h,b):
    # Extend the piecewise-linear q as a constant beyond h[-1]. The first
    # zero lies no later than 8 s. A minimum is attained at a knot or a zero.
    crossing=solve(q,h)
    return np.minimum(crossing,(h+b*np.maximum(q-h,0)).min(-1))
def basis(q,h):
    ret={'current':q[...,0]}
    for k in (2,3,5,7,10,15):
        for b in (2,4,8):
            ret['h%02d_b%d'%(k,b)]=soft(q[...,:k+1],h[:k+1],b)
    return ret
def error(reference,estimate):
    gap=estimate-reference
    return dict(mae=float(np.mean(abs(gap))),median=float(np.median(abs(gap))),
                bias=float(gap.mean()),p90=float(np.quantile(abs(gap),.90)),
                p95=float(np.quantile(abs(gap),.95)),rmse=float(np.sqrt(np.mean(gap**2))))
def step_delta(v):return (v[::2]-.99*v[1::2])/8.
def decomposed(v,valid):
    return v[::2][valid[::2]],step_delta(v)[valid[::2]&valid[1::2]]
def features(mark,h,a,ests,ref,episodes):
    z=basis(a['cv'].astype(float),h)
    assert np.allclose(ests['soft4'],z['h15_b4'])
    return np.stack(list(z.values()),axis=-1),list(z),a['valid'],ref,ests
def train(x,y,valid,terms):
    # Huber-approximating pseudo-Huber, 150 ms reference for time, 0.0375 s
    # for the discounted time difference (in potential units divide by 8).
    # Both are fixed fractions of the 0.15 s nominal control interval.
    z=decomposed(x,valid)
    t=decomposed(y,valid)
    xx=z[0].shape[1]
    def fun(w):
        value=0.
        grad=np.zeros_like(w)
        for j in terms:
            scale=(.15,.0375/8.)[j]
            d=(z[j]@w-t[j])/scale
            a=np.sqrt(1+d*d)
            value+=np.mean(a-1)
            grad+=(z[j].T@(d/a))/scale/len(d)
        return value+.001*np.sum(w*w),grad+.002*w
    fit=minimize(fun,np.ones(xx)/xx,method='SLSQP',jac=True,
           constraints=({'type':'eq','fun':lambda u:u.sum()-1.,'jac':lambda u:np.ones_like(u)},),
           bounds=[(0.,1.)]*xx,options={'ftol':1e-11,'maxiter':1000})
    assert fit.success and np.min(fit.x)>-1e-8 and abs(fit.x.sum()-1)<1e-8,fit.message
    return fit.x.clip(0)/fit.x.clip(0).sum()
def test(weights):
    rng=np.random.default_rng(4163)
    h=np.arange(16)*.30
    const=np.broadcast_to(np.linspace(0,8,1201)[:,None],(1201,len(h)))
    stack=lambda arr:np.stack(list(basis(arr,h).values()),-1)
    assert np.max(abs(stack(const)-const[:,:1]))<1.e-6
    for _ in range(12):
        q=rng.uniform(0.,8.,(128,len(h)))
        e=rng.uniform(-.02,.02,q.shape)
        x,y=stack(q),stack((q+e).clip(0.,8.))
        assert ((0.<=x)&(x<=8.)).all()
        for w in weights.values():
            assert np.max(abs((y-x)@w)-8*np.max(abs(e),axis=1))<=1e-6
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    trainset=collect('standard')
    x,names,valid,y,baselines=features(*trainset)
    weights={k:train(x,y,valid,j) for k,j in {'level':(0,),'step':(1,),'joint':(0,1)}.items()}
    test(weights)
    save(out/'coefficients.csv',[dict(key=k,**{who:w[i] for who,w in weights.items()}) for i,k in enumerate(names)])
    print('nonzero joint',[(k,round(weights['joint'][i],4)) for i,k in enumerate(names) if weights['joint'][i]>.0001])
    targets=[('development','standard','speed')]
    for mode in ('still','cross43','away43','toward43'):
        if (RAW/('speed45_'+mode)/'shadow_1.npz').exists():targets.append((mode,mode,'speed'))
    for mode in ('fresh','hard','early'):
        if (RAW/('check45_'+mode)/'shadow_1.npz').exists():targets.append((mode,mode,'check'))
    stats=[]
    for tag,mode,src in targets:
        db=trainset if tag=='development' else collect(mode,prefix=src)
        x,n,vi,reference,orig=features(*db)
        assert n==names
        arr={**orig,'soft2':basis(db[2]['cv'].astype(float),db[1])['h15_b2'],
             'soft8':basis(db[2]['cv'].astype(float),db[1])['h15_b8'],
             **{k:x@w for k,w in weights.items()}}
        for wave in ['all',0,1]:
            for step in ['all',4,8,12]:
                active=vi.copy()
                if wave!='all':active &= db[2]['wave']==wave
                if step!='all':active &= (db[0][:,None]//2)==step//2
                a,b=decomposed(reference,active)
                for model,estimate in arr.items():
                    c,d=decomposed(estimate,active)
                    t=error(a,c); f=error(b,d)
                    stats.append(dict(split=tag,wave=wave,step=step,model=model,n=len(c),n_pairs=len(d),
                         **{'time_'+k:v for k,v in t.items()},**{'F_'+k:v for k,v in f.items()},
                         F_large=np.mean(abs(d-b)>.02)))
                    if wave=='all' and step=='all' and model in ['full','one','soft4','cap09','level','step','joint']:
                        print(tag,model,len(a),len(b),'ms/F/1000',*[round(j*1e3,3) for j in (t['mae'],t['bias'],f['mae'],f['rmse'],f['p95'])])
    save(out/'calibration.csv',stats)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
