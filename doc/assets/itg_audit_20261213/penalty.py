"""Post-hoc ablation on recorded margins only. No change to policy or training.
The softened score is the lower envelope of the original estimate and
the lateness-penalized grid. This evaluates the piecewise-linear formula
exactly apart from floating point / repository interpolation tolerance.
"""
from audit import D, np, tau, shape
import csv

def score(m,h,weight):
    # The minimum on a linear segment occurs at an endpoint or at a zero.
    original=tau(m,h)
    if weight is None:
        return original
    return np.minimum(original,(h+weight*np.maximum(-m,0)).min(-1))

def tests():
    rng=np.random.default_rng(129)
    h=np.linspace(0,4.5,16)
    t=np.linspace(0,8,1601)
    for w in [2.,4.,8.]:
        assert np.allclose(score(h-t[:,None],h,w),t,atol=1e-6)
        slope=rng.uniform(1/w,1,(1000,15))
        m=np.column_stack((rng.uniform(-7,0,1000),slope*.3)).cumsum(-1)
        assert np.allclose(score(m,h,w),tau(m,h))
        m=h-rng.uniform(0,8,(10000,16))
        err=rng.normal(0,.02,m.shape)
        assert (abs(score(m+err,h,w)-score(m,h,w))<=w*abs(err).max(-1)+1e-6).all()

def assess(folder,step):
    z=np.load(folder/'grid_0.npz',allow_pickle=False)
    h=z['h'][::4].astype(float)
    m=z['m'][:,:,::4].astype(float)
    live,lift,close=z['flags'].transpose(2,0,1)
    mask=live & ~np.maximum.accumulate(lift,0) & np.vstack((live[1:],np.zeros_like(live[:1])))
    original=score(m,h,None)
    for w in [None,2.,4.,8.]:
        val=score(m,h,w)
        assert np.nanmax(val-original)<1e-6
        f=shape(val[:-1],val[1:])
        perturb=np.maximum(*[abs(score(h-(h-m+e).clip(0,8),h,w)-val) for e in [-.02,.02]])
        if w:
            assert np.nanmax(perturb)<=w*.02+1e-6
        for name,subset in [('all',mask),('skip_first',mask&(np.arange(len(mask))[:,None]>0)),
                            ('command',mask&close),('near',mask&(z['dist'][:-1]<.2)),
                            ('far',mask&(z['dist'][:-1]>.5))]:
            diff=(original-val)[:-1][subset]
            v=f[subset]
            yield [step,w or 'original',name,len(v),int((diff>1e-5).sum()),int((diff>.15).sum()),
                   int((abs(np.diff(val,axis=0)[subset])>1).sum()),int((abs(v)>.2).sum()),
                   np.sqrt(np.mean(v*v)),np.median(abs(v)),np.max(perturb[:-1][subset]),
                   int((perturb[:-1][subset]>1).sum())]

if __name__=='__main__':
    tests()
    with open(D/'penalty.csv','w') as f:
        w=csv.writer(f)
        w.writerow('checkpoint weight subset n changed_states delta_over_150ms jumps_over_1s F_over_02 F_rms F_abs_median max_effect_20ms n_effect_over_1s'.split())
        for step,folder in [(10000,D/'early'),(25000,D/'level03')]:
            w.writerows(assess(folder,step))
    z=np.load(D/'level03/grid_0.npz')
    m=z['m'][22,184,::4].astype(float)
    h=z['h'][::4].astype(float)
    for w in [None,2.,4.,8.]:
        print('plastic_banana', w, [round(score(m-e,h,w).item(),5) for e in [-.02,0,.02]])
