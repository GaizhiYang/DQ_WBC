"""Does a past 120-ms interval at the same candidate add information?
Exploratory single-policy check on the two 50-Hz orientation replays.
"""
from pathlib import Path
import numpy as np, sys
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from scipy.special import expit
from analyse import D,output,auc
from extract import read_one,norm,save
from score_actions import boot

def build(root):
    rows=[]
    for p in sorted((root/'zoom').glob('*-natural/pass')):
        path=p.parent;seed=int(path.name.split('-')[-2])
        x=read_one(path)[0];z=np.load(path/'wave0.npz')['low']
        g=np.load(path/'grasps.npy')
        for event,t in [('force_minus40',x['force10']-.04),('pre_command',x['pre_s'])]:
            ids=np.flatnonzero(t>=.14);n=len(ids)
            end=np.rint(50*t[ids]).astype(int)-1
            a=z[end[:,None]-np.arange(6,-1,-1)[None,:],ids[:,None]].astype(float)
            delta=a[:,:,:3]-a[:,:,3:6]
            last=delta[:,-1]
            rot=Rotation.from_quat(a[:,:,12:16].reshape(-1,4)).as_matrix().reshape(n,7,3,3)
            points=np.einsum('ntij,ncj->ntci',rot,g[ids%45])
            err=delta[:,:,None,:]-points  # n, t=7, candidate=30, world xyz
            mag=norm(err);tau=mag[:,-1].min(-1)
            flexible=mag.min(-1).max(1);fixed=mag.max(1).min(1)
            assert (fixed+1e-8>=flexible).all() and (flexible+1e-8>=tau).all()
            nearest=mag[:,-1].argmin(-1)
            trace=err[np.arange(n),:,nearest]
            past=norm(trace).max(-1)
            along=np.ptp(trace[:,:,1],axis=1)
            planar=norm(trace[:,:,:2]).max(1)
            if event=='pre_command':assert np.allclose(tau,x['pre_g'][ids],atol=1e-5)
            for l,i in enumerate(ids):
                rows.append(dict(seed=seed,event=event,id=i,object=x['object'][i],held=x['held'][i],speed=x['speed0'][i],
                      time=t[i],near_force=int(x['force10'][i]<=t[i]),object_xy=norm(last[l,:2]),z=last[l,2],
                      instant=tau[l],fixed=fixed[l],flexible=flexible[l],gap=fixed[l]-tau[l],
                      last_candidate=past[l],along=along[l],planar=planar[l]))
    save(D/'sync_samples.csv.gz',rows)
def fit(x,y,ridge=1.):
    # Unpenalised intercept; unit Gaussian penalty on all remaining weights.
    def loss(w):
        s=x@w
        penalty=ridge*w.copy();penalty[0]=0
        return np.sum(np.logaddexp(0,s)-y*s)+.5*penalty@w,x.T@(expit(s)-y)+penalty
    m=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-12})
    assert m.success
    return m.x
def analyze():
    x=np.genfromtxt(D/'sync_samples.csv.gz',delimiter=',',names=True,dtype=None,encoding='utf8')
    single=[];stats=[]
    for event in ('force_minus40','pre_command'):
        a=x[x['event']==event];y=a['held']
        train=a['seed']==26517;test=a['seed']==28181
        assert np.all(train|test)
        for sub in (train,test):
            data=a[sub]
            for key in ('instant','fixed','flexible','last_candidate','along','planar','object_xy'):
                v=data[key];h=data['held']
                single.append(dict(event=event,seed=data['seed'][0],signal=key,n=len(h),success=h.sum(),
                                held_md=np.median(v[h==1]),miss_md=np.median(v[h==0]),auc=auc(v,h),
                                within_object=auc(v,h,data['object']),inside5=(v<.05).sum(),held_inside5=h[v<.05].sum()))
        obj=(a['object'][:,None]==np.unique(a['object'])[None,:]).astype(float)
        raw={'abs_speed':abs(a['speed']),'axis':np.sign(a['speed'])}
        def design(keys):
            z=np.column_stack([raw[k] if k in raw else a[k] for k in keys])
            v=(z-z[train].mean(0))/np.maximum(z[train].std(0),1e-8)
            return np.column_stack([np.ones(len(z)),obj,v])
        start=['instant','object_xy','z','abs_speed','axis']
        for label,keys in [('pose',start),('pose+fixed',start+['fixed']),('pose+flexible',start+['flexible']),
                           ('pose+along',start+['along']),('pose+planar',start+['planar']),
                           ('pose+fixed+along',start+['fixed','along'])]:
            z=design(keys)
            w=fit(z[train],y[train]);s=z[test]@w;h=y[test]
            pr=expit(s)
            loss=np.logaddexp(0,s)-h*s
            if label=='pose':ref=loss
            lo,hi=boot(loss-ref,a['id'][test])
            stats.append(dict(event=event,estimator=label,fit_n=train.sum(),test_n=test.sum(),avg_log_loss=loss.mean(),
                               gain_vs_pose=(ref-loss).mean(),lo=-hi,hi=-lo,brier=np.mean((pr-h)**2),
                               auc=auc(-pr,h),within_object=auc(-pr,h,a['object'][test])))
    output('sync.csv',single);output('sync_conditional.csv',stats)
if __name__=='__main__':
    if len(sys.argv)>1:
        assert sys.argv[1]=='--build'
        build(Path(sys.argv[2]))
    analyze()

