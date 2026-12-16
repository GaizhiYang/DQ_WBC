"""Post hoc guard against improving a step-error metric by shrinking the signal."""
import numpy as np,sys,csv
from pathlib import Path
from paired import HERE,save
from shadow_metrics import collect
from calibrate import features,step_delta
def main(out):
    out.mkdir(exist_ok=True,parents=True)
    weights=list(csv.DictReader(open(HERE/'coefficients.csv')))
    results=[]
    gains={}
    for m in ['standard','fresh','hard','early','cross43','away43','toward43','still']:
        z=collect(m,prefix='check' if m in ['fresh','hard','early'] else 'speed')
        marks,h,info,models,ref,episodes=z
        x,keys,valid,y,base=features(*z)
        assert keys==[r['key'] for r in weights]
        ok=valid[::2]&valid[1::2]
        def to_reward(v):return step_delta(v)[ok]-.01
        f=to_reward(ref)
        preds={k:to_reward(v) for k,v in models.items()}
        for name in ('joint','step','level'):
            preds[name]=to_reward(x@np.array([float(i[name]) for i in weights]))
        preds.update(soft2=to_reward(x[:,:,keys.index('h15_b2')]),soft8=to_reward(x[:,:,keys.index('h15_b8')]),
                     zero=np.zeros_like(f),reference=f)
        # Controls: one constant gain per signal chosen using development only.
        # The L1 minimizer is a weighted median of f_ref / f_est.
        for label in ('full','one','soft4','joint'):
            p=preds[label]
            if m=='standard':
                keep=np.abs(p)>1.e-12
                ratio=f[keep]/p[keep]
                w=np.abs(p[keep])
                ix=np.argsort(ratio)
                alpha=ratio[ix[np.searchsorted(w[ix].cumsum(),.5*w.sum())]]
                gains[label+'_L1gain']=max(0.,alpha)
                gains[label+'_L2gain']=max(0.,(p*f).sum()/(p*p).sum())
                gains[label+'_RMSgain']=np.sqrt(np.mean(f*f)/np.mean(p*p))
            for kind in ('_L1gain','_L2gain','_RMSgain'):
                preds[label+kind]=p*gains[label+kind]
        for cutoff in (0.,.005,.01):
            sub=np.abs(f)>cutoff
            target=f[sub]
            for name,p in preds.items():
                pred=p[sub]
                error=np.abs(pred-target)
                # A sign of 0 counts as no directional agreement.
                r=dict(split=m,threshold=cutoff,model=name,gain=gains.get(name,1.),n=sub.sum(),mean_ref=target.mean(),
                       mean_pred=pred.mean(),ref_std=target.std(),pred_std=pred.std(),
                       std_ratio=pred.std()/target.std(),mae=error.mean(),median_abs_error=np.median(error),
                       rmse=np.sqrt((error**2).mean()),top5pct_error_share=np.sort(error)[-int(np.ceil(.05*len(error))):].sum()/error.sum() if error.sum()>0. else '',
                       positive_ref_fraction=np.mean(target>0),sign_accuracy=np.mean(target*pred>0.),
                       hit_positive=np.mean(pred[target>0]>0),hit_negative=np.mean(pred[target<0]<0),
                       linear_corr=np.corrcoef(pred,target)[0,1] if pred.std()>1e-12 else '')
                r['balanced_sign']=.5*(r['hit_positive']+r['hit_negative'])
                results.append(r)
                if cutoff==.005 and m in ['fresh','hard','early'] and name in ('soft4','full','joint','one','zero'):
                    print(m,name,r['n'],*[round(r[k],5) for k in ['mae','median_abs_error','std_ratio','sign_accuracy','balanced_sign','top5pct_error_share']])
    save(out/'direction.csv',results)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
