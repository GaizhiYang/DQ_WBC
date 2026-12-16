"""Does full search add held-out deadline information after a one-query update?
Diagnostic linear probes, not policy training. Uses the two pre-existing
30-object noncompact grid archives, and keeps related objects in the same fold.
"""
import numpy as np
import csv,sys
from pathlib import Path
from paired import HERE,save,col,deadline
SRC=HERE.parent/'itg_audit_20261213'
FAMILIES=['green_cup blue_cup orange_cup mug','green_bowl doraemon_bowl bowl yellow_bowl',
          'lipton_tea pink_tea_box blue_tea_box','book_holder_3 plate_holder',
          'power_drill phillips_screwdriver','plastic_lemon plastic_apple plastic_banana plastic_orange plastic_peach',
          'cleanser bleach_cleanser blue_moon magic_clean','sugar_box suger_1',
          'clear_box soap_dish','pitcher','potato_chip_1']
FAM={o:i for i,names in enumerate(FAMILIES) for o in names.split()}
DEAD=[4,4.5,5,5.5,6,8]
def data(folder,marks):
    with open(folder/'episodes.csv') as f:r=sorted(csv.DictReader(f),key=lambda z:int(z['env_id']))
    obj=col(r,'object',str)
    assert len(obj)==1020 and set(obj)==set(FAM) and np.array_equal(col(r,'env_id',int),np.arange(len(obj)))
    elapsed=col(r,'seconds')
    steps=col(r,'steps',int)
    success=col(r,'success',bool)
    event=np.where(success,elapsed,np.inf)
    z=np.load(folder/'grid_0.npz')
    live,lift,close=z['flags'].transpose(2,0,1)
    assert (live.sum(0)==steps).all() and (close.sum(0)==col(r,'closure_found',bool)).all()
    h=z['h'][::4].astype(float)
    m=z['m'][:,:,::4].astype(float)
    t=h-m
    d=z['dist'].astype(float)
    full=z['tau'].astype(float)
    frames={}
    for k in marks:
        # At the end of step k and before issuing the next action.
        active=live[k] & ~(close[:k]|lift[:k]).any(0)
        part=t[k,active]
        q=part[:,0]
        idx=np.abs(h[None,:]-q[:,None]).argmin(1)
        one=part[np.arange(len(q)),idx]
        soft=np.minimum(full[k,active],(h+4*np.maximum(-m[k,active],0)).min(1))
        xdist=d[k-3:k+1,active].T
        stat=t[k-3:k+1,active,0].T
        base=np.c_[xdist,stat]
        delta=full[k,active]-q
        designs={'dist':xdist,'base':base,'fixed06':np.c_[base,part[:,2]-q],
                 'one':np.c_[base,one-q],'full':np.c_[base,delta],'soft':np.c_[base,soft-q],
                 'one_full':np.c_[base,one-q,delta]}
        labels=np.column_stack([deadline(event[active],j).astype(float) for j in DEAD]+[success[active],
                              success[active]*(.99**(steps[active]-k-1))])
        frames[k]=(obj[active],designs,labels)
    return frames
def predict(x,y,rows,test,penalty):
    scale=x[rows].std(0)
    z=(x-x[rows].mean(0))/np.maximum(1.e-5,scale)
    f=z[rows]
    offset=y[rows].mean(0)
    coefs=np.linalg.solve(f.T@f+penalty*np.eye(z.shape[1]), f.T@(y[rows]-offset))
    return np.clip(offset+z[test]@coefs,0.,1.)
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    entries=[]
    save(out/'families.csv',[dict(object=o,fold=i) for o,i in sorted(FAM.items())])
    for label,folder in [('10k','early'),('25k','level03')]:
        dat=data(SRC/folder,[4,8,12])
        for tick,(obj,X,y) in dat.items():
            folds=np.array([FAM[o] for o in obj])
            for reg in [1,10,100]:
                preds={name:np.zeros_like(y) for name in X}
                for fold in np.unique(folds):
                    test=folds==fold
                    for name,x in X.items():
                        preds[name][test]=predict(x,y,~test,test,reg)
                errors={name:(est-y)**2 for name,est in preds.items()}
                for task,idx in [('Brier6dead',list(range(len(DEAD)))),('final',[-2]),('G99',[-1])]+[(f'F{d}',[i]) for i,d in enumerate(DEAD)]:
                    loss={name:err[:,idx].mean(1) for name,err in errors.items()}
                    # Equal-object mean of within-object held-out errors.
                    oo=sorted(set(obj))
                    value={key:np.array([err[obj==o].mean() for o in oo]) for key,err in loss.items()}
                    scores={key:v.mean() for key,v in value.items()}
                    row=dict(checkpoint=label,step=tick,task=task,lambda_ridge=reg,n=len(obj),n_objects=len(oo),**scores)
                    for x,b in [('one','base'),('full','base'),('full','one'),('one_full','one'),('soft','full')]:
                        row[f'{x}_vs_{b}_pct']=100*(1-scores[x]/scores[b])
                        row[f'{x}_vs_{b}_wins']=np.sum(value[x]<value[b])
                    entries.append(row)
                    if reg==10 and task=='Brier6dead':
                        print(label,tick,len(obj),*[f'{k}={v:.5f}' for k,v in scores.items()], 'vsONE',round(row['full_vs_one_pct'],2),round(row['one_full_vs_one_pct'],2))
    save(out/'information.csv',entries)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
