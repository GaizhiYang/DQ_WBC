"""Controlled re-use of ordinary trajectories for predicting one-step harm.
Four disjoint sets of low-budget paired interventions, all evaluated on the
same held-out trajectories. Initializations are ensembled, not RL seeds.
"""
from pathlib import Path
import argparse
import numpy as np
import torch
from student import dataset,teacher,tune,INITS,report,write_csv
from evidence import cluster

KEYS=['history','raw','longer','EKF_T','slack','reach_by','cand5_clock','obj10_clock','static_clock',
      'distance_clock','fast_clock','cv_clock','priv_clock','dual','history_slack']
def run(p,dest,test_seed=38137):
    dev=dataset(p,38101);test=dataset(p,test_seed)
    print('states',len(dev['all_x']),'train',len(dev['x']),'test',len(test['x']),'width',dev['width'],dev['x'].shape,flush=True)
    rows=[];stacks=[];by_case=[];out={}
    ytest=test['paired']['cand5']
    slots=dev['paired']['episode']//45
    for key in KEYS:
        nets=[teacher(dev,key,s) for s in INITS]
        scores=[];outputs=[]
        for f in (0,1,2,3,4):
            sel=slots//3==f if f<4 else slots>=0
            y=torch.as_tensor(dev['paired']['cand5'][sel]).long()
            preds=[tune(net,dev['x'][sel],y,test['x'],s,dev['width'] if key.startswith('history') else 999,
                        epochs=128 if key=='longer' else 32) for net,s in zip(nets,INITS)]
            prob=np.mean(preds,axis=0)
            row=report(dict(key=key,fold=f if f<4 else 'all',fit=len(y)),ytest,prob)
            rows.append(row)
            outputs.append(prob[:,:,2])
            scores.append(row)
            for case in np.unique(test['paired']['case']):
                ids=test['paired']['case']==case
                by_case.append(report(dict(key=key,fold=row['fold'],case=case),ytest[ids],prob[ids]))
        out[key]=np.stack(outputs)
        row=dict(key=key,auc=np.mean([r['auc'] for r in scores[:4]]),
                 min_auc=min(r['auc'] for r in scores[:4]),max_auc=max(r['auc'] for r in scores[:4]),
                 fixed_h_auc=np.mean([r['base_auc'] for r in scores[:4]]),
                 brier=np.mean([r['brier'] for r in scores[:4]]),auc_full=scores[4]['auc'],
                 brier_full=scores[4]['brier'])
        print(key,*[round(row[k],5) for k in ('auc','min_auc','max_auc','fixed_h_auc','brier','auc_full','brier_full')],flush=True)
        stacks.append(row)
    write_csv(dest/'control_folds.csv',rows)
    write_csv(dest/'controls.csv',stacks)
    write_csv(dest/'control_cases.csv',by_case)
    np.savez_compressed(p/('controls_%d.npz'%test_seed),**out,**test['paired'])
    paired=[]
    ids=test['paired']['obj']
    for sl,fit in [(slice(0,4),'quarter'),(slice(4,5),'all')]:
        def err(key):return ((out[key][sl]-(ytest>0)[None])**2).mean(axis=(0,2))
        for key in KEYS:
            diff=err('slack')-err(key)
            mean,lo,hi=cluster(np.bincount(ids,weights=diff,minlength=45),np.bincount(ids,minlength=45))
            paired.append(dict(train=fit,baseline=key,brier_slack_minus_base=mean,lo=lo,hi=hi))
    write_csv(dest/'control_delta.csv',paired)
if __name__=='__main__':
    torch.set_num_threads(2)
    ap=argparse.ArgumentParser()
    ap.add_argument('p',type=Path);ap.add_argument('dest',type=Path)
    ap.add_argument('--test_seed',type=int,default=38137)
    args=ap.parse_args()
    run(args.p,args.dest,args.test_seed)
