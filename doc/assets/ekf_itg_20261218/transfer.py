"""Does a robot-time prior help after capacity and geometry are controlled?
Fit with regular (unperturbed) episodes only. The choice of fields is fixed
before the second test. A second diagnostic checks eventual grasp success.
"""
from pathlib import Path
import argparse, numpy as np, torch
from passage import data,fit,info,by_deadline,write_csv,qstats,cluster,TRAIN
from torch.nn.functional import one_hot
from pause import concatenate
TAGS=['history','rel_cv','rel','geometry','clock','copy','current','cv_both','world_cv','both']
def pick(x,tag):
    # Keep 64 channels in every variant. Critically, T and distance use
    # the same candidate set and the same physical world forecast.
    a=x[:,:64].clone()
    if tag=='history':a[:,22:]=0;return a
    if tag in ('cv_both','rel_cv'):a[:,37:52]=a[:,22:37]
    a[:,22:37]=0
    if tag in ('rel','rel_cv'):a[:,52:]=0;return a
    if tag in ('world_cv','cv_both'):
        a[:,52:55]=x[:,61:64]
        a[:,58:61]=x[:,64:67]
    elif tag=='geometry':a[:,52:55]=0
    elif tag=='clock':a[:,58:61]=0
    elif tag=='current':a[:,52:55]=x[:,55:58]
    elif tag=='copy':a[:,52:55]=x[:,58:61]
    elif tag!='both':raise KeyError(tag)
    a[:,55:58]=0;a[:,61:64]=0
    return a
def losses(prob,d):
    f,pr=by_deadline(prob)
    hit=d['t0'][:,None]<=np.array([15,30,45])
    return dict(arrival=np.square(f-hit).mean(-1),lost=np.square(pr-(d['loss']>0)).mean(-1))
def evaluate(p,dest,tests,seed=38101):
    x,g,lbl,domain=data(p,seed,True,True)
    y=lbl[:,0];success=lbl[:,1].bool()
    assert len(y)==38058
    held=[data(p,n,False,True) for n in tests]
    z=torch.cat([v[0] for v in held])
    allmeta=[]
    for n,v in zip(tests,held):
        m=v[-1];m['seed']=np.full(len(m['e']),n)
        assert np.array_equal((m['t0'][:,None]<=np.array([15,30,45])).astype(int)-
                   (m['t1'][:,None]<=np.array([15,30,45])).astype(int),m['loss'])
        allmeta.append(m)
    d=concatenate(allmeta)
    print('ordinary states:',len(x),'test:',len(z),'hist',torch.bincount(y),flush=True)
    results={};soft={}
    for name in TAGS:
        a,b=pick(x,name),pick(z,name)
        values=fit(a,y,torch.cat((b,a)))
        results[name]=values[:len(z)]
        soft[name]=values[len(z):]
        print('forecast',name,info(d,results[name],name)['lost_auc'],flush=True)
    for name in ('rel','geometry','both','cv_both'):
        mix=.5*one_hot(y,num_classes=7).float()+.5*soft[name]
        results['student_'+name]=fit(pick(x,'rel'),mix,pick(z,'rel'))
        print('student',name,info(d,results['student_'+name],name)['lost_auc'],flush=True)
    rows=[];delta=[]
    scopes=[(str(t),d['seed']==t) for t in tests]
    if len(tests)>1:scopes.append(('pooled',d['seed']>0))
    for split,mask in scopes:
        obj=d['obj'][mask]
        for name,prob in results.items():
            for case in ['all']+list(TRAIN):
                sl=mask if case=='all' else (mask&(d['case']==case))
                row=info(d,prob,name,case,sl,'ordinary')
                rows.append(dict(seed=split,**row))
        for key,refs in [('both',['geometry','clock','rel','cv_both','world_cv','copy','current']),
                         ('student_both',['rel','student_rel','student_geometry','student_cv_both'])]:
            a=losses(results[key].numpy(),d)
            for ref in refs:
                b=losses(results[ref].numpy(),d)
                for metric in a:
                    dif=(a[metric]-b[metric])[mask]
                    m,l,h=cluster(np.bincount(obj,weights=dif,minlength=45),np.bincount(obj,minlength=45))
                    delta.append(dict(seed=split,metric=metric,method=key,ref=ref,brier_diff=m,lo=l,hi=h))
    write_csv(dest/'transfer.csv',rows)
    write_csv(dest/'transfer_delta.csv',delta)
    # If first entry only counts when followed by a successful hold, is the
    # opportunity window a score of losing success? No gain is assumed.
    yc=torch.where(success,y,torch.full_like(y,6))
    hold_models={name:fit(pick(x,name),yc,pick(z,name)) for name in ('rel','geometry','both')}
    hold=[]
    for label,model in [('entry',{k:results[k] for k in hold_models}),('entry_and_hold',hold_models)]:
        for name,prob in model.items():
            for split,i in scopes:
                f,pr=by_deadline(prob[i].numpy())
                s=d['s0'][i];alt=d['s1'][i]
                hit=(d['t0'][i,None]<=np.array([15,30,45]))&s[:,None]
                paused=(d['t1'][i,None]<=np.array([15,30,45]))&alt[:,None]
                risk=pr.sum(-1)
                hold.append(dict(seed=split,label=label,method=name,n=len(s),baseline=s.mean(),pause=alt.mean(),
                    lost_count=int((s&~alt).sum()),gain_count=int((~s&alt).sum()),
                    entry_hold_brier=((f-hit)**2).mean(),entry_hold_lost_auc=qstats(hit&~paused,pr),
                    hold_lost_auc=qstats(s&~alt,risk),among_normal_success=qstats(~alt[s],risk[s]),
                    harm_top_quarter=(s.astype(float)-alt)[risk>=np.quantile(risk,.75)].mean(),
                    harm_low_quarter=(s.astype(float)-alt)[risk<=np.quantile(risk,.25)].mean()))
    write_csv(dest/'hold.csv',hold)
    np.savez_compressed(p/'transfer.npz',**d,**{k:v.numpy() for k,v in results.items()},
              **{'held_'+k:v.numpy() for k,v in hold_models.items()})
if __name__=='__main__':
    torch.set_num_threads(2)
    ap=argparse.ArgumentParser()
    ap.add_argument('p',type=Path);ap.add_argument('dest',type=Path)
    ap.add_argument('--tests',type=int,nargs='+',default=[38137,38189])
    args=ap.parse_args()
    evaluate(args.p,args.dest,args.tests)
