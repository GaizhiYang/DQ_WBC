"""Report matched effects. Success depends on the logged task, not on the secondary geometric diagnostic."""
from pathlib import Path
import csv, gzip
from collections import Counter
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist
from logs import HERE, save, RUNS

E=HERE/'eval'
SIX='green_bowl doraemon_bowl soap_dish bowl plate_holder clear_box'.split()

def load_csv(f):
    with (gzip.open(f,'rt') if f.name.endswith('.gz') else f.open()) as h:
        return list(csv.DictReader(h))
def array(r,k):
    return np.array([float(x[k]) if x[k]!='' else np.nan for x in r])
def score(r):
    return np.array([x['success']=='True' for x in r])

def success_counts():
    r=load_csv(HERE/'curves.csv')
    rows=[]
    for m in RUNS:
        src=[x for x in r if x['model']==m]
        wins=array(src,'pick_up')*240*8192/50
        assert np.abs(wins-wins.round()).max()<.002
        for start,end in [(0,9600),(0,19200),(16800,19200),(0,23760),(27600,30000)]:
            if end<=len(src)*240:
                w=wins.round().astype(int)[start//240:end//240].sum()
                rows.append(dict(model=m,start_exclusive=start,end=end,steps=(end-start)*8192,
                                 inferred_successes=w,per_1k=1000*w/8192/(end-start)))
    save('training_output',rows)

def geometry():
    data=load_csv(HERE/'objects.csv')
    g=np.load(HERE.parents[2]/'DQ_high-level/data/asset/d1_shapes/inputs_v1.npz')
    objects=[x['object'] for x in data if x['end']=='30000']
    spread=np.array([pdist(g['grasp/'+o][:30,:3,3]).mean()*100 for o in objects])
    sort=np.argsort(spread)
    rows,relations=[],[]
    for j,o in enumerate(objects):
        x=dict(object=o,spread_cm=spread[j],observed_open10=int(o in SIX))
        for end in ['19200','30000']:
            rec=next(d for d in data if d['object']==o and d['end']==end)
            for m in ('NDT' if end=='19200' else 'T'):
                x['train_I_minus_'+m+'_'+end]=float(rec['I'])-float(rec[m])
        for step in (25000,30000):
            for m in 'TI':
                group=[x for x in load_csv(E/(m+str(step)+'.csv.gz')) if x['object']==o]
                x[m+str(step)+'_successes']=int(score(group).sum())
                x[m+str(step)+'_open10']=sum(bool(row['open_high_near10_s']) for row in group)
            x['eval_I_minus_T_'+str(step)]=100*(x['I'+str(step)+'_successes']-x['T'+str(step)+'_successes'])/len(group)
        rows.append(x)
    for k in rows[0]:
        if 'minus' in k:
            delta=array(rows,k)
            relations.append(dict(effect=k,spearman=spearmanr(delta,spread)[0],
                after_dropping_top_3=spearmanr(delta[sort[:-3]],spread[sort[:-3]])[0],
                compact=delta[sort[:13]].mean(),spread=delta[sort[13:]].mean()))
    save('geometry',[rows[j] for j in sort[::-1]])
    save('relations',relations)

def phase(r,model,group):
    s=score(r)
    outcomes=Counter(x['outcome'] for x in r)
    near,up,geo,opened,strict,first,sec=[array(r,k) for k in
        ('first_near_s','first_high_near_s','high_near10_s','open_high_near10_s','open_high_near10_full_s','first_lift_s','seconds')]
    lift=np.isfinite(first)
    assert np.all(lift[s]) and np.all(np.isfinite(geo[s]))
    def count(x): return int(np.isfinite(x).sum())
    def med(x): return np.nanmedian(x) if count(x) else ''
    return dict(model=model,group=group,n=len(s),success=s.sum(),sr=100*s.mean(),near=count(near),
                high_near=count(up),geom10=count(geo),open10=count(opened),open10_full=count(strict),
                fail_after_open10=count(opened[~s]),once_lifted=lift.sum(),not_held=sum(lift&~s),
                arm=outcomes['arm_tracking_fail'],fell=outcomes['object_fell'],chassis=outcomes['chassis_collision'],
                physx=outcomes['physics_failed'],median_s_success=med(sec[s]),near_s=med(near),
                high_near_s=med(up),lift_s=med(first),success_by6_s=sum(s&(sec<=6.00001)),success_by7_s=sum(s&(sec<=7.00001)),
                success_by8_s=sum(s&(sec<=8.00001)),max_rise_m=med(array(r,'max_rise_near_m')),
                first_cmd=med(array(r,'first_high_near_command')),actual_width_m=med(array(r,'first_high_near_aperture')),
                extra_lifting=med(array(r,'extra_lifting_above20_open_near')),saved_by_cap=med(array(r,'cap20_lifting_saved')))

def match(a,b,ra,rb,rng):
    za,zb=[np.load(E/(m+'_check.npz')) for m in [a,b]]
    k=min(len(za['t']),len(zb['t']))
    assert za['seed']==zb['seed']
    assert np.array_equal(za['t'][:k],zb['t'][:k])
    assert len(ra)==len(rb)
    assert all((x['object'],x['env_id'],x['initial_sha256'])==(y['object'],y['env_id'],y['initial_sha256']) for x,y in zip(ra,rb))
    ans=[]
    for group in ('all','six','rest','slow','fast','positive','negative'):
        belt=array(ra,'belt_vy_mps')
        six=np.array([r['object'] in SIX for r in ra])
        use=dict(all=np.ones(len(six),bool),six=six,rest=~six,slow=abs(belt)<.4,fast=abs(belt)>=.4,
                 positive=belt>0,negative=belt<0)[group]
        aa,bb=score(ra)[use],score(rb)[use]
        both=aa&bb
        d=aa.astype(float)-bb
        row=dict(A=a,B=b,group=group,n=use.sum(),A_success=aa.sum(),B_success=bb.sum(),A_only=sum(aa&~bb),
            B_only=sum(bb&~aa),both=both.sum(),neither=sum(~aa&~bb),A_minus_B_pp=100*d.mean(),lo='',hi='')
        if group=='all':
            # Resample matched episodes within each object, preserving all 26 object quotas.
            q=d.reshape(-1,26)
            samples=sum(rng.choice(col,(10000,len(col))).sum(1) for col in q.T)
            row['lo'],row['hi']=np.percentile(100*samples/len(d),[2.5,97.5])
        for key in ['first_near_s','first_high_near_s','first_lift_s','seconds']:
            va,vb=array(ra,key)[use][both],array(rb,key)[use][both]
            row['A_'+key]=np.median(va)
            row['B_'+key]=np.median(vb)
            row['paired_delta_'+key]=np.median(va-vb)
        ans.append(row)
    return ans

def evals():
    data={f.name.split('.')[0]:load_csv(f) for f in sorted(E.glob('*.csv.gz'))}
    phases,pairs,deadlines,checks=[],[],[],[]
    for m,r in data.items():
        z=np.load(E/(m+'_check.npz'))
        issues=z['physx']
        checks.append(dict(model=m,n=len(r),seed=int(z['seed']),reported_physx=len(issues),
            through_scored_end=sum(i[1]<=i[2] for i in issues)))
        groups=dict(all=r,six=[x for x in r if x['object'] in SIX],rest=[x for x in r if x['object'] not in SIX],
                   open10=[x for x in r if x['open_high_near10_s']])
        for o in dict.fromkeys(x['object'] for x in r):
            groups[o]=[x for x in r if x['object']==o]
        for key,group in groups.items():
            if group: phases.append(phase(group,m,key))
        for t in np.arange(4.5,14.51,.1):
            n=sum(score(r)&(array(r,'seconds')<=t+.00001))
            deadlines.append(dict(model=m,t=round(t,1),success=n,percent=100*n/len(r)))
    rng=np.random.default_rng(12019)
    for a,b in [('I30000','T30000'),('I25000','T25000'),('repeat_T30000','T30000'),('repeat_I30000','I30000'),
                ('N20000','T30000'),('D15000','T30000')]:
        if a in data and b in data:
            pairs.extend(match(a,b,data[a],data[b],rng))
    save('phases',phases)
    save('pairs',pairs)
    save('deadlines',deadlines)
    save('checks',checks)

def cross():
    rows=[]
    for m in ['T25000','I25000']:
        z=np.load(E/(m+'_cross.npz'))
        tau,alt,valid,switch,jump,err,now,hi,h0=z['a'].transpose(2,0,1)
        assert err[z['sel']].max()<.001
        group=np.array([x['object'] in SIX for x in load_csv(E/(m+'.csv.gz'))])
        for name,mask in [('all',True),('six',group),('rest',~group)]:
            sel=z['sel'] & (valid>0)&mask
            change=(alt-tau)[sel]*1000
            rows.append(dict(model=m,group=name,n=sel.sum(),change_candidate_pct=100*switch[sel].mean(),
                jump_gt5cm_pct=100*(jump[sel]>.05).mean(),mean_ms=change.mean(),median_ms=np.median(change),
                p95_ms=np.percentile(change,95),over50ms_pct=100*(change>50).mean(),max_check_ms=1000*err[sel].max()))
    save('crossings',rows)

if __name__=='__main__':
    success_counts()
    geometry()
    evals()
    cross()
