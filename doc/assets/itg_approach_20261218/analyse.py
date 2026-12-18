"""Summarize experiment pairs. Run without arguments on the bundled compressed evidence.
Use --build SCRATCH after replay.sh and extract.py to regenerate the compact inputs.
No policy fitting or environment changes happen here.
"""
import csv, gzip, hashlib, io, re, sys
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
MAIN='4d6083a'
OLD='fdbde61'
spans={'early':(4,9),'late':(10,18),'mid':(10,15),'near':(16,21),'grip':(22,27)}
fields="""id object speed0 belt_end y steps duration held lift outcome close hold6 pre_lift_s height0 obj20 obj10
cand05 cand03 hires30 hires20 hires10 hires_vy hires_vxy hires_lag force02 force10 force30 twin
r20_g r20_speed_y r20_vy r20_ee_y r20_rel_y_origin r20_delta_belt r20_gap_y r20_relxy r20_side r20_next
r20_miss r20_tube r20_drift15 r20_drift30 r20_planar30 r10_speed_y r30_speed_y
pre_s pre_g pre_speed_y pre_d pre_relxy post_speed_y post_g post_relxy bf_d bf_y bf_xy bf_window
bf_xy240 bf_xy160 bf_xy120 bf_xy80 bf_absy bf_speedxy bf_projected lag10 lag16 lag20 ee_y10 ee_y16 ee_y20
base_y10 base_y16 q4_10 toward4_10 dist10 dist16 v8 v12 v16""".split()

def output(name,rows):
    rows=list(rows)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (D/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        for r in rows:
            w.writerow({k:format(v,'.8g') if isinstance(v,(np.floating,float)) else v for k,v in r.items()})

def hash_arr(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def rebuild(scratch):
    files=[f for f in sorted(scratch.glob('*/pass')) if (scratch/'reduced'/(f.parent.name+'.npz')).exists()]
    checks=[]
    for short,ext in [('trials',''),('timing_inputs','.times')]:
        with (D/(short+'.csv.gz')).open('wb') as out, gzip.GzipFile(filename='',mode='wb',fileobj=out,mtime=0) as gz, io.TextIOWrapper(gz,encoding='utf8',newline='') as f:
            w=None
            for flag in files:
                group=flag.parent.name
                ver,model,seed,mode=group.split('-')
                key=model[0];step=int(model[1:])
                loc=scratch/'reduced'
                path=loc/(group+ext+'.csv.gz')
                if ext and (key!='I' or step!=20000 or mode in spans):continue
                with gzip.open(path,'rt',encoding='utf-8') as s:
                    data=csv.DictReader(s)
                    names=data.fieldnames if ext else fields
                    if w is None:
                        w=csv.DictWriter(f,['trial']+names)
                        w.writeheader()
                    for row in data:w.writerow(dict(trial=group,**{k:row[k] for k in names}))
                if ext:continue
                other=group.replace('-'+model+'-','-'+('I' if key=='G' else 'G')+str(step)+'-')
                if not (scratch/other/'pass').exists():continue
                a=np.load(loc/(group+'.npz'));b=np.load(loc/(other+'.npz'))
                count=min(len(a['t']),len(b['t']))
                n=len(a['init'])
                assert np.array_equal(a['init'],b['init']) and np.array_equal(a['t'][:count],b['t'][:count]),group
                log=(scratch/(group+'.log')).read_text()
                counter=re.search(r'altered valid forecast frames (\d+)',log)
                assert counter or (mode=='natural' and ver==OLD) # pre-mask run
                erased=int(counter[1]) if counter else 0
                lo,hi=spans.get(mode,(1,0))
                assert erased==(hi-lo+1)*n,(group,erased)
                # Ensure the perturbation starts from the identical initial state and
                # physical history as natural or the same initial constant speed.
                ref={'up':'slow','down':'fast'}.get(mode,'natural')
                anchor=f'{ver}-{key}20000-{seed}-{ref}'
                c=np.load(loc/(anchor+'.npz'))
                k=min(len(c['t']),len(a['t']))
                assert np.array_equal(c['t'][:k],a['t'][:k])
                prefix=None
                if mode in spans or mode in ('up','down'):
                    assert np.array_equal(c['init'],a['init'])
                    idx=lo if mode in spans else 8
                    aa=np.load(scratch/group/'wave0.npz')['high'][:idx+1]
                    cc=np.load(scratch/anchor/'wave0.npz')['high'][:idx+1]
                    prefix=np.max(abs(aa-cc))
                elif mode=='natural':assert np.array_equal(c['init'],a['init'])
                checks.append(dict(trial=group,n=n,init_sha=hash_arr(a['init']),pair_common_steps=count-1,
                                   pair_clock_sha=hash_arr(a['t'][:count]),reference=anchor,max_prefix_delta=prefix,
                                   altered=erased,valid_per_env=erased/n,first_pose_s=a['t'][lo] if hi else '',
                                   last_pose_s=a['t'][hi] if hi else '',step8_s=a['t'][8],step12_s=a['t'][12],
                                   step16_s=a['t'][16],step20_s=a['t'][20]))
    output('checks.csv',checks)

def load(name):
    x=np.genfromtxt(D/(name+'.csv.gz'),delimiter=',',names=True,encoding='utf-8',dtype=None)
    groups={}
    for tag in np.unique(x['trial']):
        ver,model,seed,mode=tag.split('-')
        groups[(ver,int(seed),int(model[1:]),mode,model[0])]=x[x['trial']==tag]
    return groups

def rates(a,b):
    assert np.array_equal(a['id'],b['id']) and np.array_equal(a['object'],b['object'])
    assert np.all(a['y']==b['y'])
    n=len(a);d=b['held']-a['held']
    return dict(n=n,G=a['held'].sum(),I=b['held'].sum(),G_pct=100*a['held'].mean(),I_pct=100*b['held'].mean(),
                delta_pp=100*d.mean(),only_G=(d<0).sum(),only_I=(d>0).sum(),both=(a['held']*b['held']).sum(),
                neither=((1-a['held'])*(1-b['held'])).sum())
def bootstrap(d,obj,seed=20261218):
    # Paired per-object success differences, equal object weight.
    delta=np.array([d[obj==key].mean() for key in np.unique(obj)])
    rng=np.random.default_rng(seed)
    boot=rng.choice(delta,(20000,len(delta))).mean(1)
    return dict(win_objects=(delta>0).sum(),tie_objects=(delta==0).sum(),loss_objects=(delta<0).sum(),
                object_boot_lo_pp=np.quantile(boot,.025)*100,object_boot_hi_pp=np.quantile(boot,.975)*100)
def auc(x,y,objects=None):
    # Chance the success gets a smaller error than the failure, midrank for ties.
    if objects is not None:
        a=np.array([auc(x[objects==key],y[objects==key]) for key in np.unique(objects)])
        return np.nanmean(a) if np.isfinite(a).any() else np.nan
    j=np.isfinite(x);yy=y[j];n=yy.sum();m=len(yy)-n
    if n*m==0:return np.nan
    return (rankdata(-x[j])[yy==1].sum()-n*(n+1)/2)/(n*m)

def pairs(tr):
    agg=[];stages=[];bins=[];items=[];rank=[];causes=[];switch=[]
    for ver,seed,step,mode,m in sorted(tr):
        if m!='G' or (ver,seed,step,mode,'I') not in tr:continue
        a=tr[ver,seed,step,mode,'G'];b=tr[ver,seed,step,mode,'I']
        meta=dict(rev=ver,seed=seed,step=step,case=mode)
        assert np.all(a['speed0']==b['speed0']) and np.all(a['belt_end']==b['belt_end'])
        assert np.all(a['id']==np.arange(len(a))) and np.all(a['object']==a['object'][np.arange(len(a))%45])
        assert np.unique(a['object']).size==45
        r=dict(**meta,**rates(a,b),**bootstrap(b['held']-a['held'],a['object']))
        for x,prefix in [(a,'G'),(b,'I')]:
            for k in ('obj20','obj10','cand05','cand03','pre_s','force10'):
                r[prefix+'_'+k]=np.isfinite(x[k]).sum()
            for k in ('lift','hold6'):r[prefix+'_'+k]=x[k].sum()
            for k in ('v8','v12','v16','lag16','ee_y16','r20_ee_y','r20_speed_y','pre_g'):
                z=x[k]
                if k in ('lag16','ee_y16','v16','v8','v12'):z=z[x['steps']>=int(re.search(r'(\d+)$',k)[1])]
                r[prefix+'_'+k+'_md']=np.nanmedian(z)
            r[prefix+'_flag_by20']=(x['force10']<=x['obj20']).sum()
            r[prefix+'_flag_bypre']=(x['force10']<=x['pre_s']).sum()
            for reason,n in sorted(Counter(x['outcome']).items()):
                sub=x[x['outcome']==reason]
                causes.append(dict(**meta,model=prefix,outcome=reason,n=n,ever_lift=sub['lift'].sum(),ever_close=sub['close'].sum(),
                                   reach20=np.isfinite(sub['obj20']).sum(),median_end=np.median(sub['duration'])))
        agg.append(r)
        if step!=20000 or mode!='natural':continue
        assert np.array_equal(a['height0'],b['height0'])
        for key in np.unique(a['object']):
            j=a['object']==key
            items.append(dict(**meta,object=key,**rates(a[j],b[j])))
        good=(a['held']*b['held'])==1
        clean=lambda x,k:~(x[k]<=x['obj20'])
        specs=[('both_hold',good,['duration','pre_lift_s','hires20','pre_g','r20_speed_y']),
               ('both_enter',np.ones(len(a),bool),"""hires30 hires20 hires10 hires_vy hires_vxy hires_lag obj20 obj10 cand05 cand03
                    r30_speed_y r20_g r20_speed_y r20_rel_y_origin r20_relxy r20_side r20_tube r20_drift30 r10_speed_y
                    pre_s pre_g pre_d pre_speed_y pre_relxy post_g post_speed_y post_relxy force10 twin bf_d bf_absy bf_speedxy
                    bf_xy240 bf_xy160 bf_xy120 bf_xy80 bf_xy bf_window lag10 lag16 ee_y10 base_y10 q4_10 toward4_10""".split())]
        for f in ('force02','force10','force30'):
            mask=clean(a,f)&clean(b,f)&(a['r20_delta_belt']<.05)&(b['r20_delta_belt']<.05)
            specs.append(('clean20_'+f,mask,['r20_speed_y','r20_g','r20_relxy','hires20','hires_vy']))
        specs.append(('both_close_before_near_force',~(a['force10']<=a['pre_s'])&~(b['force10']<=b['pre_s']),['pre_g','pre_d','pre_speed_y']))
        for part,j,cols in specs:
            for k in cols:
                l=j&np.isfinite(a[k])&np.isfinite(b[k])
                if k.startswith(('lag','ee_y','base_y')):l&=(a['steps']>=int(k[-2:]))&(b['steps']>=int(k[-2:]))
                if not l.any():continue
                u=a[k][l];v=b[k][l]
                stages.append(dict(**meta,subset=part,metric=k,n=len(u),G_md=np.median(u),I_md=np.median(v),paired_md=np.median(v-u),
                                   G_mean=np.mean(u),I_mean=np.mean(v),paired_mean=np.mean(v-u),
                                   I_lower=(v<u).sum(),I_higher=(v>u).sum(),ties=(u==v).sum()))
        for sign in (0,-1,1):
            for name,low,hi in [('all',0,1),('slow',0,.35),('mid',.35,.45),('fast',.45,1)]:
                j=(abs(a['speed0'])>=low)&(abs(a['speed0'])<hi)&((a['y']==sign) if sign else True)
                u,v=a[j],b[j];row=dict(**meta,axis=sign,speed=name,**rates(u,v))
                for x,prefix in [(u,'G'),(v,'I')]:
                    for k in ('lag16','r20_speed_y','r20_vy','r20_side','pre_g','hires20','bf_speedxy'):
                        row[prefix+'_'+k+'_md']=np.nanmedian(x[k])
                    for reason in ('arm_tracking_fail','object_fell'):row[prefix+'_'+reason]=np.sum(x['outcome']==reason)
                bins.append(row)
        for x,prefix in [(a,'G'),(b,'I')]:
            for k in """r20_g r20_speed_y r20_relxy r20_side r20_miss r20_tube r20_drift15 r20_drift30
                      r20_planar30 bf_xy240 bf_xy160 bf_xy120 bf_xy80 bf_xy bf_window bf_absy bf_speedxy bf_d bf_projected
                      pre_g pre_speed_y pre_d""".split():
                f=x[np.isfinite(x[k])]
                if k.startswith('r20_'):f=f[~(f['force10']<=f['obj20'])]
                z=f[k];y=f['held']
                rank.append(dict(**meta,model=prefix,metric=k,n=len(y),held=y.sum(),auc=auc(z,y),within_object_auc=auc(z,y,f['object']),
                                 success_md=np.median(z[y==1]),failure_md=np.median(z[y==0])))
    output('pairs.csv',agg);output('stages.csv',stages);output('by_speed.csv',bins);output('objects.csv',items)
    output('discrimination.csv',rank);output('outcomes.csv',causes)
    return agg


def interventions(tr):
    rows=[];effects=[]
    for m in ('G','I'):
        controls={k[3]:v for k,v in tr.items() if k[:3]==(MAIN,28181,20000) and k[-1]==m}
        for x,y in [('natural',k) for k in spans]+[('slow','fast'),('slow','up'),('fast','up'),('fast','down'),('slow','down')]:
            if x not in controls or y not in controls:continue
            a,b=controls[x],controls[y]
            assert np.array_equal(a['object'],b['object']) and np.array_equal(a['y'],b['y'])
            if y in spans:assert np.array_equal(a['speed0'],b['speed0'])
            for sign in (0,-1,1):
                j=(a['y']==sign) if sign else np.ones(len(a),bool)
                u,v=a[j],b[j];d=v['held']-u['held']
                row=dict(model=m,reference=x,variant=y,axis=sign,n=len(d),reference_wins=u['held'].sum(),variant_wins=v['held'].sum(),
                         delta_pp=d.mean()*100,lost=(d<0).sum(),gained=(d>0).sum(),**bootstrap(d,u['object']))
                for k in ('hires20','ee_y10','base_y10','lag10','ee_y16','base_y16','lag16','r20_speed_y','pre_g'):
                    f=np.isfinite(u[k])&np.isfinite(v[k])
                    if k.endswith(('10','16')):f&=(u['steps']>=int(k[-2:]))&(v['steps']>=int(k[-2:]))
                    row['delta_md_'+k]=np.median(v[k][f]-u[k][f]) if f.any() else np.nan
                rows.append(row)
        if set(controls)>={'slow','fast','up','down'}:
            for start,after in [('slow','up'),('fast','down')]:
                u,v=controls[start],controls[after]
                assert np.array_equal(u['speed0'],v['speed0'])
                for k in (10,16,20):
                    for sign in (0,-1,1):
                        j=(u['steps']>=k) & (v['steps']>=k) & ((u['y']==sign) if sign else True)
                        p='ee_y'+str(k);l='lag'+str(k)
                        delta=(v[p]-u[p])[j];dy=delta+(v[l]-u[l])[j]
                        effects.append(dict(model=m,switched=after,k=k,axis=sign,n=len(dy),
                                            object_shift=np.mean(dy),hand_shift=np.mean(delta),
                                            base_shift=np.mean((v['base_y'+str(k)]-u['base_y'+str(k)])[j]) if k!=20 else '',
                                            response=np.mean(delta)/np.mean(dy)))
    output('interventions.csv',rows)
    if effects:output('response.csv',effects)

def timing(data):
    cal=data[(MAIN,26517,20000,'natural','I')]
    # Fit constants only on the first evaluation seed in the current scene.
    # The second evaluation seed is an exploratory check, not an independent training run.
    def choose(y,methods):
        j=np.isfinite(y)&(y<=4.5)
        return min(methods,key=lambda k:np.mean(np.abs(methods[k][j]-y[j])))
    grid=['p55','p60','p65','p70','p75','p80','p100']
    best=choose(cal['y05'],{k:cal[k] for k in grid})
    scale=choose(cal['y05'],{s:cal['d']/(s/100) for s in range(20,101,5)})
    raw=[];errors=[];speed=[]
    for (ver,seed,step,mode,m),x in sorted(data.items()):
        methods={s:x[s] for s in ['T0','FIX','ONE','ITG']+grid}
        methods.update({'point':x[best],'static':x['d']/(scale/100),'half':(x['ITG']+x[best])*.5})
        meta=dict(rev=ver,seed=seed,step=step,case=mode,point=best,static_cm_s=scale)
        assert set(x['k'])=={4,8,12,16,20}
        for label in ('y03','y05','y10'):
            for k in ([0,4,8,12,16,20] if label=='y05' else [0]):
                a=(x['k']==k) if k else np.ones(len(x),bool)
                exists=np.isfinite(x[label])&(x[label]<=4.5)
                for capped in (False,True):
                    j=a if capped else a&exists
                    y=np.where(exists,x[label],4.5)[j]
                    for name,pred in methods.items():
                        if name in grid and (k or label!='y05' or capped or seed!=26517):continue
                        est=np.minimum(pred[j],4.5) if capped else pred[j]
                        err=est-y
                        raw.append(dict(**meta,threshold=label,k=k,cap=int(capped),method=name,eligible=a.sum(),arrived=(a&exists).sum(),
                                        samples=len(y),episodes=np.unique(x['id'][j]).size,no_cross=(x['has_cross'][j]==0).sum(),
                                        mae=np.abs(err).mean(),bias=err.mean(),median_abs=np.median(np.abs(err)),
                                        actual_md=np.median(y),pred_md=np.median(est),corr=np.corrcoef(y,est)[0,1]))
        if mode=='natural':
            for a,b in [('ITG','T0'),('ITG','ONE'),('ITG','FIX'),('ITG','point'),('half','point'),('half','ITG'),('point','static'),('ITG','static')]:
                y=x['y05'];f=np.isfinite(y)&(y<=4.5)
                # The same trajectory contributes several time samples. Resample episode IDs.
                e1=np.abs(methods[a][f]-y[f]);e2=np.abs(methods[b][f]-y[f]);idx=x['id'][f]
                sn=np.bincount(idx,weights=e1-e2);cnt=np.bincount(idx)
                rng=np.random.default_rng(1812)
                boot=[]
                for _ in range(50):
                    z=rng.integers(0,len(sn),size=(100,len(sn)))
                    boot.extend(sn[z].sum(1)/cnt[z].sum(1))
                errors.append(dict(**meta,first=a,second=b,n=len(idx),delta_mae=np.mean(e1-e2),lo=np.quantile(boot,.025),hi=np.quantile(boot,.975)))
            for direction in (0,-1,1):
                for tag,lo,hi in [('all',0,1),('slow',0,.35),('fast',.45,1)]:
                    y=x['y05'];j=np.isfinite(y)&(y<=4.5)&(abs(x['belt'])>=lo)&(abs(x['belt'])<hi)
                    if direction:j&=np.sign(x['belt'])==direction
                    r=dict(**meta,speed=tag,axis=direction,n=j.sum())
                    r.update({name:np.mean(abs(values[j]-y[j])) for name,values in methods.items() if name not in grid})
                    speed.append(r)
    output('timing.csv',raw);output('timing_differences.csv',errors);output('timing_by_speed.csv',speed)

def calibration(data):
    # Fit the same number of parameters for each single score using seed
    # 26517 only. For MAE this is weighted-median regression through zero.
    def signals(x):
        return {'D0.80':x['d']/.8,'T0':x['T0'],'FIX':x['FIX'],'ONE':x['ONE'],'ITG':x['ITG'],'P0.70':x['p70']}
    def get(x):
        return x[np.isfinite(x['y05'])&(x['y05']<=4.5)]
    def eloss(e):return np.mean(np.where(e>0,.9,.1)*e**2)
    fit=get(data[(MAIN,26517,20000,'natural','I')])
    def scales(z,t):
        j=z>1e-6;z=z[j];t=t[j];order=(t/z).argsort()
        k=order[np.searchsorted(np.cumsum(z[order]),.5*z.sum())]
        # .1 expectile scale via bisection on the convex derivative.
        lo=0.;hi=8.
        for _ in range(50):
            a=(lo+hi)*.5
            err=a*z-t
            if np.sum(np.where(err>0,.9,.1)*err*z)>0:hi=a
            else:lo=a
        return t[k]/z[k],a
    pars={method:scales(s,fit['y05']) for method,s in signals(fit).items()}
    res=[];unc=[]
    for (ver,seed,step,mode,m),raw in sorted(data.items()):
        if ver!=MAIN:continue
        x=get(raw)
        for k in (0,4,8,12,16,20):
            y=x if k==0 else x[x['k']==k]
            target=y['y05']
            errors={}
            for method,t in signals(y).items():
                b,w=pars[method]
                errors[method]=np.abs(t*b-target)
                res.append(dict(seed=seed,case=mode,k=k,elapsed=y['elapsed'][0] if k!=0 else '',method=method,n=len(y),
                                raw_mae=np.mean(np.abs(t-target)),mult_mae=b,scaled_mae=np.mean(errors[method]),
                                raw_expectile_loss=eloss(t-target),mult_expectile=w,scaled_expectile_loss=eloss(t*w-target),
                                scaled_bias=np.mean(t*b-target),scaled_corr=np.corrcoef(t,target)[0,1]))
            if seed!=28181:continue
            rng=np.random.default_rng(1812)
            for name in ('D0.80','T0','ONE'):
                ix=y['id'];diff=errors['ITG']-errors[name]
                total=np.bincount(ix,weights=diff);n=np.bincount(ix)
                bb=[]
                for _ in range(20):
                    z=rng.integers(0,len(n),size=(100,len(n)))
                    bb.extend(total[z].sum(1)/n[z].sum(1))
                unc.append(dict(seed=seed,case=mode,k=k,first='ITG',second=name,n=len(ix),delta_mae=np.mean(diff),
                                lo=np.quantile(bb,.025),hi=np.quantile(bb,.975)))
    output('calibration.csv',res);output('calibration_differences.csv',unc)

def shape_audit(tr):
    audits=[]
    for (ver,seed,step,mode,name),x in sorted(tr.items()):
        if step!=20000 or mode!='natural':continue
        for ob in np.unique(x['object']):
            g=x[x['object']==ob]
            inside=np.isfinite(g['cand03'])
            row=dict(rev=ver,seed=seed,model=name,object=ob,n=len(g),entered20=np.isfinite(g['obj20']).sum(),
                     entered05=np.isfinite(g['cand05']).sum(),entered03=inside.sum(),held_inside03=g['held'][inside].sum(),
                     held_without03=g['held'][~inside].sum(),first_force=np.isfinite(g['force10']).sum(),
                     both_force=np.isfinite(g['twin']).sum(),cmd=g['close'].sum(),lift=g['lift'].sum(),held=g['held'].sum(),
                     pre_g_md=np.nanmedian(g['pre_g']),pre_d_md=np.nanmedian(g['pre_d']),speed_y_md=np.nanmedian(g['r20_speed_y']))
            audits.append(row)
    output('object_stages.csv',audits)


def deadlines(tr):
    records=[]
    for (rev,seed,step,mode,m),x in sorted(tr.items()):
        if m!='G' or mode!='natural':continue
        y=tr[rev,seed,step,mode,'I']
        assert np.array_equal(x['id'],y['id']) and np.array_equal(x['object'],y['object'])
        g=np.where(x['held']==1,x['duration'],np.inf)
        i=np.where(y['held']==1,y['duration'],np.inf)
        for t in np.arange(4.5,8.01,.1).round(2):
            a=(g<=t);b=(i<=t);diff=b.astype(int)-a.astype(int)
            records.append(dict(rev=rev,seed=seed,step=step,deadline_s=t,n=len(g),G=a.sum(),I=b.sum(),
                        only_G=(diff<0).sum(),only_I=(diff>0).sum(),delta_pp=diff.mean()*100,
                        G_capped=np.minimum(g,t).mean(),I_capped=np.minimum(i,t).mean()))
    output('deadlines.csv',records)


def main():
    if len(sys.argv)>1:
        assert sys.argv[1]=='--build'
        rebuild(Path(sys.argv[2]))
    tr=load('trials')
    joined=pairs(tr)
    deadlines(tr)
    interventions(tr)
    data=load('timing_inputs')
    timing(data);calibration(data);shape_audit(tr)
    print('episodes',sum(map(len,tr.values())),'paired comparisons',len(joined))
    for r in joined:
        print(*(r[k] for k in ('rev','seed','step','case','n','G','I')), 'pp',round(r['delta_pp'],2))
if __name__=='__main__':main()
