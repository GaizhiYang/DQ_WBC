"""Audit held-out rollouts from compressed raw tables. Requires NumPy only.
No learner or simulator imports. Any object resampling intervals are descriptive
sensitivity summaries for a fixed training seed, not uncertainty over training runs.
"""
import sys, csv, gzip, json, hashlib
from pathlib import Path
import numpy as np
from collections import Counter
HARD='pitcher power_drill book_holder_3 lipton_tea sugar_box plate_holder phillips_screwdriver plastic_banana'.split()
HERE=Path(__file__).resolve().parent
RAW=HERE/'raw'
DEAD=[3,3.5,4,4.5,5,5.5,6,7,8,10,12,16]
def save(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
def col(rows,key,typ=float):
    if typ==str:return np.array([r[key] for r in rows])
    if typ==bool:
        s=col(rows,key,str)
        assert np.isin(s,['True','False']).all()
        return s=='True'
    return np.array([float(r[key]) if r.get(key) else np.nan for r in rows],dtype=typ)
def norm(rows,names):
    return np.stack([col(rows,k) for k in names],1)
def read(group,model):
    path=RAW/group/(model+'.csv.gz')
    data=gzip.open(path,'rb').read()
    mf=path.with_name(model+'.metadata.json.gz')
    if mf.exists():
        entry=json.loads(gzip.open(mf,'rt').read())
        assert hashlib.sha256(data).hexdigest()==entry['raw_sha256']
        info=entry['metadata']
        env=info.get('environment',info.get('env'))
        assert env['deterministic_policy'] and env['scalers_unchanged'] and env['hold_steps']==10 and env['perception'] is None
    rows=list(csv.DictReader(data.decode().splitlines()))
    keys=['wave','env_id','slot','object']
    rows.sort(key=lambda r:(int(r['wave']),int(r['env_id'])))
    k=[tuple(r[c] for c in keys) for r in rows]
    assert len(set((i,j) for i,j,_,_ in k))==len(k)
    assert len(set(Counter(r['object'] for r in rows).values()))==1
    obj=col(rows,'object',str)
    s,l,c=[col(rows,key,bool) for key in ('success','ever_lifted','closure_found')]
    assert (l>=s).all() and ((col(rows,'outcome',str)=='success')==s).all()
    t=col(rows,'seconds')
    steps=col(rows,'steps',int)
    assert ((.135<t/steps)&(t/steps<.165)).all()
    phase=np.where(s,'S',np.where(l,'L',np.where(c,'C','F')))
    h=np.where(s,t,np.inf)
    assert np.array_equal(np.isfinite(col(rows,'closure_s')),c)
    return dict(k=k,r=rows,obj=obj,s=s,l=l,c=c,t=t,n=steps,h=h,ph=phase)
def comparisons():
    yield ('v1','I45','C45')
    yield ('std','I30','B30')
    yield ('hard','I30','B30')
    yield ('legacy','pos','C')
    yield ('legacy','pose','pos')
    for p in sorted(RAW.iterdir()):
        if p.name.startswith(('speed','curve')):
            pair=('I30','B30') if '30_' in p.name else ('I45','C45')
            if all((p/(m+'.csv.gz')).exists() for m in pair):yield p.name,*pair
def masks(group,a):
    hard=np.isin(a['obj'],HARD)
    yield 'all',np.ones_like(hard)
    yield 'hard8',hard
    yield 'rest',~hard
    if len(set(a['obj']))==45:
        old=set(read('std','I30')['obj'])
        source=np.isin(a['obj'],list(old))
        assert len(set(a['obj'][source]))==26 and hard.sum()==a['s'].size*8//45
        yield 'retained26',source
        yield 'added19',~source
        yield 'except2',~np.isin(a['obj'],['conditioner','repellent'])
    for wave in np.unique(col(a['r'],'wave',int)):
        yield 'wave'+str(wave),col(a['r'],'wave',int)==wave
def deadline(h,d):
    # The simulator clocks are sums of float32 20-ms ticks. Allow only rounding tolerance.
    return h<=d+1.e-6
def metrics(a,mask):
    dt=a['h'][mask]
    c=Counter(a['ph'][mask])
    ss=a['s'][mask]
    def pick(g):return np.mean((g**(a['n'][mask]-1))*ss)
    f=dict(n=len(dt),S=c['S'],L=c['L'],C=c['C'],F=c['F'],closed=a['c'][mask].sum(),success_without_marker=(ss&~a['c'][mask]).sum(),
           success=ss.mean(),E8=np.minimum(dt,8).mean(),E16=np.minimum(dt,16).mean(),
           seconds=a['t'][mask].sum(),per_min=60*ss.sum()/a['t'][mask].sum(),
           G97=pick(.97),G98=pick(.98),G99=pick(.99))
    f.update({'by'+str(d):deadline(dt,d).sum() for d in DEAD})
    for key in ['pre_rel_mps','pre_distance_m','closure_rel_speed_mps','closure_distance_m','closure_s','pre_width_m','post_width_m','speed8_mps','verr8_mps','closure_candidate_m']:
        if key not in a['r'][0]:continue
        z=col(a['r'],key)[mask]
        if np.isfinite(z).any():
            f[key]=np.nanmean(z)
            f[key+'_p50']=np.nanmedian(z)
            f[key+'_p95']=np.nanquantile(z,.95)
    return f
def compare(a,b,mask):
    s,t=a['s']&mask,b['s']&mask
    v=mask & a['c'] & b['c']
    diff=a['s'].astype(float)-b['s']
    f=dict(n=mask.sum(),both=(s&t).sum(),wins=(s&~t).sum(),losses=(~s&t).sum(),
           neither=(~s&~t&mask).sum(),delta_pp=diff[mask].mean()*100,both_closed=v.sum(),
           delta_E8=(np.minimum(a['h'],8)-np.minimum(b['h'],8))[mask].mean())
    if (s&t).any():
        f['paired_success_time_A']=a['t'][s&t].mean()
        f['paired_success_time_B']=b['t'][s&t].mean()
    for key in ['pre_rel_mps','pre_distance_m','pre_origin_m','closure_rel_speed_mps','closure_distance_m','closure_s','pre_width_m','post_width_m','closure_candidate_m']:
        if key not in a['r'][0] or key not in b['r'][0] or not v.any():continue
        x,y=[col(d['r'],key)[v] for d in [a,b]]
        assert np.isfinite(x).all() and np.isfinite(y).all()
        f[key+'_A'],f[key+'_B'],f[key+'_median_difference']=x.mean(),y.mean(),np.median(x-y)
    for p in 'FCL':
        f[p+'_to_S']=np.sum(s & (b['ph']==p))
        f['S_to_'+p]=np.sum(t & (a['ph']==p))
    return f
def sensitivity(a,b):
    obj=sorted(set(a['obj']))
    idx=np.random.default_rng(2288).integers(0,len(obj),(10000,len(obj)))
    for metric,x,y in [('final',a['s'],b['s']),('by4.5',deadline(a['h'],4.5),deadline(b['h'],4.5)),
                         ('by6',deadline(a['h'],6),deadline(b['h'],6)),
                         ('G99',a['s']*.99**(a['n']-1),b['s']*.99**(b['n']-1))]:
        d=np.array([(x[a['obj']==o].mean()-y[b['obj']==o].mean())*100 for o in obj])
        lo,hi=np.percentile(d[idx].mean(1),[2.5,97.5])
        drop=(d.sum()-d)/(len(d)-1)
        yield dict(metric=metric,mean=d.mean(),wins=(d>1e-8).sum(),ties=(abs(d)<=1e-8).sum(),losses=(d< -1e-8).sum(),
                   boot_lo=lo,boot_hi=hi,drop1_min=drop.min(),drop1_max=drop.max(),
                   drop3_best=np.mean(np.sort(d)[:-3]),drop8_best=np.mean(np.sort(d)[:-8]))
def matching(a,b):
    key='obj_' if 'obj_x' in a['r'][0] else 'start_object_' if 'start_object_x' in a['r'][0] else None
    if key is None:return {}
    f={}
    def arr(d,k,s='xyz'):return norm(d['r'],[k+c for c in s])
    for k in ([key,'base_','table_'] if key=='obj_' else [key]):
        x=np.linalg.norm(arr(a,k)-arr(b,k),axis=1)*1000
        agree=x<=1.
        d=a['s'].astype(float)-b['s']
        f[k+'max_mm']=x.max()
        f[k+'p95_mm']=np.percentile(x,95)
        f[k+'above1mm']=(~agree).sum()
        f[k+'pp_within1mm']=d[agree].mean()*100 if agree.any() else None
        if key=='obj_':
            q,r=[arr(z,k+'q','xyzw') for z in (a,b)]
            dot=abs(np.sum(q*r,axis=1)/(np.linalg.norm(q,axis=1)*np.linalg.norm(r,axis=1)))
            f[k+'max_angle_deg']=np.degrees(2*np.arccos(dot.clip(0,1))).max()
    if key=='obj_':
        f['same_clock20']=(col(a['r'],'clock_hash',str)==col(b['r'],'clock_hash',str)).mean()
        f['clock8_diff_ms']=np.max(np.abs(col(a['r'],'clock8')-col(b['r'],'clock8')))*1.e3
        f['target_diff_mps']=np.linalg.norm(arr(a,'target_','xy')-arr(b,'target_','xy'),axis=1).max()
        valid=(a['n']>=8)&(b['n']>=8)
        f['wave_speed_diff8_mps']=abs(col(a['r'],'speed8_mps')-col(b['r'],'speed8_mps'))[valid].max()
    return f
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    totals,matched,per_obj,checks,trans,sens,curves,discounts=[],[],[],[],[],[],[],[]
    for group,A,B in comparisons():
        a,b=[read(group,k) for k in [A,B]]
        assert a['k']==b['k']
        cmp=dict(group=group,A=A,B=B)
        checks.append({**cmp,**matching(a,b)})
        for m in [A,B]:
            if group.startswith('speed') and 'still' not in group:
                ref=group.split('_')[0]+'_still'
                c=read(ref,m)
                assert c['k']==a['k']
                checks.append(dict(group=group,A=m,B=m+'_still',**matching(a if m==A else b,c)))
        for label,mask in masks(group,a):
            r=compare(a,b,mask)
            matched.append(dict(**cmp,subset=label,**r))
            both=[]
            for m,data in [(A,a),(B,b)]:
                t=metrics(data,mask)
                totals.append(dict(**cmp,model=m,subset=label,**t))
                both.append(t)
            if label=='all':
                print(group,A,B,len(a['k']),both[0]['S'],both[1]['S'],round(r['delta_pp'],3),*[f"{t['by4.5']}/{t['by6']}/{t['G99']:.4f}/{t['E8']:.3f}" for t in both])
        for obj in sorted(set(a['obj'])):
            mask=a['obj']==obj
            f=dict(**cmp,object=obj,hard8=int(obj in HARD),n=mask.sum())
            for suffix,d in [('A',a),('B',b)]:
                for p in 'SFCL':f[p+'_'+suffix]=((d['ph']==p)&mask).sum()
                for dl in [4.5,5,6,8]:f['D'+str(dl)+'_'+suffix]=deadline(d['h'][mask],dl).sum()
                for k in ['pre_distance_m','pre_rel_mps','pre_width_m','post_width_m']:
                    if k in d['r'][0] and d['c'][mask].any():f[k+'_'+suffix]=np.nanmean(col(d['r'],k)[mask])
            per_obj.append(dict(**f,delta_pp=(f['S_A']-f['S_B'])*100./mask.sum()))
        for x in 'FCLS':
            for y in 'FCLS':
                trans.append(dict(**cmp,stage_B=x,stage_A=y,n=((b['ph']==x)&(a['ph']==y)).sum()))
        for s in sensitivity(a,b):sens.append(dict(**cmp,**s))
        for d in np.arange(0,16.00001,.1):
            x,y=deadline(a['h'],d),deadline(b['h'],d)
            curves.append(dict(**cmp,deadline_s=round(d,1),N=len(x),by_A=x.sum(),by_B=y.sum(),diff_pp=100*(x.mean()-y.mean())))
        for g in np.arange(.95,1.00001,.001):
            x,y=[np.mean(d['s']*g**(d['n']-1)) for d in (a,b)]
            discounts.append(dict(**cmp,gamma=round(g,3),event_A=x,event_B=y,delta=x-y))
    for name,table in [('totals',totals),('paired',matched),('per_object',per_obj),('matches',checks),
                       ('transitions',trans),('sensitivity',sens),('deadlines',curves),('discount',discounts)]:
        save(out/(name+'.csv'),table)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
