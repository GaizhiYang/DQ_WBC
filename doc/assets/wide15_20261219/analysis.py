"""Tables for the fixed seed 44 comparison. Training and separate frozen evaluation."""
from pathlib import Path
import csv, gzip
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[2]/'DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf'
OLD=HERE.parent/'shapes26_hard_20261219/episodes'
HARD='sugar_box lipton_tea plastic_banana phillips_screwdriver power_drill pitcher'.split()
def read(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        return list(csv.DictReader(f))
def save(name,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def select(x,obj):
    return [r for r in x if r['object']==obj]
def count(x,k='ok'):
    return sum(int(r[k]) for r in x)
def med(x,k):
    a=[float(r[k]) for r in x if r.get(k)]
    return round(float(np.median(a)),3) if a else ''
def training():
    curves=[]
    for label,prefix in [('T','esra'),('W','hybrid_wide')]:
        run=DATA/(prefix+'_current_time_level02_shapes26_s44')
        tb=EventAccumulator(str(next(run.glob('events.out*'))),size_guidance={'scalars':0}).Reload()
        names=[k.split(' / ')[1] for k in tb.Tags()['scalars'] if k.startswith('SuccessRate / ') and k!='SuccessRate / total']
        assert len(names)==26
        def array(tag):
            rows=[v for v in tb.Scalars(tag) if v.step<=18960]
            np.testing.assert_array_equal([v.step for v in rows],np.arange(240,18961,240))
            return np.array([v.value for v in rows])
        ok,den=[np.stack([array('SuccessWindow / '+o+' / '+tag) for o in names],1) for tag in ('successes','completed')]
        rate=100*ok/den
        np.testing.assert_allclose(rate,np.column_stack([array('SuccessRate / '+x)*100 for x in names]),atol=.00002)
        assert np.all(den.sum(1)==2600)
        mask=np.array([o in HARD for o in names])
        for t,r in enumerate(rate):
            curves.append(dict(model=label,step=(t+1)*240,macro=np.mean(r),hard=np.mean(r[mask]),others=np.mean(r[~mask]),
                total=100*ok[t].sum()/2600,**dict(zip(names,r))))
    save('training.csv',curves)
    stages=[]
    for end in [4800,9600,12000,14880,16800,18960]:
        for label in ('T','W'):
            sub=[r for r in curves if r['model']==label and end-2400<r['step']<=end]
            stages.append(dict(model=label,end=end,**{k:round(np.mean([r[k] for r in sub]),3) for k in sub[0] if k not in ('step','model')}))
    save('windows.csv',stages)
    return names,stages
def paired90():
    t=read(OLD/'front.csv.gz')
    w=read(HERE/'front.csv.gz')
    out=[]
    assert [r['init_hash'] for r in t]==[r['init_hash'] for r in w]
    for obj in dict.fromkeys(x['object'] for x in t):
        def key(r):return (r['belt'],r['height'],int(float(r['yaw_set'])+180)%360)
        lookup={key(x):i for i,x in enumerate(t) if x['object']==obj}
        pairs=[(i,lookup[(v,h,(angle+90)%360)]) for (v,h,angle),i in lookup.items() if t[i]['group']=='A']
        assert len(pairs)==48 and all(t[j]['group']=='B' for i,j in pairs)
        for label,r in [('T30',t),('W15',w)]:
            axis=[abs((float(r[i]['pre_finger_deg'])-float(r[j]['pre_finger_deg'])+90)%180-90) for i,j in pairs if r[i]['pre_finger_deg'] and r[j]['pre_finger_deg']]
            out.append(dict(object=obj,model=label,n=len(pairs),a=count([r[i] for i,j in pairs]),b=count([r[j] for i,j in pairs]),
                paired_close=len(axis),median_jaw_turn=round(np.median(axis),3) if axis else ''))
    save('rotate90.csv',out)

def summarize():
    names,curves=training()
    T,W=curves[-2:]
    models={'T30':read(OLD/'random.csv.gz'),'D15':read(OLD/'D15000.csv.gz')}
    models.update({key:read(HERE/(key+'.csv.gz')) for key in ('w15','unlock','demo','no_rot','no_pos','current') if (HERE/(key+'.csv.gz')).exists()})
    top={r['object']:int(r['n_approach_within30deg_from_top']) for r in read(OLD.parent/'hulls.csv')}
    demo9={r['object'] for r in read(OLD/'front.csv.gz')}
    w=models['w15']
    assert len(w)==1560
    for rows in models.values():
        assert [r['init_hash'] for r in rows]==[r['init_hash'] for r in w]
    result=[]; stats=[]; by_phase=[]
    for name in names:
        x=select(w,name)
        assert len(x)==60
        row=dict(object=name,top_count=top[name],T_train_pct=T[name],W_train_pct=W[name],delta_pp=round(W[name]-T[name],3),W_train_at14880=curves[-5][name],
                 W_closed=count(x,'close'),W_lifted=count(x,'lifted'),W_success=count(x),
                 W_falls=sum(a['outcome']=='object_fell' for a in x))
        for key,other in models.items():
            y=select(other,name)
            if key!='w15': row[key+'_success']=count(y)
            rescued=sum(a['ok']=='0' and b['ok']=='1' for a,b in zip(x,y))
            lost=sum(a['ok']=='1' and b['ok']=='0' for a,b in zip(x,y))
            if key!='w15':
                assert rescued-lost==count(y)-count(x)
                stats.append(dict(object=name,change=key,baseline=count(x),changed=count(y),gained=rescued,lost=lost,
                            paired=int(len(y)),demo_slot_at_close=sum(float(r.get('ix') or 0)>=22 for r in y)
                            if name in demo9 and key=='demo' else ''))
            if key not in ['w15','T30','demo']: continue
            for tag in ('all','won','lost'):
                group=[r for r in y if tag=='all' or int(r['ok'])==int(tag=='won')]
                if not group: continue
                by_phase.append(dict(object=name,model=key,group=tag,n=len(group),close=count(group,'close'),lift=count(group,'lifted'),success=count(group),
                    a=count([r for r in group if r['group']=='A']),b=count([r for r in group if r['group']=='B']),
                    **{k:med(group,k) for k in ('pre_hand_height_cm','pre_cross_err_deg','pre_tilt_deg','pre_candidate_cm','pre_d_cm',
                        'post_jaw_mm','cmd_rot','cmd_pos','dp','dr','gap','lock_s','rel_speed')},
                    future_at_close=sum(float(r.get('h') or 0)>0 for r in group) if key!='T30' else ''))
        result.append(row)
    save('objects.csv',sorted(result,key=lambda r:-r['delta_pp']))
    save('interventions.csv',stats)
    save('phase.csv',by_phase)
    grouped=[]
    for kind in ('top>=15','top<15','demo9','all'):
        wanted={'top>=15':lambda n:top[n]>=15,'top<15':lambda n:top[n]<15,'demo9':lambda n:n in demo9,'all':lambda n:True}[kind]
        nameset=[s for s in names if wanted(s)]
        for key,rows in models.items():
            subset=[v for v in rows if v['object'] in nameset]
            s=[r for r in stats if r['object'] in nameset and r['change']==key]
            grouped.append(dict(group=kind,model=key,n=len(subset),close=count(subset,'close'),lift=count(subset,'lifted'),success=count(subset),
                train_T=round(np.mean([T[x] for x in nameset]),3),train_W=round(np.mean([W[x] for x in nameset]),3),
                gained_vs_w15=sum(x['gained'] for x in s),lost_vs_w15=sum(x['lost'] for x in s)))
    save('groups.csv',grouped)
    if (HERE/'front.csv.gz').exists(): paired90()
    for k,other in models.items():
        print(k,count(other),'gained',sum(x['gained'] for x in stats if x['change']==k),'lost',sum(x['lost'] for x in stats if x['change']==k))
if __name__=='__main__':summarize()
