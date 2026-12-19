"""Aggregate matched tests. 'close' means first negative command edge within 20 cm."""
from extract import *
HARD=['sugar_box','lipton_tea','phillips_screwdriver','plastic_banana','power_drill','pitcher']
ALL=HARD+['blue_tea_box','book_holder_3','clear_box']
TRIALS=('front','left','right','offset')
def valnum(row,k): return float(row.get(k) or np.nan)
def med(r,k):
    a=[valnum(x,k) for x in r if x.get(k)]
    return round(float(np.median(a)),4) if a else ''
def count(r,key='ok'): return sum(int(x[key]) for x in r)
def metrics(r):
    return dict(n=len(r),success=count(r),rate=round(100*count(r)/len(r),3),close=count(r,'close'),lift=count(r,'lifted'),
        pre_z_mm=round(10*med(r,'pre_dz_cm'),3) if med(r,'pre_dz_cm')!='' else '',
        pre_candidate_cm=med(r,'pre_candidate_cm'),pre_tilt=med(r,'pre_tilt_deg'),near_tilt=med(r,'near_tilt_deg'),
        touch_tilt=med(r,'touch_tilt_deg'),pre_grip_deg=med(r,'pre_finger_deg'),pre_cross_error=med(r,'pre_cross_err_deg'),
        pre_heading_deg=med(r,'pre_base_deg'),post_jaw_mm=med(r,'post_jaw_mm'),
        post_valid=sum(bool(x['post_jaw_mm']) for x in r),post_lt5=sum(valnum(x,'post_jaw_mm')<5 for x in r))
def counts(x,y):
    a,b=[np.array([int(r['ok']) for r in lst],bool) for lst in (x,y)]
    return dict(n=len(x),a=a.sum(),b=b.sum(),a_only=sum(a&~b),b_only=sum(b&~a),both=sum(a&b),neither=sum(~a&~b))
def index(x):return (x['object'],int(x['env_id']))
def combine(data):
    allgrid=sum([data.get(m,[]) for m in TRIALS],[])
    groups=dict(**data,grid=allgrid)
    phases,split,summary=[],[],[]
    for m,rows in groups.items():
        for o in sorted(set(x['object'] for x in rows)):
            rs=[x for x in rows if x['object']==o]
            meta=dict(model=m,object=o)
            phases.append(dict(**meta,**metrics(rs)))
            for by in ['A','B','axis']:
                sub=[x for x in rs if x['group']==by]
                if sub:split.append(dict(**meta,group=by,**metrics(sub)))
            for by in ['1','0']:
                sub=[x for x in rs if x['ok']==by]
                if sub:summary.append(dict(**meta,condition=by,**metrics(sub)))
    save(H/'phases.csv',phases)
    save(H/'by_angle.csv',split)
    save(H/'by_outcome.csv',summary)
    # Pair yaw and yaw + 90 deg, retaining the sign of v, height and base heading.
    def lookup(x):
        return (x['model'],x['object'],x['belt'],x['height'],x['heading_set'],int(float(x['yaw_set'])+180)%360)
    d={lookup(x):x for x in allgrid}
    assert len(d)==len(allgrid)
    turns,dist=[],[]
    for o in ALL:
        sub=[x for x in allgrid if x['object']==o]
        a=[x for x in sub if x['group']=='A']
        b=[d[lookup(x)[:-1]+((lookup(x)[-1]+90)%360,)] for x in a]
        assert all(x['group']=='B' for x in b) and len(set(map(lookup,b)))==len(b)
        def folded(x,y):return abs((x-y+90)%180-90)
        def angular(col):
            delta=[folded(valnum(x,col),valnum(y,col)) for x,y in zip(a,b) if x.get(col) and y.get(col)]
            return round(np.median(delta),3),len(delta)
        diff,n=angular('pre_finger_deg')
        turns.append(dict(object=o,**counts(a,b),paired_grip_count=n,abs_grip_change_deg=diff,abs_heading_change_deg=angular('pre_base_deg')[0]))
        for factor in ('belt','speed','height','heading_set','relative','side'):
            def key(x):
                if factor=='speed':return abs(float(x['belt']))
                if factor=='side':return int(np.sign(float(x['belt'])))
                if factor=='relative':return int(round(float(x['relative_deg'])))%180
                return float(x[factor])
            for g in sorted({key(x) for x in sub}):
                r=[x for x in sub if key(x)==g]
                dist.append(dict(object=o,factor=factor,level=g,**metrics(r)))
    save(H/'rotate90.csv',turns)
    save(H/'grid.csv',dist)
    if 'across' in data:
        probe=[]
        for condition in ['across','along']:
            if condition not in data: continue
            for o in ALL:
                for group in ['all','A','B']:
                    def sub(m):return [x for x in data[m] if x['object']==o and (group=='all' or x['group']==group)]
                    a,b=sub('offset'),sub(condition)
                    assert all(index(x)==index(y) and x['init_hash']==y['init_hash'] for x,y in zip(a,b))
                    probe.append(dict(mode=condition,object=o,group=group,**counts(a,b),delta=count(b)-count(a),
                        err_base=med(a,'pre_cross_err_deg'),err_changed=med(b,'pre_cross_err_deg')))
        save(H/'wrist.csv',probe)

def train():
    rows=read(OLD/'objects.csv')
    results=[]
    for r in rows:
        if r['end']=='19200':
            end=next(x for x in rows if x['object']==r['object'] and x['end']=='30000')
            results.append(dict(object=r['object'],**{m+'_19200':round(float(r[m]),2) for m in 'NDT'},T_30000=round(float(end['T']),2)))
    save(H/'training.csv',sorted(results,key=lambda x:x['T_30000']))

def paired(data):
    baseline=data['T30000']
    other=data['N20000']
    assert all(x['init_hash']==y['init_hash'] for x,y in zip(baseline,other))
    out=[]
    for o in HARD:
        sub=[(x,y) if x['ok']=='1' else (y,x) for x,y in zip(baseline,other) if x['object']==o and x['ok']!=y['ok'] and x['close']==y['close']=='1']
        for k in ['early_candidate_cm','pre_candidate_cm','pre_dz_cm','pre_tilt_deg','pre_d_cm']:
            d=np.array([float(x[k])-float(y[k]) for x,y in sub])
            out.append(dict(object=o,metric=k,n=len(d),smaller_in_winner=sum(d<0),median_diff=round(np.median(d),4)))
    save(H/'discordant.csv',out)
    splits=[]
    for m in ('T30000','T25000','N20000','D15000'):
        for o in HARD:
            for k,b in [('pre_candidate_cm',3),('pre_obj_x_cm',2),('pre_dz_cm',5),('pre_d_cm',6),('pre_candidate_cm',15)]:
                a=[x for x in data[m] if x['object']==o and x[k]!='']
                left=[x for x in a if float(x[k])<b]
                splits.append(dict(model=m,object=o,metric=k,threshold=b,low_n=len(left),low_ok=count(left),
                                   high_n=len(a)-len(left),high_ok=count(a)-count(left)))
    save(H/'splits.csv',splits)
if __name__=='__main__':
    data={p.name.split('.')[0]:read(p) for p in sorted(G.glob('*.csv.gz'))}
    combine(data)
    train()
    paired(data)
