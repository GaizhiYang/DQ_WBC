"""Score one-step forks, then eventual pickup using the same frozen policy.
Build from action sweeps with --build SCRATCH. Without arguments, use CSVs only.
"""
from pathlib import Path
import csv,sys,gzip
import numpy as np
from scipy.spatial.transform import Rotation
from analyse import D,output
from extract import save

def norm(x):return np.linalg.norm(x,axis=-1)
def read(p):
    with (p/'episodes.csv').open() as f:
        rows=sorted(csv.DictReader(f),key=lambda x:int(x['env_id']))
    assert len(rows)==900 and all(i==int(r['env_id']) for i,r in enumerate(rows))
    cols={k:np.array([func(r[k]) for r in rows]) for k,func in [('object',str),('steps',int),('success',lambda x:int(x=='True')),
                  ('outcome',str),('first_lift_s',lambda x:float(x) if x else np.inf)]}
    with np.load(p/'wave0.npz') as z:
        cols.update({k:z[k] for k in z.files if k in ('high','low','t','q0','belt','8','16')})
    if (p/'nudge.npz').exists():
        with np.load(p/'nudge.npz') as z:cols.update({k:z[k] for k in z.files})
    return cols

def check(data,base,mode):
    assert np.array_equal(data['object'],base['object'])
    for tag in ('q0','belt'):assert np.array_equal(data[tag],base[tag]),mode
    n=min(len(data['t']),len(base['t']))
    assert np.array_equal(data['t'][:n],base['t'][:n]),mode

def action(path,base,offsets,k,mode):
    x=base if mode=='policy' else read(path)
    check(x,base,mode)
    post=x['high'][k].astype(float);n=len(post);ii=np.arange(n)
    ok=(x['steps']>k)&(x['first_lift_s']>x['t'][k]*.02)
    # These motion comparisons use only pre-contact decisions. Eligibility is
    # calculated at the common prefix, never on a chosen candidate's outcome.
    prefix=np.all(x['high'][:k]==base['high'][:k],axis=(0,2))
    assert np.all(prefix),mode
    if mode!='policy':
        assert np.all(x['epoch']==k-1),mode
        assert np.allclose(x['delta'],post[:,36:45]-base['high'][k,:,36:45],atol=1e-6),mode
    entered=np.min(base['high'][:k,:,47],axis=0)<.20
    low=base['low'][:base['t'][k-1]]
    force=np.any((norm(low[:,:,:3]-low[:,:,3:6])<.15)&(low[:,:,6:8].max(-1)>1),axis=0)
    allow=~(entered|force)
    assert np.all(ok[allow]),mode
    v=np.einsum('nij,ncj->nci',Rotation.from_quat(post[:,13:17]).as_matrix(),offsets[ii%45])+post[:,None,10:13]-post[:,None,:3]
    d=norm(v).min(1)
    t=x[str(k)].astype(float)
    one=t[ii,np.clip(np.rint(t[:,0]/.3).astype(int),0,15)]
    # First post-fork entry to 5 cm, high-level sampling, censor at 4.5 s.
    entry=np.full(n,4.5)
    for j in range(k,min(k+34,len(x['high']))):
        state=x['high'][j].astype(float)
        sec=(x['t'][j]-x['t'][k-1])*.02
        pts=np.einsum('nij,ncj->nci',Rotation.from_quat(state[:,13:17]).as_matrix(),offsets[ii%45])
        dd=norm(pts+state[:,None,10:13]-state[:,None,:3]).min(1)
        inside=(x['steps']>=j)&(dd<.05)
        entry[inside]=np.minimum(entry[inside],sec)
    dy=(post[:,:3]-base['high'][k,:,:3])*np.sign(x['belt'])[:,None]
    da=post[:,36:45]-base['high'][k,:,36:45]
    return [dict(k=k,start=round(.02*x['t'][k-1],4),end=round(.02*x['t'][k],4),mode=mode,id=int(j),object=x['object'][j],
              before20=int(allow[j]),held=x['success'][j],outcome=x['outcome'][j],belt=float(x['belt'][j]),
              d43=min(8,d[j]/.43),T0=t[j,0],FIX=t[j,3],ONE=one[j],ITG=t[j,-1],entry_cap=entry[j],
              entry05=int(entry[j]<4.5),dy=dy[j,1],hand_cmd=norm(da[j,:3])*.02,dvx=da[j,7]*.6,dwz=da[j,8]*.6)
            for j in ii]

def close(path,base,m,mode):
    x=base if mode=='z0' else read(path)
    check(x,base,mode)
    b=base['high'];h=x['high'];t=base['t'];ix=np.arange(len(b[0]))
    # Detect before applying any perturbation. Include only the first such
    # transition in a live episode. Some baseline episodes never trigger.
    flag=(b[:-1,:,42]>=0)&(b[1:,:,42]<0)&(b[:-1,:,47]<.2)&(np.arange(1,len(b))[:,None]<=base['steps'])
    flag[0]=False
    j=flag.argmax(0);trigger=flag.any(0)
    k=j+1;tick=t[j];t1=t[k]
    if mode=='z0':matched=trigger.copy()
    else:
        matched=trigger&(j==x['epoch'])
        valid=matched.copy();valid[k>=len(h)]=False
        matched&=valid
        for l in np.unique(j[matched]):
            idx=np.flatnonzero(matched&(j==l))
            equal=np.all(b[:l+1,idx]==h[:l+1,idx],axis=(0,2))
            matched[idx]&=equal & (b[l+1,idx,42]==h[l+1,idx,42])
        if mode.endswith('4'):
            assert (np.abs(x['old_width'][matched]).sum(1)>=np.abs(x['new_width'][matched]).sum(1)-1e-5).all()
    w=x['low']
    dy=np.full(len(j),np.nan);width=dy.copy();cmd=dy.copy();wd=dy.copy()
    good=ix[matched]
    dt=tick[good]+3
    width[good]=w[dt,good,8];wd[good]=width[good]-base['low'][dt,good,8]
    shift=h[k[good],good,1]-b[k[good],good,1]
    dy[good]=shift*np.sign(x['belt'][good])
    off=h[k[good],good,36:39]-b[k[good],good,36:39]
    cmd[good]=Rotation.from_quat(b[j[good],good,26:30]).apply(off)[:,1]*np.sign(x['belt'][good])*.02
    return [dict(model=m,mode=mode,id=i,object=x['object'][i],held=x['success'][i],outcome=x['outcome'][i],
                  tr=int(trigger[i]),match=int(matched[i]),k=int(j[i]) if trigger[i] else -1,
                  when=tick[i]*.02 if trigger[i] else np.nan,width80=width[i],w80change=wd[i],shift_y=dy[i],delta_y=cmd[i])
            for i in ix]

def build(root):
    parts=[];grip=[]
    for m in ('I','G'):
        pre='4d6083a-'+m+'20000-28181-'
        ref=root/(pre+'natural')
        base=read(ref)
        partial=root/'actions'
        if m=='I':
            offsets=np.load(ref/'grasps.npy')
            for k in (8,16):
                parts+=action(None,base,offsets,k,'policy')
                for name in ('vxp','vxm','wzp','wzm','armp','armm'):
                    p=partial/(pre+'k'+str(k)+name)
                    if (p/'pass').exists():parts+=action(p,base,offsets,k,name)
        for name in (['z0','z4','p0','m0','p4','m4'] if m=='I' else ['z0','z4']):
            p=partial/(pre+'close'+name)
            if name=='z0' or (p/'pass').exists():grip+=close(p,base,m,name)
    save(D/'action_samples.csv.gz',parts)
    save(D/'closure_samples.csv.gz',grip)

def table(name):
    return np.genfromtxt(D/(name+'_samples.csv.gz'),delimiter=',',names=True,dtype=None,encoding='utf8')

def boot(y,i):
    # Paired resampling of shapes, not of the different forks of a given reset.
    count=np.bincount(i%45,minlength=45)
    total=np.bincount(i%45,weights=y,minlength=45)
    rng=np.random.default_rng(1218)
    weights=rng.multinomial(45,np.ones(45)/45,size=10000)
    z=weights@count;valid=z>0
    return np.quantile((weights[valid]@total)/z[valid],[.025,.975])

def rank_tests(x):
    tests=[];gaps=[];choices=[]
    for k in (8,16):
        g=x[x['k']==k]
        modes=['policy','vxp','vxm','wzp','wzm','armp','armm']
        st={s:g[g['mode']==s] for s in modes if np.any(g['mode']==s)}
        base=st['policy'];j=base['before20']==1
        assert all(np.array_equal(a['id'],base['id']) for a in st.values())
        names=['d43','T0','FIX','ONE','ITG']
        cases=[]
        for route in ('vx','wz','arm'):
            if route+'p' not in st or route+'m' not in st:continue
            a,b=st[route+'p'][j],st[route+'m'][j]
            cases.append((route,a,b))
        if not cases:continue
        if len(cases)==3:
            cases.append(('pooled',np.concatenate([r[1] for r in cases]),np.concatenate([r[2] for r in cases])))
        for route,a,b in cases:
            delta=a['held']-b['held']
            changed=delta!=0
            scores={}
            baseline=(a['held']+b['held'])/2
            for key in names:
                # Terminal and lift are excluded by the prefix and assertions.
                # At a common start, smaller next time = larger shaping reward.
                diff=b[key]-a[key]
                sign=np.where(abs(diff)<=1e-6,0,np.sign(diff))
                scores[key]=sign
                win=(sign*delta>0);lose=(sign*delta<0)
                value=baseline+.5*sign*delta
                tests.append(dict(k=k,axis=route,key=key,n=len(delta),resets=len(np.unique(a['id'])),
                     changed=changed.sum(),ties=(sign==0).sum(),correct=win.sum(),wrong=lose.sum(),neutral=changed.sum()-win.sum()-lose.sum(),
                     hit_rate=(win.sum()+.5*(changed.sum()-win.sum()-lose.sum()))/max(changed.sum(),1),
                     selected_pct=value.mean()*100,coin_pct=baseline.mean()*100,
                     sign_positive=(sign>0).sum(),plus_pct=a['held'].mean()*100,minus_pct=b['held'].mean()*100,
                     abs_time_diff_md=np.median(abs(diff)),abs_hand_m_md=np.median(abs(a['dy']-b['dy']))))
            for key in names[:-1]:
                u,v=scores['ITG'],scores[key]
                disagree=u*v<0
                diff=.5*(u-v)*delta
                lo,hi=boot(100*diff,a['id'])
                time=.5*(u-v)*(a['entry_cap']-b['entry_cap'])
                entry=.5*(u-v)*(a['entry05']-b['entry05'])
                gaps.append(dict(k=k,axis=route,first='ITG',second=key,n=len(delta),disagree=disagree.sum(),
                     different_and_decisive=(changed&disagree).sum(),only_ITG=(disagree&(diff>0)).sum(),
                     only_other=(disagree&(diff<0)).sum(),delta_pp=diff.mean()*100,lo=lo,hi=hi,
                     entry05_diff_pp=100*entry.mean(),time05_diff_s=time.mean()))
        if len(st)==7:
            # Preserve the ordinary policy among seven alternatives. Where clips
            # duplicate commands, use the original policy first to break ties.
            def vals(key):return np.stack([st[q][key][j] for q in modes])
            succ=vals('held');reach=vals('entry05');time=vals('entry_cap')
            rewards=vals('ITG')
            r=np.arange(succ.shape[1]);best=np.argmin(rewards,axis=0)
            for key in ['policy']+names:
                idx=np.zeros(len(r),int) if key=='policy' else vals(key).argmin(0)
                y=succ[idx,r]
                diff=succ[best,r]-y
                lo,hi=boot(diff*100,base['id'][j])
                choices.append(dict(k=k,key=key,n=len(y),held=y.sum(),held_pct=y.mean()*100,
                                    entered05=reach[idx,r].sum(),entry_cap=time[idx,r].mean(),ITG_better=(diff>0).sum(),
                                    ITG_worse=(diff<0).sum(),delta_pp=diff.mean()*100,lo=lo,hi=hi,
                                    **{'pick_'+s:int((idx==i).sum()) for i,s in enumerate(modes)}))
    if tests:output('action_ranking.csv',tests);output('action_gaps.csv',gaps)
    if choices:output('seven_choices.csv',choices)

def lag_tests(x):
    out=[]
    for m in ('I','G'):
        g=x[x['model']==m];data={s:g[g['mode']==s] for s in np.unique(g['mode'])}
        ref=data['z0'];active=ref['tr']==1
        eq=np.all(np.stack([t['match']==1 for t in data.values()]),0)
        for mode,u in data.items():
            for subset,sel in [('all',np.ones(len(u),bool)),('same_prefix',eq)]:
                a=u[sel];b=ref[sel]
                if not len(a):continue
                diff=a['held']-b['held'];lo,hi=boot(diff*100,a['id'])
                out.append(dict(model=m,mode=mode,subset=subset,n=len(a),triggered=active.sum(),matched=(u['match']==1).sum(),
                    success=a['held'].sum(),delta_pp=diff.mean()*100,lo=lo,hi=hi,lost=(diff<0).sum(),gained=(diff>0).sum(),
                    dy_cmd_mean=np.nanmean(a['delta_y']),dy_hand_mean=np.nanmean(a['shift_y']),dw80_mean=np.nanmean(a['w80change']),
                    aperture80=np.nanmean(a['width80']),physics_fails=(a['outcome']=='physics_failed').sum()))
    output('closure.csv',out)
if __name__=='__main__':
    if len(sys.argv)>1:
        assert sys.argv[1]=='--build'
        build(Path(sys.argv[2]))
    rank_tests(table('action'))
    lag_tests(table('closure'))

