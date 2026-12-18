"""Paired closure and hold diagnostics. Run python near.py RAW_ROOT [EXPORT] [25000|30000] [natural|slow|fast]."""
from pathlib import Path
import sys,csv,re
import numpy as np
from scipy.spatial.transform import Rotation
root=Path(sys.argv[1]); out=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent
out.mkdir(parents=True,exist_ok=True)
step=int(sys.argv[3]) if len(sys.argv)>3 else 30000
setting=sys.argv[4] if len(sys.argv)>4 else 'natural'
assert setting in ('natural','slow','fast')
seed={30000:31001,25000:31002}[step] if setting=='natural' else 31003
def write(file,rows):
    with (out/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:round(float(v),6) if isinstance(v,np.floating) and np.isfinite(v) else v for k,v in row.items()})

def norm(a): return np.linalg.norm(a,axis=-1)

def analyze(model):
    folder=root/f'ed992c5-{model}{step}-{seed}-{setting}'
    with (folder/'episodes.csv').open() as f:
        rows=sorted(csv.DictReader(f),key=lambda r:int(r['env_id']))
    n=len(rows); i=np.arange(n)
    assert all(int(r['wave'])==0 and int(r['env_id'])==k for k,r in enumerate(rows))
    def col(s): return np.array([r[s] for r in rows])
    with np.load(folder/'wave0.npz') as z:
        h=z['high'];l=z['low']; t=z['t']; initial=np.column_stack([h[0,:,:36],z['q0'],z['belt']])
        belt=z['belt']
    assert l.shape[-1]==20
    success=col('success')=='True'
    steps=col('steps').astype(int)
    assert np.allclose(t[steps]*.02,col('seconds').astype(float))
    assert np.allclose(h[1:,:,:3],l[t[1:]-1,:,:3],atol=1e-6)
    pos=h[:,:,:3]-h[:,:,10:13];dist=norm(pos)
    live=np.arange(len(t))[:,None]<=steps
    assert np.allclose(dist[live],h[:,:,47][live],atol=1.e-4)
    close=(h[1:,:,42]<0)&(h[:-1,:,42]>=0)&(dist[1:]<.2)&live[1:]
    pre=close.argmax(0)
    near=close.any(0)
    assert np.array_equal(near,col('closure_found')=='True')
    assert np.allclose(t[pre[near]+1]*.02,col('closure_s')[near].astype(float))
    assert pre[near].min()>2
    llive=np.arange(len(l))[:,None]<t[steps]
    r=l[:,:,:3]-l[:,:,3:6]
    z=norm(r)
    close_range=(z<.15)&llive
    finger=l[:,:,6:8]
    c1=close_range&(finger.max(axis=-1)>1.)
    c2=close_range&(finger.min(axis=-1)>1.)
    # First 5 cm vertical rise from reset while the hand is within 20 cm.
    rise5=llive&((l[:,:,5]-h[0,:,12])>=.05)&(z<.20)
    def first(mask):return np.where(mask.any(0),(mask.argmax(0)+1)*.02,np.nan)
    flags=dict(center20=(llive&(z<.2)).any(0),center10=(llive&(z<.1)).any(0),
            center05=(llive&(z<.05)).any(0),near_close=near,
            force_1=c1.any(0),force_2=c2.any(0),
            force_2_120ms=(np.logical_and.reduce([c2[k:len(l)-5+k] for k in range(6)])).any(0),
            rise5=rise5.any(0),lift=col('ever_lifted')=='True',held=success)
    out=dict(env_id=i,object=col('object'),belt=belt,outcome=col('outcome'),
             first20=first((z<.2)&llive),first_force=first(c1),first_both=first(c2),
             first_rise5=first(rise5),close_time=np.where(near,t[pre+1]*.02,np.nan),
             close_from20=np.where(near,t[pre+1]*.02-first((z<.2)&llive),np.nan))
    g=np.load(folder/'grasps.npy')
    assert g.shape==(45,30,3)
    assert all(out['object'][j]==out['object'][j%45] for j in i)
    local=g[i%45]
    R0=Rotation.from_quat(h[0,:,13:17])
    # Independently anchor proximity to a measured force event. A finger
    # force may also reflect contact with the belt, not just the object.
    for frames in [12,6,2]:
        ok=c1.any(0)&(c1.argmax(0)>=frames+6)
        k=np.maximum(c1.argmax(0)-frames,6)
        f=l[k,i]; R=Rotation.from_quat(f[:,12:16])
        errors=norm(R.inv().apply(r[k,i])[:,None,:]-local)
        nearest=errors.min(axis=1)
        dy=(r[k,i]-R.apply(local[i,errors.argmin(axis=1)]))[:,1]
        tilt=np.degrees(np.arccos(np.clip((R*R0.inv()).as_matrix()[:,2,2],-1.,1.)))
        rb=100*r[k,i]
        vb=(r[k,i]-r[k-6,i])/.12
        for key,value in dict(cand_cm=100*nearest,cand_abs_y_cm=100*abs(dy),cand_lag_cm=-100*np.sign(belt)*dy,center_cm=norm(rb),tilt_deg=tilt,
            abs_y_cm=abs(rb[:,1]),lag_cm=-np.sign(belt)*rb[:,1],abs_z_cm=abs(rb[:,2]),abs_vy=abs(vb[:,1]),vxy=norm(vb[:,:2])).items():
            out[f'force_minus{frames*20}_'+key]=np.where(ok,value,np.nan)
    def metrics(prefix,k,ok):
        idx=(k,i)
        a=h[idx]; R=Rotation.from_quat(a[:,13:17])
        errors=norm(R.inv().apply(pos[idx])[:,None,:]-local)
        nearest=errors.min(axis=1)
        dy=(pos[idx]-R.apply(local[i,errors.argmin(axis=1)]))[:,1]
        tilt=np.degrees(np.arccos(np.clip((R*R0.inv()).as_matrix()[:,2,2],-1.,1.)))
        # 120 ms mean relative speed ending at the last state prior to the high-level action.
        f=t[k]-1
        rv=(r[f,i]-r[f-6,i])/.12
        for key,value in dict(cand_cm=100*nearest,cand_abs_y_cm=100*abs(dy),cand_lag_cm=-100*np.sign(belt)*dy,center_cm=100*dist[idx],tilt_deg=tilt,
                abs_y_cm=100*abs(pos[idx][:,1]),lag_cm=-100*np.sign(belt)*pos[idx][:,1],abs_z_cm=100*abs(pos[idx][:,2]),
                aperture_mm=1000*(a[:,45]-a[:,46]),abs_vy=abs(rv[:,1]),vxy=norm(rv[:,:2]),vxyz=norm(rv)).items():
            out[prefix+'_'+key]=np.where(ok,value,np.nan)
    metrics('pre',pre,near)
    metrics('prev',np.maximum(0,pre-1),near)
    metrics('post',pre+1,near)
    flags.update(close_2cm=out['pre_cand_cm']<2,close_3cm=out['pre_cand_cm']<3,close_4cm=out['pre_cand_cm']<4,
                 consecutive_3cm=(out['pre_cand_cm']<3)&(out['prev_cand_cm']<3),
                 close3_held=(out['pre_cand_cm']<3)&success)
    # Diagnostics on ten consecutive successful high-level samples, expressed in TCP coordinates.
    ix=i[success]; tick=steps[ix,None]-np.arange(9,-1,-1)
    hh=h[tick,ix[:,None]].astype(float)
    assert np.all(hh[:,:,42]<0) and np.all(hh[:,:,47]<.2)
    e=Rotation.from_quat(hh[:,:,6:10].reshape(-1,4))
    o=Rotation.from_quat(hh[:,:,13:17].reshape(-1,4))
    off=e.inv().apply((hh[:,:,10:13]-hh[:,:,:3]).reshape(-1,3)).reshape(-1,10,3)
    orient=(e.inv()*o).as_quat().reshape(-1,10,4)
    angle=2*np.degrees(np.arccos(np.clip(abs((orient*orient[:,:1]).sum(axis=-1)),0,1)))
    fk=t[tick]-1
    gap=l[fk,ix[:,None],8]
    forces=l[fk,ix[:,None],6:8]
    for key,value in dict(slip_mm=1000*norm(off-off[:,:1]).max(1),rotation_deg=angle.max(1),
            end_width_mm=1000*gap[:,-1],min_width_mm=1000*gap.min(1),
            two_fingers=(forces.min(-1)>1.).sum(axis=1),duration=t[steps[ix]]*.02).items():
        out[key]=np.full(n,np.nan);out[key][ix]=value
    for limit in (5,10,20,30):
        flags['slip_le%d'%limit]=out['slip_mm']<=limit
    flags.update(slip20_angle20=(out['slip_mm']<=20)&(out['rotation_deg']<=20),
                 width_lt99=out['end_width_mm']<99,
                 bilateral8=out['two_fingers']>=8)
    return out,flags,initial,g,t

def main():
    g,G,initial1,gs1,t1=analyze('G')
    w,W,initial2,gs2,t2=analyze('I')
    assert np.array_equal(g['object'],w['object'])
    assert np.array_equal(initial1,initial2)
    assert np.array_equal(gs1,gs2)
    assert np.array_equal(t1[:min(len(t1),len(t2))],t2[:min(len(t1),len(t2))])
    n=len(g['object'])
    details={'env_id':g['env_id'],'object':g['object'],'belt':g['belt']}
    for name,x,f in [('G',g,G),('I',w,W)]:
        details.update({name+'_'+k:v for k,v in x.items() if k not in ('env_id','object','belt')})
        details.update({name+'_'+k:v.astype(int) for k,v in f.items()})
    if step==30000 and setting=='natural':
        write('episodes.csv',[dict(zip(details,record)) for record in zip(*details.values())])
    wins=G['held']&W['held'];lost=~G['held']&~W['held']
    broad=[('all',np.ones(n,bool)),('plus',g['belt']>0),('minus',g['belt']<0),
           ('lt04',abs(g['belt'])<.4),('ge04',abs(g['belt'])>=.4),
           ('won_both',wins),('won_G',G['held']&~W['held']),('won_I',~G['held']&W['held']),('lost_both',lost)]
    for direction,sign in [('plus',1),('minus',-1)]:
        for speed,mask in [('lt04',abs(g['belt'])<.4),('ge04',abs(g['belt'])>=.4)]:
            broad.append((direction+'_'+speed,mask&(g['belt']*sign>0)))
    # Exploratory stratification using training logs, not the evaluation outcomes.
    csvpath=Path(__file__).resolve().parent.parent/'logs'/'objects.csv'
    if csvpath.exists():
        with csvpath.open() as f:
            rates={r['object']:float(r['W2_30000' if step==30000 else 'W2_24240']) for r in csv.DictReader(f)}
        training=np.array([rates[name] for name in g['object']])
        broad.extend([('train_lt10',training<.1),('train_lt50',training<.5),('train_ge50',training>=.5)])
    objects=[(o,g['object']==o) for o in sorted(set(g['object']))]
    # Audits the first recorded episode, separate from warnings from idled environments.
    alerts=[]
    warned=np.zeros(n,dtype=bool)
    for mode in ('G','I'):
        folder=root/f'ed992c5-{mode}{step}-{seed}-{setting}'
        with (folder/'episodes.csv').open() as stream:
            records=sorted(csv.DictReader(stream),key=lambda row:int(row['env_id']))
        log=folder.with_suffix('.log')
        if not log.exists():continue
        pattern=r'\[PhysX\].*?env_step=(\d+).*?env=\[(.*?)\]'
        for hit in re.finditer(pattern,log.read_text()):
            tick=int(hit.group(1))-step
            for j in map(int,hit.group(2).split(',')):
                warned[j]=True
                row=records[j]
                alerts.append(dict(model=mode,env_id=j,object=row['object'],outcome=row['outcome'],
                                   warning_step=tick,terminal_step=row['steps'],after_end=tick>int(row['steps'])))
    if alerts:
        write('solver_audit.csv',alerts)
        broad.append(('exclude_warned_id',~warned))
    # Exclude any pair with a physics rollback as a sensitivity check.
    nop=(g['outcome']!='physics_failed')&(w['outcome']!='physics_failed')
    broad.append(('exclude_solver',nop))
    rows=[];rates=[]
    by_group=broad+objects if step==30000 and setting=='natural' else broad
    for label,group in by_group:
        if not group.any():continue
        for key in G:
            a,b=G[key][group],W[key][group]
            rates.append(dict(group=label,metric=key,n=len(a),G=a.sum(),I=b.sum(),
                Gonly=(a&~b).sum(),Ionly=(b&~a).sum(),net=int(b.sum())-int(a.sum())))
        for key in list(g)[4:]:
            valid=group&np.isfinite(g[key])&np.isfinite(w[key])
            a,b=g[key][valid],w[key][valid]
            if not len(a):continue
            rows.append(dict(group=label,metric=key,n=len(a),G_med=np.median(a),I_med=np.median(b),
                   G_p90=np.quantile(a,.9),I_p90=np.quantile(b,.9),I_less=(b<a).sum(),G_less=(a<b).sum(),
                   median_pair=np.median(b-a)))
    write('paired.csv',rows);write('events.csv',rates)
    failure=[]
    for label,group in by_group:
        rec=dict(group=label,count=group.sum())
        for m,x in [('G',G),('I',W)]:
            failed=~x['held']&group
            for key,z in dict(fail=failed,no_close=failed&~x['near_close'],
                close_no_lift=failed&x['near_close']&~x['lift'],
                close_lost_after_lift=failed&x['near_close']&x['lift'],
                never_lift=failed&~x['lift'],never_rise=failed&~x['rise5'],
                lift_then_failed=failed&x['lift'],close_aligned_no_lift=failed&x['close_3cm']&~x['lift'],
                wide=group&x['held']&~x['width_lt99']).items():
                rec[m+'_'+key]=z.sum()
        failure.append(rec)
    write('failures.csv',failure)
    for rec in rates:
        if rec['group']=='all':print(rec['metric'],rec['G'],rec['I'],rec['net'])
    for rec in rows:
        if rec['group']=='all' and not rec['metric'].startswith(('post','prev')):
            print(rec['metric'],rec['n'],*[round(float(rec[k]),4) for k in ['G_med','I_med','median_pair','I_less','G_less']])
    print(failure[0])
    print('most failures',[(r['group'],r['I_fail']) for r in sorted(failure[len(broad):],key=lambda x:-x['I_fail'])[:12]])
if __name__=='__main__':main()
