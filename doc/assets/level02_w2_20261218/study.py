"""python study.py /path/to/replay. Archive timing, paired paths, per-object and overall outcomes."""
import csv,sys,hashlib,gzip,io,shutil
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
import re
D=Path(__file__).resolve().parent
raw=Path(sys.argv[1])
out=D/'eval'
out.mkdir(exist_ok=True)
old=D.parent/'itg_approach_20261218'
sys.path.insert(0,str(old))
import extract
recipe=yaml.safe_load(Path('DQ_high-level/data/cfg/DQ_teacher_d1_piper_shapes.yaml').read_text())
keep=recipe['keep']
def save(name,rows):
    if not rows:return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k:format(x,'.8g') if isinstance(x,(float,np.floating)) else x for k,x in r.items()})

def ci(diff,objs):
    key,inv=np.unique(objs,return_inverse=True)
    draws=np.random.default_rng(20261218).integers(len(key),size=(10000,len(key)))
    pct=np.bincount(inv,weights=diff)[draws].sum(1)/np.bincount(inv)[draws].sum(1)
    return np.quantile(pct,[.025,.975])

def norm(a):return np.linalg.norm(a,axis=-1)
def dot(x,y):return (x*y).sum(-1)
def cross(x,y):return x[...,0]*y[...,1]-x[...,1]*y[...,0]
def calc(x,h,t,bank):
    e,o=h[:,:,:2],h[:,:,10:12]
    n=len(x['id'])
    # turn of the line of sight from EE to current object, observed over steps 4..10
    r=o[4]-e[4];s=o[10]-e[10]
    alive=x['steps']>10
    def mask(v):return np.where(alive,v,np.nan)
    def angle(a,b):return np.degrees(np.arctan2(cross(a,b),dot(a,b)))
    x['turn']=mask(abs(angle(r,s)))
    x['lead_deg']=mask(angle(r,e[10]-e[4])*np.sign(x['speed0']))
    side=np.stack((-r[:,1],r[:,0]),axis=1)/norm(r)[:,None]
    den=dot(o[10]-o[4],side)
    ok=alive&(abs(den)>.1*(t[10]-t[4]))
    x['q_start']=np.where(ok,dot(e[10]-e[4],side)/np.where(ok,den,1),np.nan)
    # Moving LOS normal. q=0 for straight pursuit and q=1 for transverse velocity matching.
    for u,v in [(4,10),(10,13),(13,16),(4,16)]:
        rel=o[u:v]-e[u:v]
        axis=np.stack((-rel[...,1],rel[...,0]),axis=-1)/np.maximum(1e-8,norm(rel)[...,None])
        dt=np.diff(t[u:v+1])[:,None]
        ov=dot(np.diff(o[u:v+1],axis=0),axis)/dt
        ev=dot(np.diff(e[u:v+1],axis=0),axis)/dt
        w=dt*(abs(ov)>=.10)
        usable=(x['steps']>v)&((w>0).sum(0)>=3)
        x['qs%d_%d'%(u,v)]=np.where(usable,(w*ov*ev).sum(0)/np.maximum(1e-9,(w*ov*ov).sum(0)),np.nan)
    # Fixed physical candidate picked by initial proximity in both policies.
    def pts(k):
        rot=Rotation.from_quat(h[k,:,13:17]).as_matrix()
        return (rot@bank.transpose(0,2,1)).transpose(0,2,1)+h[k,:,None,10:13]
    ids=norm(pts(0)-h[0,:,None,:3]).argmin(1)
    a,b=pts(4)[:,:,:2],pts(10)[:,:,:2]
    l=a-e[4,:,None,:]
    ratio=cross(l,e[10,:,None,:]-e[4,:,None,:])/np.where(abs(cross(l,b-a))>.01,cross(l,b-a),np.nan)
    x['q_pick']=mask(ratio[np.arange(n),ids])
    x['q30']=mask(np.nanmedian(ratio,axis=1))
    x['pick_id']=ids
    # Purely geometric ray. Positive h if mean heading points downstream.
    for k in [8,10,12]:
        a=k-2
        ve=(e[k]-e[a])/(t[k]-t[a])
        z=o[k]-e[k]
        ok=(x['steps']>k)&(z[:,0]>.2)&(ve[:,0]>.15)
        lead=ve[:,1]*z[:,0]/np.maximum(ve[:,0],.15)-z[:,1]
        x['aim%d'%k]=np.where(ok,lead/x['speed0'],np.nan)
    x['approached20']=np.isfinite(x['hires20']).astype(int)
    x['init_yaw']=Rotation.from_quat(h[0,:,13:17]).as_euler('xyz',degrees=True)[:,2]
    x['lag10']=mask(x['lag10'])
    x['min20']=np.where(alive,h[:11,:,47].min(axis=0),np.nan)
    for k in ('q4_10','toward4_10','base_q'):x[k]=mask(x[k])

def load(folder):
    path=raw/folder
    x,ts,init,t=extract.read_one(path)
    z=np.load(path/'wave0.npz')
    h=z['high'].astype(float)
    bank=np.load(path/'grasps.npy')[x['id']%45]
    calc(x,h,t,bank)
    z.close()
    extract.save(out/(folder+'.csv.gz'),extract.rows(x))
    if ts:
        extract.save(out/(folder+'.time.csv.gz'),(r for part in ts for r in extract.rows(part)))
    # Original positions in metres. No states after episode end.
    pos=h[:,:,[0,1,2,10,11,12,23,24,25]].astype('f4')
    pos[np.arange(len(t))[:,None]>x['steps']]=np.nan
    np.savez_compressed(out/(folder+'.paths.npz'),t=t,xyz=pos)
    return x,init,t,h

def table(g,i,tag):
    yg,yi=g['held'],i['held']
    diff=yi-yg
    names=g['object']
    v=g['speed0']
    masks={'all':v!=0,'+Y':v>0,'-Y':v<0,'<.4':abs(v)<.4,'>=.4':abs(v)>=.4,'keep26':np.isin(names,keep),
           'add19':~np.isin(names,keep),'both_success':(yg+yi)==2,'G_only':diff==-1,'I_only':diff==1,'both_fail':(yg+yi)==0,
           'both_valid':(g['outcome']!='physics_failed')&(i['outcome']!='physics_failed')}
    for direction in ['+Y','-Y']:
        for rate in ['<.4','>=.4']:masks[direction+rate]=masks[direction]&masks[rate]
    for key,mask in list(masks.items())+[(o,names==o) for o in np.unique(names)]:
        n=mask.sum()
        if not n:continue
        rec=dict(tag=tag,group=key,n=n,G=yg[mask].sum(),I=yi[mask].sum(),G_pct=yg[mask].mean()*100,I_pct=yi[mask].mean()*100,
                 pp=diff[mask].mean()*100,net=diff[mask].sum(),G_only=(diff[mask]<0).sum(),I_only=(diff[mask]>0).sum(),
                 both=((yg+yi)[mask]==2).sum(),neither=((yg+yi)[mask]==0).sum(),G_lift=g['lift'][mask].sum(),I_lift=i['lift'][mask].sum())
        if key in masks and key not in ['G_only','I_only','both_success','both_fail']:
            rec['low_pp'],rec['high_pp']=100*ci(diff[mask],names[mask])
        (groups if key in masks else objects).append(rec)
        if key not in masks:continue
        for k in ('q_start','q_pick','q30','q4_10','qs4_10','qs10_13','qs13_16','base_q','turn','lead_deg','aim8','aim10','aim12',
                  'toward4_10','lag10','lag16','hires20','hires10','hires_vy','hires_vxy','hires_lag','r20_speed_y','pre_g','pre_d','close_s',
                  'bf_xy160','min_g','pre_lift_s','duration'):
            ok=mask&np.isfinite(g[k]+i[k])
            if k=='duration':ok&=(yg+yi)==2
            if not ok.any():continue
            s,t=g[k][ok],i[k][ok]
            r=dict(tag=tag,group=key,metric=k,n=ok.sum(),G=np.median(s),I=np.median(t),G_mean=s.mean(),I_mean=t.mean(),
                   med_diff=np.median(t-s),I_more=(t>s).sum(),I_less=(t<s).sum(),G_positive=(s>0).sum(),I_positive=(t>0).sum())
            if key=='all' and k in ('qs4_10','q_pick','lag10','hires_vy','pre_g','turn','aim10'):
                r['diff_mean_lo'],r['diff_mean_hi']=ci(t-s,names[ok])
            metrics.append(r)
        if key in ('all','+Y','-Y'):
            for tm in np.arange(4.5,10.001,.1).round(1).tolist()+[12,15,16]:
                G=(yg&(g['duration']<=tm+1e-5))[mask]
                I=(yi&(i['duration']<=tm+1e-5))[mask]
                deadline.append(dict(tag=tag,group=key,t=tm,n=n,G=G.sum(),I=I.sum(),pp=100*(I-G).mean()))
            for m,x in zip('GI',(g,i)):
                outcomes.append(dict(tag=tag,group=key,model=m,n=n,**Counter(x['outcome'][mask])))
    print(tag,len(v),yg.sum(),yi.sum(),'q',*[round(np.nanmedian(x['qs4_10']),3) for x in (g,i)],'early',g['seconds4'][0],g['seconds10'][0],flush=True)


def speed_response():
    for m in 'GI':
        sl,fa=cache['slow',m],cache['fast',m]
        s,init,t,h=sl
        f,init2,t2,h2=fa
        assert np.array_equal(t[:17],t2[:17]) and np.array_equal(s['object'],f['object'])
        assert np.array_equal(s['y'],f['y'])
        assert np.allclose(abs(s['speed0']),.30) and np.allclose(abs(f['speed0']),.50)
        print(m,'reset shifts',[(j,np.max(abs(init[:,j]-init2[:,j]))) for j in range(init.shape[1]) if not np.array_equal(init[:,j],init2[:,j])])
        assert np.allclose(np.delete(init,[11,18,init.shape[1]-1],1),np.delete(init2,[11,18,init.shape[1]-1],1),atol=1e-6)
        assert np.max(abs(init[:,11]-init2[:,11]))<.0011
        for k in [4,8,10,12,16]:
            ok=(s['steps']>k)&(f['steps']>k)
            for field in ['ee','base','obj']:
                col=field+'_y'+str(k)
                paired[field+'_'+m+'_'+str(k)]=np.where(ok,(f[col]-s[col])*100,np.nan)
    for k in [4,8,10,12,16]:
        v=cache['fast','I'][0]
        for field in ['ee','base','obj']:
            g,i=[paired[field+'_'+m+'_'+str(k)] for m in 'GI']
            for group in [0,1,-1]:
                ok=np.isfinite(g+i)&((v['y']==group)|(group==0))
                lo,hi=ci((i-g)[ok],v['object'][ok])
                response.append(dict(step=k,t=v['seconds'+str(k)][0],field=field,axis=group,n=ok.sum(),
                                     G_cm=g[ok].mean(),I_cm=i[ok].mean(),I_larger=(i[ok]>g[ok]).sum(),lo=lo,hi=hi))
    paired.update(id=v['id'],object=v['object'],sign=v['y'])
    save('speed_pairs.csv',list(extract.rows(paired)))

if __name__=='__main__':
    groups,objects,metrics,deadline,outcomes,checks,response=[],[],[],[],[],[],[]
    cache,paired={},{}
    for tag,k,seed,mode in [('30k',30000,31001,'natural'),('25k',25000,31002,'natural'),('slow',30000,31003,'slow'),('fast',30000,31003,'fast')]:
        folders=['ed992c5-%s%d-%d-%s'%(m,k,seed,mode) for m in 'GI']
        if not all((raw/f/'pass').exists() for f in folders):continue
        for m,folder in zip('GI',folders):cache[tag,m]=load(folder)
        g,x,t,h=cache[tag,'G'];i,y,u,j=cache[tag,'I']
        assert np.array_equal(x,y) and np.array_equal(g['object'],i['object'])
        assert np.array_equal(g['pick_id'],i['pick_id'])
        k0=min(len(t),len(u))
        np.testing.assert_array_equal(t[:k0],u[:k0])
        checks.append(dict(tag=tag,seed=seed,n=len(g['id']),max_delta_init=abs(x-y).max(),max_delta_t=abs(t[:k0]-u[:k0]).max(),
            initial_sha=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(),
            t4=t[4],t10=t[10],min_dist_10=np.nanmin([g['min20'],i['min20']])))
        table(g,i,tag)
        if tag=='30k':
            rows=[]
            for z in range(len(g['id'])):
                row=dict(id=z,object=g['object'][z],belt=g['speed0'][z],height=g['height0'][z])
                for m,q in zip('GI',(g,i)):
                    for name in ['held','lift','outcome','duration','qs4_10','lag10','hires20','hires_vy','close_s','pre_g','pre_lift_s']:
                        row[m+'_'+name]=q[name][z]
                rows.append(row)
            save('pairs.csv',rows)
    if ('fast','I') in cache:speed_response()
    for k,v in [('groups',groups),('objects',objects),('paired_metrics',metrics),('deadlines',deadline),('outcomes',outcomes),('checks',checks),('speed_response',response)]:save(k+'.csv',v)
    
