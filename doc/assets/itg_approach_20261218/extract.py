"""Compute approach, closure, time-to-arrival and paired diagnostics.
Usage: python extract.py <scratch from replay.sh>. All distances in metres, times s.
"""
from pathlib import Path
import sys, os, csv, gzip, json, re, hashlib, math, warnings
import numpy as np
from scipy.spatial.transform import Rotation
here=Path(__file__).resolve().parent
def div(a,b):return a/np.maximum(b,1e-8)
def norm(a):return np.linalg.norm(a,axis=-1)
def dot(a,b):return np.sum(a*b,axis=-1)
def first(mask,t):
    idx=mask.argmax(0)
    return np.where(mask.any(0),t[idx],np.nan),idx

def read_one(path):
    with np.load(path/'wave0.npz') as u:
        H=u['high'].astype(float);low=u['low']; ticks=u['t']; t=ticks*.02
        speed=u['belt'].astype(float);q0=u['q0']
        T={int(k):u[k].astype(float) for k in u.files if k.isdigit()}
    n=H.shape[1];ix=np.arange(n)
    with (path/'episodes.csv').open() as f:
        rows=sorted(csv.DictReader(f),key=lambda r:int(r['env_id']))
    assert len(rows)==n and all(int(r['env_id'])==j and int(r['wave'])==0 for j,r in enumerate(rows))
    def col(k,v=float):return np.array([v(r[k]) if r[k] else np.nan for r in rows])
    def yes(k):return col(k,str)=='True'
    ok=yes('success');steps=col('steps',int)
    assert np.all(np.abs(t[steps]-col('seconds'))<1e-5)
    assert np.max(abs(H[1:,:,:3]-low[ticks[1:]-1,:,:3]))<1e-5
    live=np.arange(len(t))[:,None]<=steps
    e=H[:,:,:3];o=H[:,:,10:13];b=H[:,:,23:26]
    rel=o-e;d=norm(rel)
    assert np.max(abs(H[:,:,47]-d)[live])<1e-4
    z=np.load(path/'grasps.npy')
    # Rigid candidate offsets; never repeat the base-motion compensation.
    def candidates(x):
        R=Rotation.from_quat(x[:,13:17]).as_matrix()
        return np.einsum('nij,ncj->nci',R,z[ix%45])+x[:,None,10:13]
    candmin=[];points=[]
    for x in H:
        c=candidates(x);dist=norm(c-x[:,None,:3])
        candmin.append(dist.min(axis=1));points.append(c[ix,dist.argmin(axis=1)])
    dc=np.stack(candmin);p=np.stack(points)
    rvec=p-o;vc=H[:,:,17:20]+np.cross(H[:,:,20:23],rvec);ve=H[:,:,3:6]
    relv=ve-vc
    info={'id':ix,'object':col('object',str),'speed0':speed,'belt_end':col('belt_vy_mps'),
          'y':np.sign(speed),'steps':steps,'duration':t[steps],'held':ok.astype(int),'lift':yes('ever_lifted').astype(int),
          'outcome':col('outcome',str),'close':yes('closure_found').astype(int),'close_s':col('closure_s'),
          'pre_lift_s':col('first_lift_s'),'height0':o[0,:,2],
          'd0':d[0], 'min_d':np.where(live,d,np.inf).min(axis=0),
          'min_g':np.where(live,dc,np.inf).min(axis=0)}
    for r in [.3,.2,.1,.05]:
        info['obj%02d'%int(r*100)],_=first(live&(d<r),t)
    for r in [.2,.1,.05,.03]:
        info['cand%02d'%int(r*100)],_=first(live&(dc<r),t)
    # A geometric diagnostic. Over an interval, project hand and belt speeds onto
    # the axis perpendicular to initial hand-target LOS, in horizontal world XY.
    for a,j in [(4,8),(4,10),(10,13),(13,16),(16,20)]:
        los=rel[a,:,:2];side=np.stack([-los[:,1],los[:,0]],axis=-1)
        side=div(side,norm(side)[:,None])
        dt=t[j]-t[a]
        motion=(e[j,:,:2]-e[a,:,:2])/dt
        bm=(b[j,:,:2]-b[a,:,:2])/dt
        vproj=speed*side[:,1]
        keep=live[j]&(abs(vproj)>.05)
        ratio=np.divide(dot(motion,side),vproj,out=np.zeros(n),where=keep)
        info['q%d_%d'%(a,j)]=np.where(keep,ratio,np.nan)
        info['toward%d_%d'%(a,j)]=np.where(live[j],(norm(los)-norm(rel[j,:,:2]))/dt,np.nan)
        info['side%d_%d'%(a,j)]=np.where(live[j],np.sign(speed)*motion[:,1],np.nan)
        if (a,j)==(4,10):info['base_q']=np.where(keep,dot(bm,side)/(vproj+1e-15),np.nan)
    for j in [4,8,10,12,14,16,18,20]:
        for pos,key in ((e,'ee'),(o,'obj'),(b,'base')):
            info[key+'_y%d'%j]=(pos[j,:,1]-pos[0,:,1])*np.sign(speed)
        info['seconds%d'%j]=np.full(n,t[j])
        info['lag%d'%j]=rel[j,:,1]*np.sign(speed)
        info['dist%d'%j]=d[j];info['v%d'%j]=H[j,:,18]*np.sign(speed)
    # Fingertip net forces also include table/other contacts; confirm robustness
    # at a gate and on trials without a previous near-target force event.
    ell=np.arange(1,len(low)+1)[:,None]
    low_dist=norm(low[:,:,:3]-low[:,:,3:6])
    near=(low_dist<.15)&(ell<=ticks[steps])
    # At 50 Hz, to distinguish real differences from high-level quantization.
    for lim in (.3,.2,.1):
        info['hires%d'%int(lim*100)],idx=first((low_dist<lim)&(ell<=ticks[steps]),ell[:,0]*.02)
        if lim==.2:
            tr=low[:,:,:3]-low[:,:,3:6]
            net=tr[idx,ix]-tr[np.maximum(idx-6,0),ix]
            info['hires_vy']=np.where(idx>=6,np.abs(net[:,1])/.12,np.nan)
            info['hires_vxy']=np.where(idx>=6,norm(net[:,:2])/.12,np.nan)
            info['hires_lag']=np.where(idx>=6,np.abs(tr[idx,ix,1]),np.nan)
    force=low[:,:,6:8].max(axis=-1); fi=np.arange(1,len(low)+1)*.02
    for lim in (.2,1.,3.):
        contact=near&(force>lim)
        k1=np.where(contact.any(0),contact.argmax(0)+1,0)
        info['force%02d'%int(lim*10)]=np.where(k1>0,k1*.02,np.nan)
    info['twin'],_=first(near&(low[:,:,6:8].min(axis=-1)>1.),fi)
    close=(H[1:,:,42]<0)&(H[:-1,:,42]>=0)&(d[1:]<.20)&live[1:]
    assert (close.any(0)==yes('closure_found')).all()
    firstclose=close.argmax(0)+1
    assert np.allclose(t[firstclose[yes('closure_found')]],col('closure_s')[yes('closure_found')],atol=1e-5)
    # Use the pre-command instant for closure and the actual first gate sample otherwise.
    for key,when,valid in [('pre',firstclose-1,close.any(0)),('post',firstclose,close.any(0))]+[
        ('r'+str(int(r*100)),(d<r).argmax(0),((d<r)&live).any(0)) for r in (.3,.2,.1)]:
        j=when;at=(j,ix); delta=p[at]-e[at];u=relv[at];vh=H[at][:,17:20]
        line=div(delta,norm(delta)[:,None])
        vel=dot(u,line)
        # Position after one nominal high-level interval if the relative velocity persisted.
        quantities={'s':t[j],'d':d[at],'g':dc[at],'v':norm(u),'vx':u[:,0],
                    'vy':u[:,1]*np.sign(speed),'speed_y':abs(u[:,1]),'vz':u[:,2],
                    'relxy':norm(u[:,:2]),'relobj':norm(ve[at]-vh),
                    'gap_y':delta[:,1]*np.sign(speed),'along':vel,'side':norm(u-vel[:,None]*line),
                    'next':norm(delta-.15*u),'w':H[at][:,45]-H[at][:,46],
                    'delta_belt':np.abs(vh[:,1]-col('belt_vy_mps'))}
        if key=='r20':
            # Compare a point prediction with the worst displacement at both
            # ends of a short interval. Each candidate keeps its own identity.
            pg=candidates(H[at])
            dx=pg-e[at][:,None,:]
            uall=ve[at][:,None,:]-(vh[:,None,:]+np.cross(H[at][:,None,20:23],pg-o[at][:,None,:]))
            tc=np.clip(div(dot(dx,uall),dot(uall,uall)),0,.45)
            miss=norm(dx-tc[...,None]*uall)
            quantities.update(miss=miss.min(1),rel_y_origin=np.abs((ve[at]-vh)[:,1]),
                              ee_y=ve[at][:,1]*np.sign(speed),free_y=np.abs(delta[:,1]-.15*u[:,1]))
            for horizon in (.15,.30):
                pred=dx-horizon*uall
                quantities['drift%d'%int(100*horizon)]=norm(pred).min(1)
                quantities['planar%d'%int(100*horizon)]=norm(pred[:,:,:2]).min(1)
            # Start of interval is varied (0..0.33 s), interval lasts .12 s.
            # Constant velocity makes the maximum occur at the two endpoints.
            worst=np.full(n,np.inf)
            for sec in np.linspace(0,.33,12):
                err=np.maximum(norm(dx-sec*uall),norm(dx-(sec+.12)*uall))
                worst=np.minimum(worst,err.min(1))
            quantities['tube']=worst
        for var,value in quantities.items():info[key+'_'+var]=np.where(valid,value,np.nan)
    # Sample prior to first near-finger event. 120 ms of motion ending 40 ms
    # before the event. No inference about whether fingers touched the object.
    tick=np.where(np.isfinite(info['force10']),np.rint(np.nan_to_num(info['force10'])*50).astype(int),0)
    okf=tick>=9
    end=low[np.maximum(tick-1-2,0),ix,:6];prev=low[np.maximum(tick-1-8,0),ix,:6]
    delta=(end[:,:3]-prev[:,:3])-(end[:,3:]-prev[:,3:])
    info['bf_absy']=np.where(okf,abs(delta[:,1])/.12,np.nan)
    info['bf_speedxy']=np.where(okf,norm(delta[:,:2])/.12,np.nan)
    info['bf_d']=np.where(okf,norm(end[:,:3]-end[:,3:]),np.nan)
    info['bf_xy']=np.where(okf,norm(end[:,:2]-end[:,3:5]),np.nan)
    info['bf_y']=np.where(okf,np.abs(end[:,1]-end[:,4]),np.nan)
    info['bf_projected']=np.where(okf,norm((end[:,:2]-end[:,3:5])+delta[:,:2]*.5),np.nan)
    for ms in [240,160,120,80,40]:
        at=np.maximum(tick-1-ms//20,0)
        xy=low[at,ix,:2]-low[at,ix,3:5]
        info['bf_xy%d'%ms]=np.where(tick>ms//20,norm(xy),np.nan)
    info['bf_window']=np.max(np.stack([info['bf_xy%d'%m] for m in (160,120,80,40)]),axis=0)
    info['hold6']=((ok)&(t[steps]<=6.)).astype(int)
    # Training-model readout versus true future near-entries; use once-frozen policies only.
    timing=[]
    for k,ss in T.items():
        eligible=(steps>k)&(dc[:k+1].min(0)>=.10)&(d[:k+1].min(0)>=.2)
        if not eligible.any():continue
        now=ss[:,0];tau=ss[:,-1]
        fixed=ss[:,3]
        one=ss[ix,np.clip(np.rint(now/.3).astype(int),0,15)]
        goals=candidates(H[k])
        vec=goals-e[k,:,None,:]
        vt=H[k,:,18] if path.name.endswith(('up','down')) else speed
        # Constant-speed point interception. Constrain to a 4.5 s forecast.
        point={}
        for v in (.55,.6,.65,.7,.75,.8,1.):
            r2=norm(vec)**2;bb=vec[:,:,1]*vt[:,None];aa=v*v-vt[:,None]**2
            disc=bb**2+aa*r2
            eta=np.where((disc>=0)&(aa>0),div(bb+np.sqrt(np.maximum(disc,0)),aa),np.inf)
            point['p%d'%int(round(v*100))]=np.min(eta,1)
        y={'id':ix,'object':col('object',str),'k':np.full(n,k),'elapsed':np.full(n,t[k]),
           'belt':speed,'d':dc[k],'T0':now,'FIX':fixed,'ONE':one,'ITG':tau,
           'has_cross':np.any(ss[:,:16]<=.3*np.arange(16),1).astype(int),
           'held':ok.astype(int),'min_after':np.where(live[k+1:],dc[k+1:],np.inf).min(0),**point}
        for r in ('03','05','10'):y['y'+r]=info['cand'+r]-t[k]
        timing.append({key:a[eligible] for key,a in y.items()})
    init=np.column_stack((H[0,:,:36],q0,speed))
    return info,timing,init,t
def rows(data):
    return ({k:(format(v,'.8g') if isinstance(v,(np.floating,float)) else v) for k,v in zip(data,record)}
            for record in zip(*data.values()))
def save(path,records):
    with path.open('wb') as f:
        import io
        with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0) as gz, io.TextIOWrapper(gz,encoding='utf-8',newline='') as s:
            w=None
            for r in records:
                if w is None:
                    w=csv.DictWriter(s,list(r));w.writeheader()
                w.writerow(r)
def main():
    root=Path(sys.argv[1])
    paths=sorted(p.parent for p in root.glob('*/pass'))
    loc=root/'reduced';loc.mkdir(exist_ok=True)
    for path in paths:
        print('extract',path.name,flush=True)
        target=loc/(path.name+'.csv.gz')
        meta=loc/(path.name+'.npz')
        if target.exists() and meta.exists() and target.stat().st_mtime>max(os.path.getmtime(__file__),(path/'pass').stat().st_mtime):
            continue
        data,timing,init,t=read_one(path)
        save(target,rows(data))
        if timing:save(loc/(path.name+'.times.csv.gz'),(r for part in timing for r in rows(part)))
        np.savez_compressed(meta,init=init,t=t)
        print('win',data['held'].sum(),'lead',np.nanmedian(data['q4_10']),'mean closest',np.nanmean(data['min_g']))
if __name__=='__main__':main()
