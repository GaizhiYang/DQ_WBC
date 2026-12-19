"""Extract one row per scored episode. Retain the original official outcome."""
from pathlib import Path
import csv,sys,gzip,hashlib,re,json
import yaml
import numpy as np

HERE=Path(__file__).resolve().parent
CONFIG=next((HERE.parents[2]/'DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf').glob('esra_itg*/*.yaml'))
ASSETS=yaml.safe_load(CONFIG.read_text())['env']['asset']['asset_multi']
# Conveyor-specific rest height overrides the default YAML (utils/conveyor.py).
ASSETS["power_drill"]["height"]=0.027043
OUT=HERE/'eval'
OUT.mkdir(exist_ok=True)

def first(t,mask,n=1):
    counts=np.cumsum(mask,axis=0)
    counts[n:]-=counts[:-n].copy()
    reached=counts>=n
    return np.where(reached.any(0),t[reached.argmax(0)],np.nan)

def extract(folder,name):
    with (folder/'episodes.csv').open() as f:
        r=sorted(csv.DictReader(f),key=lambda row:int(row['env_id']))
    ids=np.arange(len(r))
    obj=[x['object'] for x in r]
    assert obj==list(ASSETS)*(len(r)//26)
    z=np.load(folder/'trace.npz')
    t,h=z['t'],z['state']
    ends=np.array([int(x['steps']) for x in r])
    ok=np.array([x['success']=='True' for x in r])
    np.testing.assert_allclose(t[ends],[float(x['seconds']) for x in r],atol=1.e-6)
    np.testing.assert_array_equal([int(x['env_id']) for x in r],ids)
    np.testing.assert_allclose(z['belt'],[float(x['belt_vy_mps']) for x in r],atol=1.e-6)
    g=np.load(HERE.parents[2]/'DQ_high-level/data/asset/d1_shapes/inputs_v1.npz')
    grasp=np.stack([g['grasp/'+x][:30,:3,3] for x in ASSETS])
    np.testing.assert_allclose(z['grasps'],grasp[ids%26],atol=1.e-6)
    start=np.concatenate((h[0],z['v'],z['q'],z['height'][:,None],z['belt'][:,None],z['grasps'].reshape(len(r),-1)),1)
    times=np.arange(len(t))[:,None]
    live=(times<=ends)&(times>0)
    distance=np.linalg.norm(h[:,:,:3]-h[:,:,3:6],axis=2)
    z0=z['height']+np.array([ASSETS[o]['height'] for o in obj],np.float32)
    up=(h[:,:,5]>=z0+np.float32(.2)) & live
    geo=up & (distance<.2)
    closing=h[:,:,35]<0
    aperture=h[:,:,38]-h[:,:,39]
    official=geo & closing
    measured=first(t,official)
    np.testing.assert_allclose(measured,[float(x['first_lift_s'] or 'nan') for x in r],atol=1.e-6)
    allowed=official & ~((times==ends) & np.array([x["hard_failure"]=="True" for x in r]))
    complete=first(t,allowed,10)
    assert (np.isfinite(complete)==ok).all()
    nearby=first(t,(distance<.2)&live)
    physical=first(t,geo)
    onset=geo.argmax(0)
    # Record-based lifting, replayed on the same states. Highest is reset when negative.
    rise=h[:,:,5]-z["height"]-np.array([ASSETS[o]["height"] for o in obj],np.float32)
    high=-np.ones(len(r),np.float32)
    extra_reward=np.zeros(len(r))
    cap_reward=np.zeros(len(r))
    for k in range(1,len(t)):
        prev=np.where(high<0,rise[k],high)
        high=np.maximum(prev,rise[k])
        gain=.8*np.tanh(10*(high-prev))
        capped=.8*np.tanh(10*(np.minimum(.20,high)-np.minimum(.20,prev)))
        extra_reward+=gain*(geo[k]&~closing[k])
        cap_reward+=(gain-capped)*(live[k]&~official[k])
    eligible=live & ~((times==ends) & np.array([x["hard_failure"]=="True" for x in r]))
    stable=first(t,geo&eligible,10)
    opened=first(t,geo&eligible&~closing,10)
    extra=dict(extra_lifting_above20_open_near=extra_reward,cap20_lifting_saved=cap_reward,
               first_near_s=nearby,first_high_near_s=physical,high_near10_s=stable,open_high_near10_s=opened,
               high_near10_tight_s=first(t,geo&eligible&(distance<.15),10),
               open_high_near10_full_s=first(t,geo&eligible&(h[:,:,35]>.9),10),
               first_high_near_command=np.where(geo.any(0),h[onset,ids,35],np.nan),
               first_high_near_aperture=np.where(geo.any(0),aperture[onset,ids],np.nan),
               max_rise_near_m=np.max(np.where((distance<.2)&live,h[:,:,5]-z0,-np.inf),axis=0),
               initial_sha256=[hashlib.sha256(line.tobytes()).hexdigest() for line in start])
    for j,row in enumerate(r):
        for k,v in extra.items():
            x=v[j]
            row[k]=x if isinstance(x,str) or np.isfinite(x) else ''
    with gzip.open(OUT/(name+'.csv.gz'),'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=r[0])
        w.writeheader()
        w.writerows(r)
    meta=json.loads((folder/'summary.json').read_text())
    issues=[]
    text=(folder.parent/(folder.name+'.log')).read_text()
    for line in text.splitlines():
        if '[PhysX] Level02 env_step=' in line:
            step=int(re.search('env_step=([0-9]+)',line)[1])-meta['checkpoint_step']
            for i in json.loads(re.search('env=(\\[.*?\\])',line)[1]):
                issues.append([i,step,int(ends[i])])
    if (folder/'crossings.npy').exists():
        a=np.load(folder/'crossings.npy')
        sel=(np.arange(4,37)[:,None]<=ends)&(t[4:37,None]<np.where(np.isfinite(physical),physical,np.inf))
        np.savez_compressed(OUT/(name+'_cross.npz'),a=a,sel=sel)
    print(name, 'success',sum(ok),'geo',np.isfinite(physical).sum(),'geo10',np.isfinite(stable).sum(),
          'open10',np.isfinite(opened).sum(),'open10 failed',sum(np.isfinite(opened)&~ok),
          'init',hashlib.sha256(start.tobytes()).hexdigest()[:8],'phys issues',len(issues),sum(x<=e for _,x,e in issues))
    print('firsts',*[round(np.nanmedian(x),2) for x in [nearby,physical,measured,stable,complete]])
    np.savez_compressed(OUT/(name+'_check.npz'),t=t,ends=ends,seed=meta['settings']['seed'],physx=issues)
    if name in ('T30000','I30000'):
        # All 26x60 episodes, retain only signals required for the plot.
        np.savez_compressed(OUT/(name+'_signals.npz'),t=t,d=distance,dz=h[:,:,5]-z0,cmd=h[:,:,35],width=aperture,ends=ends)
    for nm in ['plate_holder','bowl','clear_box']:
        mask=np.array(obj)==nm
        print(nm, *[sum(np.isfinite(x[mask])) for x in [physical,stable,opened,measured,complete]],round(np.nanmedian(physical[mask]),2))

if __name__=='__main__':
    for f in sorted(Path(sys.argv[1]).glob('**/episodes.csv')):
        folder=f.parent
        name=('repeat_' if folder.parent.name=='repeat' else '')+folder.name
        extract(folder,name)
