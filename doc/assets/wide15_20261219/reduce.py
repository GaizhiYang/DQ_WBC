"""Reduce a temporary Wide replay folder; keep compact measurements beside this script."""
from pathlib import Path
import sys,numpy as np,csv,hashlib
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'shapes26_hard_20261219'
sys.path.insert(0,str(OLD))
import extract as ex

def line(x):
    return float(x) if x else float('nan')
def reduce(folder):
    case=folder.name
    rows=sorted(ex.read(folder/'episodes.csv'),key=lambda r:int(r['env_id']))
    n=len(rows)
    ids=np.arange(n)
    z=np.load(folder/'traces.npz')
    raw=np.load(folder/'decisions.npz')
    h,t,low=z['h'],z['ticks']*z['dt'],z['lo']
    assert raw['mode'].shape==(len(h)-1,n)
    assert not np.any(raw['mode'][0])
    assert np.array_equal(z['names'][ids%len(z['names'])],[r['object'] for r in rows])
    np.testing.assert_allclose(low[z['ticks'][1:]-1,:,:3],h[1:,:,:3],atol=1.e-5)
    end=np.array([int(x['steps']) for x in rows])
    times=np.array([line(x['closure_s']) for x in rows])
    pre=np.array([np.argmin(abs(t-v))-1 if np.isfinite(v) else 0 for v in times])
    has=np.isfinite(times)
    np.testing.assert_allclose(t[pre[has]+1],times[has],atol=1.e-5)
    np.testing.assert_allclose(t[end],[float(x['seconds']) for x in rows],atol=1.e-5)
    ref=ex.read(OLD/'episodes'/('front.csv.gz' if case=='front' else 'random.csv.gz'))
    init=np.column_stack((h[0,:,:29],z['q'],z['belt'],z['height']))
    assert all(r['init_hash']==hashlib.sha256(x.tobytes()).hexdigest() for r,x in zip(ref,init))
    assert all(int(x['env_id'])==i and x['object']==rows[i]['object'] for i,x in enumerate(ref))
    valid=(np.arange(len(t))[:,None]<=end)&(np.arange(len(t))[:,None]>0)
    near=(np.linalg.norm(h[:,:,:3]-h[:,:,3:6],axis=2)<.2)&valid
    v=h[pre,ids]
    rot=ex.mat(v[:,6:10])
    axis=ex.mat(v[:,40:44])[:,:,1]
    delta=v[:,:3]-v[:,3:6]
    rel=np.einsum('nji,nj->ni',rot,delta)
    candidate=z['g'][ids%len(z['names']),:,:3,3]
    finger=ex.yaw(axis,np.sign(z['belt']))
    cross=np.degrees(np.arcsin(np.clip(abs((axis*rot[:,:,0]).sum(1)),0,1)))
    tilt=np.degrees(np.arccos(np.clip((rot[:,:,2]*ex.mat(h[0,:,6:10])[:,:,2]).sum(1),-1,1)))
    k=pre+3
    jaw=h[np.minimum(k,end),ids,38]-h[np.minimum(k,end),ids,39]
    mode=raw['mode']
    locked=(mode>0)&(mode<31)&(np.arange(len(mode))[:,None]<=pre)&has
    first=locked.argmax(0)
    lt=t[pre]-t[first]
    data=dict(pre_finger_deg=finger,pre_cross_err_deg=cross,pre_tilt_deg=tilt,
           pre_candidate_cm=np.linalg.norm(candidate-rel[:,None],axis=2).min(1)*100,
           pre_hand_height_cm=(v[:,2]-z['height'])*100,pre_d_cm=np.linalg.norm(delta,axis=1)*100,
           pre_dz_cm=delta[:,2]*100,pre_xy_cm=np.linalg.norm(delta[:,:2],axis=1)*100,
           post_jaw_mm=np.where(k<=end,jaw*1000,np.nan),lock_s=np.where(locked.any(0),lt,np.nan),
           **{key:raw[key][pre,ids] for key in raw.files})
    data.update(pre_finger_force=(((np.arange(len(low))[:,None]+1<=z['ticks'][pre])&
              (np.arange(len(low))[:,None]+1>=z['ticks'][near.argmax(0)])&
              (low[:,:,15:17].max(2)>1.)&near.any(0)).any(0)).astype(int))
    out=[]
    for i,x in enumerate(rows):
        r=ref[i]
        y={k:r[k] for k in ('env_id','object','init_hash','belt','height','relative_deg','group')}
        y.update(close=int(has[i]),lifted=int(x['ever_lifted']=='True'),ok=int(x['success']=='True'),
            outcome=x['outcome'],min_cm=round(100*line(x['min_ee_object_distance_m']),3),
            locked=int(locked[:,i].any()),closure_s=x['closure_s'],rel_speed=x['closure_rel_speed_mps'])
        y.update({key:round(float(a[i]),5) if has[i] and np.isfinite(a[i]) else '' for key,a in data.items()})
        out.append(y)
    ex.save(HERE/(case+'.csv.gz'),out)
    if case in ('w15','current'):
        # Before the first transition to the lift head, within scored episodes.
        active=(np.arange(len(mode))[:,None]<end)&(np.cumsum(mode==31,axis=0)==0)
        dist=np.linalg.norm(h[:-1,:,:3]-h[:-1,:,3:6],axis=-1)
        per_range=[]
        for lo,hi in [(0,.1),(.1,.2),(.2,.3),(.3,.6),(.6,1),(1,np.inf)]:
            mask=active&(dist>=lo)&(dist<hi)
            hz=raw['h'][mask]
            counts={f'horizon_{v:.1f}':int((hz==v).sum()) for v in (0.,.3,.6,.9)}
            assert sum(counts.values())==len(hz)
            per_range.append(dict(min_m=lo,max_m=hi,steps=len(hz),**counts))
        ex.save(HERE/(case+'_time.csv'),per_range)
    print(case,n,sum(x['ok'] for x in out),'physics failures',sum(x['outcome']=='physics_failed' for x in out))

if __name__=='__main__':
    for item in sys.argv[1:]: reduce(Path(item))

