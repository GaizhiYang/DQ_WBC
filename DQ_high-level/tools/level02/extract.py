"""Reduce new or archived high-level traces. Use the evaluator's own success labels."""
import csv,gzip,hashlib,json,sys,re
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

H=Path(__file__).resolve().parent
OLD=H.parent/'level02_shapes26_20261219'
G=H/'episodes'
G.mkdir(exist_ok=True)
def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:
        return list(csv.DictReader(f))
def save(p,rows):
    with (gzip.open(p,'wt',newline='') if str(p).endswith('.gz') else open(p,'w',newline='')) as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
def mat(q):
    return R.from_quat(q).as_matrix()
def yaw(e,sign):
    return (np.rad2deg(np.arctan2(e[:,1],e[:,0]))*sign+90)%180-90
def val(x):
    if isinstance(x,(float,np.floating)):
        return round(float(x),6) if np.isfinite(x) else ''
    return x
def reduce(folder,archive=False):
    model=folder.name
    raw=sorted(read(folder/'episodes.csv'),key=lambda r:int(r['env_id']))
    n=len(raw)
    ids=np.arange(n)
    obj=np.array([r['object'] for r in raw])
    names=list(dict.fromkeys(obj))
    idx=ids%len(names)
    assert np.array_equal(obj,np.array(names)[idx])
    end=np.array([int(r['steps']) for r in raw])
    closure=np.array([float(r['closure_s'] or 'nan') for r in raw])
    ok=np.array([int(r['success']=='True') for r in raw])
    if archive:
        z=np.load(folder/'trace.npz')
        h,t,zbase,gr=z['state'],z['t'],z['height'],z['grasps']
    else:
        z=np.load(folder/'traces.npz')
        h,low,zbase=z['h'],z['lo'],z['height']
        ticks=z['ticks']
        t=ticks*z['dt']
        gr=z['g'][idx,:,:3,3]
        np.testing.assert_allclose(low[ticks[1:]-1,:,:3],h[1:,:,:3],atol=1.e-5)
        if model!='random':
            design=z['design']
            np.testing.assert_allclose(zbase,design[:,1],atol=1.e-5)
            np.testing.assert_allclose(z['belt'],design[:,2],atol=1.e-5)
            initial=mat(h[0,:,6:10])@mat(z['baseq']).transpose(0,2,1)
            rot=np.degrees(np.arctan2(initial[:,1,0],initial[:,0,0]))
            assert np.max(abs((rot-design[:,0]+180)%360-180))<.01
            root=mat(h[0,:,19:23])
            np.testing.assert_allclose(np.rad2deg(np.arctan2(root[:,1,0],root[:,0,0])),design[:,3],atol=.01)
        log=(folder.parent/(model+'.log')).read_text()
        phys=[]
        for line in log.splitlines():
            if '[PhysX] Level02 env_step=' in line:
                k=int(re.search(r'env_step=(\d+)',line)[1])-30000
                for j in json.loads(re.search(r'env=(\[.*?\])',line)[1]): phys.append((j,k,int(end[j])))
        print(model,'scored physical warnings',sum(k<=en for j,k,en in phys),'all',len(phys))
        assert sum(k<=en for j,k,en in phys)==sum(r['outcome']=='physics_failed' for r in raw)
    pre=np.array([int(np.argmin(abs(t-v))) if np.isfinite(v) else 1 for v in closure])-1
    has=np.isfinite(closure)
    np.testing.assert_allclose(t[pre[has]+1],closure[has],atol=1.e-5)
    np.testing.assert_allclose(t[end],[float(x['seconds']) for x in raw],atol=1.e-5)
    valid=(np.arange(len(t))[:,None]<=end)&(np.arange(len(t))[:,None]>0)
    near=(np.linalg.norm(h[:,:,:3]-h[:,:,3:6],axis=2)<.2)&valid
    first=near.argmax(0)
    belt=z['belt']
    sign=np.sign(belt)
    origin=mat(h[0,:,6:10])
    e=origin[:,:,0]
    angle=yaw(e,sign)
    group=np.where(abs(e[:,0]*e[:,1])<1.e-4,'axis',np.where(belt*e[:,0]*e[:,1]>0,'A','B'))
    init=np.column_stack((h[0,:,:29],z['q'],belt,zbase))
    cols=dict(model=[model]*n,env_id=ids,object=obj,ok=ok,outcome=[x['outcome'] for x in raw],
        lifted=[int(x['ever_lifted']=='True') for x in raw],close=has.astype(int),end_s=t[end],belt=belt,height=zbase,
        initial_heading=yaw(mat(h[0,:,19:23])[:,:,0],np.ones(n)),relative_deg=angle,group=group,
        init_hash=[hashlib.sha256(x.tobytes()).hexdigest() for x in init],
        first_near_s=np.where(near.any(0),t[first],np.nan),close_step_end_s=closure)
    if not archive:
        cols.update(yaw_set=z['design'][:,0],heading_set=z['design'][:,3])
    for label,k in [('near',first),('early',np.maximum(0,pre-2)),('pre',pre),('endclose',pre+1)]:
        v=h[k,ids]
        rotation=mat(v[:,6:10])
        diff=v[:,:3]-v[:,3:6]
        local=np.einsum('nji,nj->ni',rotation,diff)
        getangle=np.rad2deg(np.arccos(np.clip(np.sum(rotation[:,2]*origin[:,2],axis=1),-1,1)))
        values=dict(tilt_deg=getangle,hand_height_cm=(v[:,2]-zbase)*100,
            dz_cm=diff[:,2]*100,d_cm=np.linalg.norm(diff,axis=1)*100,obj_x_cm=v[:,3]*100,
            candidate_cm=np.linalg.norm(gr-local[:,None],axis=-1).min(1)*100,base_deg=yaw(mat(v[:,19:23])[:,:,0],sign))
        if not archive:
            f=mat(v[:,40:44])[:,:,1]
            values.update(finger_deg=yaw(f,sign),cross_err_deg=np.degrees(np.arcsin(np.clip(abs((f*rotation[:,:,0]).sum(1)),0,1))),
                         jaw_cm=100*(v[:,38]-v[:,39]))
            if h.shape[2]>=50: values['joint6_deg']=np.rad2deg(v[:,49])
        for key,sample in values.items():
            cols[label+'_'+key]=np.where(near.any(0) if label=='near' else has,sample,np.nan)
    post=pre+3
    post_safe=np.minimum(post,end)
    cols['post_jaw_mm']=np.where(has&(post<=end),1000*(h[post_safe,ids,38]-h[post_safe,ids,39]),np.nan)
    cols['post_elapsed_s']=np.where(has&(post<=end),t[post_safe]-closure,np.nan)
    if not archive:
        # Inspect only the interval up to the last completed low-level tick before the policy close step.
        tau=np.arange(1,len(low)+1)[:,None]
        gate=(tau<=ticks[pre]) & (tau>=ticks[first]) & (tau>0) & has & near.any(0)
        any_force=(low[:,:,15:17].max(2)>1.)&gate
        first_f=any_force.argmax(0)
        at_touch=low[first_f,ids]
        tilt_touch=np.degrees(np.arccos(np.clip((mat(at_touch[:,10:14])[:,2]*origin[:,2]).sum(1),-1,1)))
        cols['pre_finger_force']=any_force.any(0).astype(int)
        cols['touch_tilt_deg']=np.where(any_force.any(0),tilt_touch,np.nan)
        cols['touch_lead_s']=np.where(any_force.any(0),(ticks[pre]-first_f-1)*z['dt'],np.nan)
    if not archive and model=='random':
        old=read(OLD/'eval/T30000.csv.gz')
        assert np.array_equal(ok,[int(x['success']=='True') for x in old])
    if archive:
        old=read(OLD/'eval'/(model+'.csv.gz'))
        assert np.array_equal(ok,[int(x['success']=='True') for x in old])
    rows=[{k:val(arr[j]) for k,arr in cols.items()} for j in ids]
    save(G/(model+'.csv.gz'),rows)
    print(model,len(rows),sum(ok))
if __name__=='__main__':
    for folder in sys.argv[1:]:
        f=Path(folder)
        reduce(f,archive=(f/'trace.npz').exists())
