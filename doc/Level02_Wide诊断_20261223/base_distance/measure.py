"""Measure the Level02 feedback policy. Run with DQ_high-level on PYTHONPATH."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
from utils.d1_piper_ik import PiperIK

path=Path(sys.argv[1])
out=Path(__file__).resolve().parent
z=dict(np.load(path/'distance.npz'))
e=pd.read_csv(path/'episodes.csv').sort_values('env_id').reset_index(drop=True)
assert len(e)==1800 and np.all(e.object.value_counts()==40)
steps=np.arange(len(z['dt']))[:,None]
live=steps<e.steps.to_numpy()
j=np.arange(len(e))
success=e.success.to_numpy()
def xy(d):
    return np.linalg.norm(d[...,:2],axis=-1)
def pct(label,x):
    print(label,len(x), np.round(np.percentile(x,[0,5,50,95,100]),3))
def xyzrot(q):
    return Rotation.from_quat(q)
def base(root):
    return root[:,:3]+xyzrot(root[:,3:7]).apply([.2,0,.09])
hit=z['collision'] & live
close=(z['next_mode']==31)&(z['pre_mode']!=31)&live
assert hit.any(0).all()
has_close=close.any(0)
w=hit.argmax(0)
i=close.argmax(0)
assert (i[has_close]>0).all()
# First wheel contact uses the physics tick, rather than the nearest action boundary.
first=z["first"]
arm=base(first[:,:7])
obj=first[:,7:10]
assert (arm[:,0]<0).all()
impact=xy(obj-arm)
pct('first wheel XY cm',impact*100)
pct('first wheel X cm',(obj-arm)[:,0]*100)
pct('first wheel Y cm',np.abs(obj-arm)[:,1]*100)
pct('first wheel arm to near edge cm',(-arm[:,0]-.25)*100)
pct('first wheel object X cm',obj[:,0]*100)
pct('first wheel chassis root XY cm',xy(first[:,:3]-obj)*100)
print('before close',sum((w<i)&has_close),sum(has_close),'chassis term',sum(e.chassis_collision))
dist=xy(z['obj'][...,:3]-z['arm'])
reward=.01*(1-np.tanh(10*np.abs(dist-.35)))
np.testing.assert_allclose(reward.mean(1),z['base_reward'],atol=2e-8)
pre=(steps<i)&has_close&live
post=(steps>=i)&has_close&live
pct('before close XY cm',100*dist[pre])
print('steps before close, d<40cm',pre.sum(),(dist[pre]<.4).sum())
print('post share including close step',reward[post].sum()/reward[live&has_close].sum())
print('mean total, before wheel, before close',reward[live].sum()/len(e),reward[live&(steps<w)].sum()/len(e),reward[pre].sum()/sum(has_close))
print('positive drive before close while touching',sum(z['vx'][hit&pre]>0), (hit&pre).sum())
pct('normalized drive',z['action'][...,7][hit&pre])
pct('first impact to close command, seconds',(z['dt'].cumsum()[i[has_close]-1]-z['dt'].cumsum()[w[has_close]]))
force=z['finger_force']
blocked=(z['grip'][...,0]-z['grip'][...,1]-z['requested'])>.002
touch=live&(force.prod(-1)<0)&(np.abs(force).min(-1)>.5)&blocked&(steps>=i)&has_close
ik=PiperIK(dtype=torch.float64)
def tensor(v):
    return torch.as_tensor(v,dtype=torch.float64)
def analyze(tag,t,m):
    rows=np.where(m)[0]
    s=t[m],rows
    root=z['root'][s]
    a=z['arm'][s]
    np.testing.assert_allclose(a,base(root),atol=5e-6)
    tcp=z['tcp'][s]
    obj=z['obj'][s][:,:3]
    rot=xyzrot(root[:,3:7]).inv()
    r=tensor((rot*xyzrot(tcp[:,3:7])).as_matrix())
    xyz=rot.apply(tcp[:,:3]-a)
    ref=tensor(z['q'][s])
    pct(tag+' arm to obj cm',100*xy(obj-a))
    pct(tag+' arm to tcp cm',100*xy(tcp[:,:3]-a))
    pct(tag+' arm to tcp height local cm',100*xyz[:,2])
    pct(tag+' arm to obj X cm',100*(obj-a)[:,0])
    pct(tag+' arm to obj Y cm',100*np.abs(obj-a)[:,1])
    pct(tag+' tcp 3D cm',100*np.linalg.norm(xyz,axis=-1))
    if tag=='preclose_all': return []
    assert (root[:,0]<0).all()
    ans=[]
    def trial(kind,cm,back):
        # The robot approaches the fixed wall from negative world X. Keep
        # the original TCP, base rotation, Y and height in the world frame.
        shift=np.zeros_like(xyz)
        shift[:,0]=back
        target=tensor(xyz+rot.apply(shift))
        q,valid=ik.branches(target,r,ref)
        within=((target>=tensor([0,-.7,-.6]))&(target<=tensor([.7,.7,.8]))).all(-1)
        valid=valid & within[:,None]
        margin=torch.rad2deg(torch.minimum(q-ik.lower,ik.upper-q).amin(-1))
        n=[int((valid&(margin>=tol)).any(1).sum()) for tol in (0,5,10)]
        ans.append([tag,len(rows),kind,cm,np.median(shift[:,0])*100,*n])
    for cm in (0,2,3,5,8,10,15):
        trial('retreat',cm,cm/100)
    for cm in (0,2,3,5):
        # Use X at first impact as a reference, not a wheel-clearance guarantee.
        trial('before_impact_X',cm,np.maximum(0.,a[:,0]-arm[rows,0]+cm/100))
    for cm in (50,52,53,55,58,60):
        trial('belt_center_X',cm,np.maximum(0.,a[:,0]+cm/100))
    return ans
analyze('preclose_all',i-1,has_close)
rows=analyze('preclose_success',i-1,has_close&success)
rows+=analyze('contact_success',touch.argmax(0),touch.any(0)&success)
ikout=pd.DataFrame(rows,columns=['event','n','variant','cm','median_retreat_cm','solvable','margin5','margin10'])
print(ikout.to_string(index=False))
ikout.to_csv(out/'reach.csv',index=False,float_format='%.5g')
result=e[['env_id','object','success','chassis_collision']].copy()
result['first_wheel_step']=w
result['wheel_X_cm']=100*(obj-arm)[:,0]
result['wheel_XY_cm']=100*impact
result['wheel_arm_to_edge_cm']=100*(-arm[:,0]-.25)
result['close_step']=np.where(has_close,i,-1)
result['close_XY_cm']=np.where(has_close,100*dist[i-1,j],np.nan)
result['close_TCP_cm']=np.where(has_close,100*xy(z['tcp'][i-1,j,:3]-z['arm'][i-1,j]),np.nan)
result['base_reward_before_hit']=(reward*(steps<w)).sum(0)
result['base_reward_before_close']=np.where(has_close,(reward*pre).sum(0),np.nan)
result['base_reward_total']=(reward*live).sum(0)
result.to_csv(out/'distance.csv.gz',index=False,float_format='%.7g')
