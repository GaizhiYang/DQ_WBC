"""Run from repo root. Input = scratch with paired evaluations, output = per-episode diagnostics."""
import numpy as np, sys, pandas as pd
from pathlib import Path
from scipy.spatial.transform import Rotation
root=Path(sys.argv[1]);out=Path(__file__).resolve().parent
def mat(q):return Rotation.from_quat(q).as_matrix()
def deg(c):return np.degrees(np.arccos(np.clip(c,-1,1)))
def one(key):
 z=dict(np.load(root/key/'trace.npz'))
 e=pd.read_csv(root/key/'episodes.csv').sort_values('env_id').reset_index(drop=True)
 n=len(e);j=np.arange(n);e['model']=key
 assert np.array_equal(e.env_id,j) and (z['names'][j%len(z['names'])]==e.object).all()
 assert (e.groupby('object').size()==n//45).all()
 t=z['dt'].cumsum()
 np.testing.assert_allclose(t[e.steps-1],e.seconds,atol=1e-6)
 ix=np.arange(len(t))[:,None]
 live=ix<e.steps.values
 c=e.closure_found.to_numpy()
 i=np.abs(t[:,None]-e.closure_s.fillna(0).to_numpy()).argmin(0)
 np.testing.assert_allclose(t[i[c]],e.closure_s[c],atol=1e-6)
 assert (z['u'][i[c],j[c],6]<0).all()
 tpos=z['tcp'][:,:,:3];opos=z['cube'][:,:,:3];diff=tpos-opos
 orn=mat(z['tcp'][i,j,3:]); obj=mat(z['cube'][i,j,3:7]);tilt0=mat(z['cube'][0,:,3:7])
 gap=z['gap']
 near=gap.min(-1)<5
 def put(k,v,mask=c):e[k]=np.where(mask,v,np.nan)
 def secs(event):return (event*live*z['dt'][:,None]).sum(0)
 e['near_s']=secs(near)
 for a in range(6): e[f'j{a+1}_s']=secs(gap[:,:,a]<5)
 e['near_fraction']=e.near_s/e.seconds
 e['stable_clear']=e.success & (e.near_s.round(6)<1.)
 e['d0']=np.linalg.norm(diff[0],axis=-1)
 e['initial_z']=opos[0,:,2]
 e['reach30']=(live & (np.linalg.norm(diff,axis=2)<.30)).any(0)
 e['no_lift']=~e.ever_lifted
 e['lost_hold']=e.ever_lifted & ~e.success
 put('near_close',gap[i,j].min(1)<5)
 put('j5_close',gap[i,j,4]<5)
 put('down_deg',deg(-orn[:,2,2]))
 put('top',deg(-orn[:,2,2])<=30)
 put('tip_deg',deg((tilt0[:,2,:]*obj[:,2,:]).sum(1)))
 put('tilted30',e.tip_deg>30)
 put('horizontal_cm',100*np.linalg.norm(diff[i,j,:2],axis=1))
 put('dz_cm',100*diff[i,j,2])
 put('d_cm',100*np.linalg.norm(diff[i,j],axis=1))
 put('close_pre_s',t[i]-z['dt'][i])
 put('wrist_open_mm',1000*np.abs(np.diff(z['fingers'][i,j],axis=1)[:,0]))
 put('jaw_short_deg',deg(np.abs((orn[:,:,1]*np.where((e.object=='sugar_box').values[:,None],obj[:,:,2],obj[:,:,1])).sum(1))),c & e.object.isin(['sugar_box','lipton_tea']))
 e['base_z']=z['base'][0,:,2]
 e['close_before_lift']=e.closure_found & (e.first_lift_s.isna()|(e.closure_s<e.first_lift_s))
 if 'mode' in z:
  assert np.all(z['mode'][0]==0)
  lk=live&(z['mode']==0)&(z['next']>0)&(z['next']<31)
  l=lk.any(0);a=lk.argmax(0)
  enter=live&~z['post']&(z['next']==31);b=enter.argmax(0);p=enter.any(0)
  e['lock']=l;e['post']=p
  e['post_count']=enter.sum(0);e['post_near_s']=secs(near&z['post'])
  e['pre_near_s']=secs(near&~z['post'])
  e['post_s']=secs(z['post'])
  e['free_near_s']=secs(near&(z['mode']==0))
  e['locked_near_s']=secs(near&(z['mode']>0)&~z['post'])
  e['locked_s']=secs((z['mode']>0)&~z['post'])
  put('k_lock',z['choice'][a,j]%30,l)
  put('h_lock',.3*(z['choice'][a,j]//30),l)
  put('lock_s',t[a]-z['dt'][a],l)
  put('tip_lock',deg((tilt0[:,2,:]*mat(z['cube'][a,j,3:7])[:,2,:]).sum(1)),l)
  put('lock_to_enter_s',e.seconds*0+t[b]-z['dt'][b]-e.lock_s,l&p&(a<b))
  for label,k,mask in [('lock',a,l),('enter',b,p)]:
   tg=z['target'][k,j];ca=z['candidate'][k,j]
   actual=mat(z['tcp'][k,j,3:]);raw=z['raw'][k,j]
   put('candidate_'+label,deg(-ca[:,2,2]),mask);put('target_'+label,deg(-tg[:,2,2]),mask)
   put('actual_'+label,deg(-actual[:,2,2]),mask)
   put('swing_'+label,deg((tg[:,:,2]*ca[:,:,2]).sum(1)),mask)
   put('jaw_turn_'+label,deg(np.abs((tg[:,:,1]*ca[:,:,1]).sum(1))),mask)
   put('axis_error_'+label,deg((tg[:,:,2]*actual[:,:,2]).sum(1)),mask)
   put('rot_'+label,60*np.tanh(np.linalg.norm(raw[:,3:6],axis=1))*(key!='P'),mask)
   put('pos_'+label,60*np.tanh(np.linalg.norm(raw[:,:3],axis=1))*(key!='P'),mask)
   put('retreat_'+label,80/(1+np.exp(-raw[:,6])),mask)
   put('h_'+label,.3*(z['choice'][k,j]//30),mask)
  put('same_time_at_close',i==b,c&p);put('tip_enter',deg((tilt0[:,2,:]*mat(z['cube'][b,j,3:7])[:,2,:]).sum(1)),p)
  put('target_turn',deg((z['target'][a,j,:,2]*z['target'][b,j,:,2]).sum(1)),l&p&(a<b))
 if key!='W':
  with np.load(root/'W'/'trace.npz') as ref:
   for k in ('cube','base','tcp','gap','fingers'):
    assert np.array_equal(z[k][0],ref[k][0])
   print(key,k,'initial max diff',np.max(np.abs(z[k][0]-ref[k][0])))
   m=min(len(z['dt']),len(ref['dt'])); assert np.array_equal(z['dt'][:m],ref['dt'][:m]); print(key,'time diff',np.max(abs(z['dt'][:m]-ref['dt'][:m])))
  base=pd.read_csv(root/'W'/'episodes.csv').sort_values('env_id').reset_index(drop=True)
  print(key,'belt diff',np.max(abs(base.belt_vy_mps-e.belt_vy_mps)))
 print(key,'success, lifted, hold-lost, reach 30cm, close, chassis, seconds near/total',e.success.sum(),e.ever_lifted.sum(),e.lost_hold.sum(),e.reach30.sum(),e.closure_found.sum(),e.chassis_collision.sum(),e.near_s.sum(),e.seconds.sum(),e.outcome.value_counts().to_dict())
 e.to_csv(out/(key+'.csv.gz'),index=False,float_format='%.8g')
for key in sys.argv[2:]:one(key)
