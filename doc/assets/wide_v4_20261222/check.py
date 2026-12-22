from pathlib import Path
import numpy as np,pandas as pd,sys
p=Path(__file__).resolve().parent
w=Path(sys.argv[1])
a=pd.read_csv(p/'W.csv.gz');e=pd.read_csv(p/'A.csv.gz')
r=pd.read_csv(p/'W_repeat.csv.gz')
eq=np.array_equal
assert a.drop(columns='model').equals(r.drop(columns='model'))
with np.load(w/'W/trace.npz') as z,np.load(w/'W_repeat/trace.npz') as y:
 for key in z.files:assert eq(z[key],y[key])
 b=z['mode'];n=z['next'];u=z['u'];t=z['dt'];live=np.arange(len(b))[:,None]<a.steps.to_numpy()
 assert np.all(np.isfinite(u[live]))
 assert eq((live&((b!=31)&(n==31))).any(0),a.post.values)
 first=((b!=31)&(n==31)&live).argmax(0)
 for k in ['A','N','T','P','D','R']:
  with np.load(w/k/'trace.npz') as q:
   m=min(len(t),len(q['dt']));assert eq(t[:m],q['dt'][:m])
   for key in ['cube','tcp','base','gap','fingers']:assert eq(z[key][0],q[key][0])
   assert eq(z['names'],q['names'])
 top=a.actual_enter<=30;target=a.target_enter<=30
 bodies={'all':a.object.unique(),'bottle':['blue_moon','bleach_cleanser','magic_clean'],'box':['sugar_box','lipton_tea','pudding_box','toothpaste_1'],'book':['book_holder_3'],'poker':['poker_1'],'drill':['power_drill']}
 stats=[]
 for k,objs in bodies.items():
  ok=a.object.isin(objs);ev=ok&a.post
  j=np.where(ev)[0];i=first[j]
  mv=(np.abs(u[i,j,3:6]).max(1)>.999)
  stats.append(dict(group=k,n=sum(ok),enter=sum(ev),candidate_top=sum(ev&(a.candidate_enter<=30)),target_top=sum(ev&target),actual_top=sum(ev&top),unmatched=sum(ev&(top!=target)),oblique_target_top_actual=sum(ev&top&~target),top_target_oblique_actual=sum(ev&~top&target),axis_error_deg=a[ev].axis_error_enter.median(),rot_full=mv.sum(),free_s=a[ok].free_near_s.sum(),locked_s=a[ok].locked_near_s.sum(),post_s=a[ok].post_near_s.sum()))
 print(pd.DataFrame(stats).round(2).to_string(index=False))
 pd.DataFrame(stats).to_csv(p/'phase.csv',index=False,float_format='%.6g')
 print('near episodes and seconds',sum(a.near_s>0),sum(e.near_s>0),a.j5_s.sum(),a.near_s.sum())
print('raw repeat and scenario checks passed')
# Align each trajectory at the first command that switches to POST. Use pre-action observations.
from scipy.spatial.transform import Rotation
with np.load(w/'W/trace.npz') as z:
 q=z['tcp'][:,:,3:7];tg=z['target'][:,:,:,2];axis=Rotation.from_quat(q.reshape(-1,4)).as_matrix()[:,:,2].reshape(*q.shape[:2],3)
 angle=lambda x,y:np.rad2deg(np.arccos(np.clip((x*y).sum(-1),-1,1)))
 down=lambda x:np.rad2deg(np.arccos(np.clip(-x[...,2],-1,1)))
 rows=[]
 for k,objs in bodies.items():
  j=np.where(a.object.isin(objs)&a.post)[0]
  for earlier in range(10,-1,-1):
   ids=j[first[j]>earlier]
   i=first[ids]-earlier
   target=tg[i,ids];prev=tg[i-1,ids];actual=axis[i,ids]
   rows.append(dict(group=k,step=-earlier,n=len(i),moving_deg=np.median(angle(target,prev)),target_down=np.median(down(target)),actual_down=np.median(down(actual)),prev_error=np.median(angle(prev,actual)),target_error=np.median(angle(target,actual)),rot_sat=np.mean(abs(u[i,ids,3:6]).max(1)>.999)))
 curves=pd.DataFrame(rows)
 curves.to_csv(p/'turn.csv',index=False,float_format='%.6g')
 print(curves[curves.step.isin([-8,-3,0])].round(2).to_string(index=False))
 # Use successive target orientations expressed in the arm base. The step cap is per axis.
 tg_full=z['target']
 base_R=Rotation.from_quat(z['base'][:,:,3:7].reshape(-1,4)).as_matrix().reshape(*q.shape[:2],3,3)
 local=np.swapaxes(base_R,2,3)@tg_full
 rows=[]
 for k,objs in bodies.items():
  ids=np.where(a.object.isin(objs)&a.post)[0]
  for earlier in range(10,-1,-1):
   i=first[ids]-earlier
   assert i.min()>=1
   v=Rotation.from_matrix(local[i,ids]@np.swapaxes(local[i-1,ids],1,2)).as_rotvec()
   r=np.max(np.abs(v),axis=1)
   rows.append(dict(group=k,step=-earlier,target_turn_axis_deg=np.degrees(np.median(r)),beyond=(r>.06).sum(),exceed_pct=100*(r>.06).mean()))
 curves=curves.merge(pd.DataFrame(rows),on=['group','step'])
 curves.to_csv(p/'turn.csv',index=False,float_format='%.6g')
 print(curves.query("step==0 or (group=='all' and step==-8)")[['group','step','n','target_turn_axis_deg','beyond','exceed_pct']].round(2).to_string(index=False))
