"""Find approximate contact poses from the evaluated first approaches, for training-label feasibility."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

folder = Path(os.environ['OUT'])
table = pd.read_csv(folder/'pairs.csv')
out = table[['env_id','object','slot','grasp','horizon']].copy()


def tilt(r):
    return np.rad2deg(np.arccos(np.clip(-r[...,2,2],-1.,1.)))


def analyze(tag):
    with np.load(folder/tag/'traces.npz') as tr:
        g, t, high, low, dt = [tr[k] for k in ['g','ticks','h','lo','dt']]
    with np.load(folder/tag/'turn.npz') as tr:
        mode, choice, start, target, nominal, a = [tr[k] for k in ['mode','choice','start','target','nominal','a']]
    d = pd.read_csv(folder/tag/'episodes.csv').sort_values('env_id').reset_index(drop=True)
    # Begin at the action triggering POST; only accept transitions observed before episode end.
    live_next = np.arange(len(mode)-1)[:,None]+1 < d.steps.to_numpy()
    trigger = (mode[:-1]!=31) & (mode[1:]==31) & live_next
    close = trigger.argmax(0)
    lock = start.argmax(0)
    take = trigger.any(0) & (lock<close) & table[tag+'_paired'].to_numpy()
    j = np.flatnonzero(take)
    i,l = close[j],lock[j]
    window = (np.arange(len(mode))[:,None] >= l) & (np.arange(len(mode))[:,None] <= i)
    assert ((choice[:,j]%30 == choice[l,j]%30) | ~window).all()
    before = R.from_quat(high[i,j,19:23]).as_matrix()
    actual = R.from_quat(high[i,j,40:44]).as_matrix()
    r0 = nominal[i-1,j].transpose(0,2,1) @ target[i-1,j]
    r1 = nominal[i,j].transpose(0,2,1) @ target[i,j]
    jump = np.rad2deg(R.from_matrix(r0.transpose(0,2,1) @ r1).magnitude())
    delayed = (tilt(before @ target[i,j])>30) & (tilt(actual)<=30)
    print(tag, 'POST observable',len(j),'median steps',np.median(i-l),'median s',np.median((t[i]-t[l])*dt),
          'last target jump',round(np.median(jump),2),'saturated',(np.abs(a[i,j,3:6]).max(1)>.99999).sum(),
          'oblique target/top TCP',delayed.sum(),'of these success',d.success.iloc[j[delayed]].sum())
    out.loc[j,tag+'_trigger']=i
    out.loc[j,tag+'_jump_deg']=jump
    out.loc[j,tag+'_goal_deg']=tilt(before @ target[i,j])
    out.loc[j,tag+'_tcp_deg']=tilt(actual)
    out.loc[j,tag+'_success']=d.success.to_numpy()[j]
    # This contact proxy can fire on table contact. Never label a success by force alone.
    both = ((low[:,:,15:17].min(2)>1.) & (low[:,:,17]<0) &
            (np.linalg.norm(low[:,:,:3]-low[:,:,7:10],axis=2)<.12))
    tick = np.arange(len(low)-1)[:,None]
    first_end = np.where(mode[1:]!=31,np.arange(1,len(mode))[:,None],len(mode))
    post_end = np.where(np.arange(1,len(mode))[:,None]>close,first_end,len(mode)).min(0)
    end = np.minimum(t[np.minimum(post_end,d.steps.to_numpy())], t[close]+int(round(.5/float(dt))))
    valid = both[:-1] & both[1:] & (tick>=t[close]) & (tick+1<end) & take
    k = valid.argmax(0)[j]
    keep = valid.any(0)[j]
    e = j[keep]
    f = low[k[keep],e]
    grasp = g[e%len(g), choice[l[keep],e]%30]
    obj_inv = R.from_quat(f[:,10:14]).inv()
    tcp_obj = obj_inv.apply(f[:,:3]-f[:,7:10])
    pos_mm = np.linalg.norm(tcp_obj-grasp[:,:3,3],axis=1)*1000
    relative = R.from_matrix(grasp[:,:3,:3]).inv()*obj_inv*R.from_quat(f[:,3:7])
    turn = R.from_quat(relative.as_quat()*[0.,1.,0.,1.]).as_rotvec()[:,1]
    angle = np.degrees(relative.magnitude())
    fits = (angle<=60) & (pos_mm<=60)
    success = d.success.to_numpy()[e]
    # Do not credit a first-contact pose for a later successful retry.
    direct = success & (post_end[e] >= d.steps.to_numpy()[e])
    valid_label = fits & direct
    delta_p = (grasp[:,:3,:3].transpose(0,2,1) @ (tcp_obj - grasp[:,:3,3])[:,:,None])[:,:,0]
    pose = np.column_stack((delta_p, relative.as_rotvec()))
    for k, name in enumerate(['x_m', 'y_m', 'z_m', 'rx_rad', 'ry_rad', 'rz_rad']):
        out.loc[e,tag+'_'+name] = pose[:,k]
    out.loc[e,tag+'_usable'] = valid_label
    print('first attempt reached success with a representable pose', int(valid_label.sum()))
    print(' force proxy, success/failure',success.sum(),(~success).sum(),'within pose limits, success/failure',
          (success & fits).sum(),(~success & fits).sum())
    out.loc[e,tag+'_pos_mm']=pos_mm
    out.loc[e,tag+'_rot_deg']=angle
    out.loc[e,tag+'_turn_deg']=np.rad2deg(turn)
    out.loc[e,tag+'_fits']=fits


for variant in ['0','-15','15']:
    analyze(variant)
use = np.stack([out[v+'_usable'].eq(True) for v in ['0','-15','15']],1)
turns = out[[v+'_turn_deg' for v in ['0','-15','15']]].to_numpy()
span = np.where(use,turns,-1000).max(1) - np.where(use,turns,1000).min(1)
print('usable labels/scenes',use.sum(),use.any(1).sum(),'span >10 deg',(span>10).sum(),
      'usable after baseline failure',(use.any(1)&~table['0_success']).sum())
out.to_csv(folder/'contacts.csv',index=False,float_format='%.7f')
