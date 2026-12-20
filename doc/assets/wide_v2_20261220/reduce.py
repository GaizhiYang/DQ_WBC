"""Compact paired replay measurements. Inputs come from replay.sh, never training."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
HIGH = HERE.parents[2] / 'DQ_high-level'
BANK = HIGH / 'data/asset/d1_shapes/inputs_v2.npz'
C = np.array([[0,1,0],[-1,0,0],[0,0,1.]])  # Piper correction, TCP Y is the jaw
ARCCOS = lambda x: np.degrees(np.arccos(np.clip(x,-1,1)))
NORM = lambda x: np.linalg.norm(x,axis=-1)
MAT = lambda q: Rotation.from_quat(q).as_matrix()


def reduce(folder):
    name = folder.name
    log = folder.with_suffix('.log').read_text()
    assert 'Saved 1560 episodes:' in log and hashlib.sha256(BANK.read_bytes()).hexdigest() in log
    assert not re.search('out of memory|overflow|buffer too small|illegal memory|CUDA error|lost contacts|dropped contacts|fail to allocate',log,re.I)
    rows = pd.read_csv(folder/'episodes.csv').sort_values('env_id').reset_index(drop=True)
    n = len(rows)
    ids = np.arange(n)
    assert n == 1560 and (rows.env_id == ids).all() and rows.object.value_counts().eq(60).all()
    z = np.load(folder/'traces.npz')
    h,lo,ticks = z['h'],z['lo'],z['ticks']
    t = ticks*z['dt']
    names = z['names']
    idx = ids%len(names)
    assert np.array_equal(rows.object,names[idx])
    with np.load(BANK) as bank:
        np.testing.assert_array_equal(z['g'],np.stack([bank['grasp/'+k] for k in names]))
    np.testing.assert_allclose(lo[ticks[1:]-1,:,:3],h[1:,:,:3],atol=1e-5)
    end = rows.steps.to_numpy()
    ck = json.loads((folder/'summary.json').read_text())['checkpoint_step']
    assert ck == (30000 if name=='aligned30' else 15000)
    failures = set()
    for step,envs in re.findall(r'\[PhysX\] Level02 env_step=(\d+) failed=\d+ env=(\[.*?\])',log):
        failures.update(i for i in json.loads(envs) if int(step)-ck <= end[i])
    assert failures == set(rows.loc[rows.outcome=='physics_failed','env_id'])
    has = rows.closure_found.to_numpy()
    onset = rows.closure_s.to_numpy()
    pre = np.array([abs(t-v).argmin()-1 if np.isfinite(v) else 0 for v in onset])
    np.testing.assert_allclose(t[pre[has]+1],onset[has],atol=1e-5)
    np.testing.assert_allclose(t[end],rows.seconds,atol=1e-5)
    init = np.column_stack((h[0,:,:29],z['q'],z['belt'],z['height']))
    v = h[pre,ids]  # before the action that commands closure
    r0 = MAT(h[0,:,6:10])
    r = MAT(v[:,6:10])
    tcp = MAT(v[:,40:44])
    local = r.transpose(0,2,1)@tcp
    diff = v[:,:3]-v[:,3:6]
    rel = np.einsum('nji,nj->ni',r,diff)
    cand = z['g'][idx]
    jaw = local[:,:,1]
    # Relative to the object's original upright direction, independent of world yaw.
    tilt = ARCCOS((r[:,2]*r0[:,2]).sum(1))
    short_err = np.where(rows.object=='sugar_box',ARCCOS(abs(jaw[:,2])),
                         np.where(rows.object=='lipton_tea',ARCCOS(abs(jaw[:,1])),np.nan))
    # The sugar and tea boxes have their long axis on local X.
    cross_err = np.degrees(np.arcsin(np.clip(abs(jaw[:,0]),0,1)))
    axis = r0[:,:,0]
    yaw = (np.degrees(np.arctan2(axis[:,1],axis[:,0]))*np.sign(z['belt'])+90)%180-90
    near = (NORM(h[:,:,:3]-h[:,:,3:6])<.2)&(np.arange(len(t))[:,None]<=pre)
    first = near.argmax(0)
    hit = ((lo[:,:,15:17].max(2)>1.) & (np.arange(len(lo))[:,None]+1<=ticks[pre])
           & (np.arange(len(lo))[:,None]+1>ticks[first]) & near.any(0))
    k3 = np.minimum(pre+3,end)
    measures = dict(pre_tilt=tilt,pre_cross=cross_err,short_axis_error=short_err,
        pre_height=(v[:,2]-z['height'])*100,pre_d=NORM(diff)*100,pre_xy=NORM(diff[:,:2])*100,
        pre_dz=diff[:,2]*100,pre_lead=diff[:,1]*np.sign(z['belt'])*100,
        local_x=rel[:,0]*100,local_y=rel[:,1]*100,local_z=rel[:,2]*100,
        pre_down=ARCCOS(-tcp[:,2,2]),
        near_cand=NORM(rel[:,None]-cand[:,:,:3,3]).min(1)*100,
        force_before=hit.any(0).astype(int),
        jaw_at_close=(v[:,38]-v[:,39])*1000,
        jaw3=np.where(pre+3<=end,(h[k3,ids,38]-h[k3,ids,39])*1000,np.nan),
        near_to_close=np.where(near.any(0),t[pre]-t[first],np.nan))
    if (folder/'decisions.npz').exists():
        d = dict(np.load(folder/'decisions.npz'))
        mode = d['mode']
        assert mode.shape==(len(h)-1,n) and not mode[0].any()
        mask = np.arange(len(mode))[:,None]<end
        active = mask & (np.cumsum(mode==31,axis=0)==0)
        if name=='current': assert not (d['h'][active]>0).any()
        if name=='fixed03':
            np.testing.assert_allclose(d['h'][active],.3*d['valid'][active],atol=1e-5)
        if name in ('lower','pause'):
            np.testing.assert_allclose(d['distance'][mask], NORM(h[:-1,:,:3]-h[:-1,:,3:6])[mask],atol=5e-4)
            if name=='lower':
                assert np.array_equal(d['changed'],(d['distance']<.2)&(mode!=31))
            else:
                assert (d['actual_z'][mask&(mode==31)&(d['streak']<=2)]<=0).all()
                np.testing.assert_allclose(h[1:,:,31][mask],d['actual_z'][mask],atol=1e-5)
            out_changes = (d['changed'] & mask).sum(axis=0)
            assert out_changes.sum()>0
            print('episodes affected', (out_changes>0).sum(), 'steps affected', out_changes.sum())
        if name=='no_lock': assert not ((mode>0)&(mode<31)).any()
        if name=='nearest': assert np.all((d['ix']==d['nearest'])[mode==0])
        if name in ('no_pos','no_pose'): assert d['dp'].max()<1e-3
        if name in ('no_rot','no_pose'): assert d['dr'].max()<1e-3
        if name=='zero_gap': assert d['gap'].max()<1e-3
        dist = NORM(h[:-1,:,:3]-h[:-1,:,3:6])
        phases = []
        for lower,upper in [(0,.1),(.1,.2),(.2,.3),(.3,.6),(.6,1.),(1.,np.inf)]:
            reg = active&(dist>=lower)&(dist<upper)
            hz = d['h'][reg]
            phases.append(dict(min_m=lower,max_m=upper,n=len(hz),
                **{f'h{u:.1f}':int((hz==u).sum()) for u in (0.,.3,.6,.9)},
                **{key:d[key][reg].mean() for key in ('h','dp','dr','gap','cmd_pos','cmd_rot')},
                nearest_fraction=(d['ix'][reg]==d['nearest'][reg]).mean()))
        if name in ('wide','current'):
            pd.DataFrame(phases).to_csv(HERE/(name+'_ranges.csv'),index=False,float_format='%.6g')
        lock = (mode>0)&(mode<31)&(np.arange(len(mode))[:,None]<=pre)&has
        pick = d['ix'][pre,ids]
        chosen = cand[ids,pick]
        cr = chosen[:,:3,:3]@C
        measures.update(lock_s=np.where(lock.any(0),t[pre]-t[lock.argmax(0)],np.nan),
            selected_error=NORM(rel-chosen[:,:3,3])*100,
            selected_jaw=ARCCOS(abs((cr[:,:,1]*jaw).sum(1))),
            selected_approach=ARCCOS((cr[:,:,2]*local[:,:,2]).sum(1)),
            selected_height=((r0@chosen[:,:3,3,None])[:,2,0]+z['zrest'])*100,
            selected_tilt=ARCCOS(-(r0@cr)[:,2,2]),
            **{key:a[pre,ids] for key,a in d.items()})
    out = rows[['env_id','object','steps','seconds','outcome','success','ever_lifted','first_lift_s',
               'closure_found','closure_s','closure_rel_speed_mps','max_tilt_deg_before_lift',
               'min_ee_object_distance_m','tipped_before_lift','base_path_m']].copy()
    out['init_hash'] = [hashlib.sha256(row.tobytes()).hexdigest() for row in init]
    out['belt'],out['height'],out['angle'] = z['belt'],z['height'],yaw
    if name in ('lower','pause'):
        out['changed_steps'] = out_changes
    for key,data in measures.items():
        out[key] = np.where(has,data,np.nan)
    if name!='aligned':
        ref = pd.read_csv(HERE/'aligned.csv.gz')
        assert (out.init_hash==ref.init_hash).all() and (out.object==ref.object).all()
        w = ((out.success)&(~ref.success)).sum()
        l = ((~out.success)&ref.success).sum()
        print('vs aligned',w,l)
    print(name,int(out.success.sum()),'/',n,out.outcome.value_counts().to_dict())
    out.to_csv(HERE/(name+'.csv.gz'),index=False,float_format='%.7g')


if __name__=='__main__':
    for arg in sys.argv[1:]:
        reduce(Path(arg))
