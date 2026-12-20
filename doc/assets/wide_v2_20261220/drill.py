"""Power-drill closure diagnostics. Run with path to paired replay root from replay.sh."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
BANK = HERE.parents[2] / 'DQ_high-level/data/asset/d1_shapes/inputs_v2.npz'


def longest(active):
    breaks = np.flatnonzero(np.diff(np.r_[False, active, False].astype(int)))
    return max(breaks[1::2] - breaks[::2], default=0)


def summarize(folder):
    csv = pd.read_csv(folder / 'episodes.csv')
    data = np.load(folder / 'traces.npz')
    lo, ticks, dt = data['lo'], data['ticks'], float(data['dt'])
    h = data['h']
    decision = dict(np.load(folder/'decisions.npz')) if folder.name == 'wide' else None
    obj = 'power_drill'
    c = list(data['names']).index(obj)
    cand = data['g'][c]
    with np.load(BANK) as bank:
        np.testing.assert_array_equal(cand, bank['grasp/' + obj])
        min_hold = bank['width/' + obj].min()
    rows = []
    for r in csv[csv.object == obj].sort_values('env_id').itertuples():
        v = lo[:ticks[r.steps], r.env_id]
        assert r.env_id % len(data['names']) == c
        v = v.astype(float)
        width = v[:,14]
        # Object-local TCP relative to nearest candidate. Separate vertical and
        # planar errors in world frame. Approach and jaw refer to the actual TCP.
        obj_r = Rotation.from_quat(v[:,10:14]).as_matrix()
        tcp_r = Rotation.from_quat(v[:,3:7]).as_matrix()
        offset = v[:,:3] - v[:,7:10]
        local = np.einsum('tji,tj->ti', obj_r, offset)
        dist = np.linalg.norm(local[:,None]-cand[None,:,:3,3], axis=-1)
        nearest = cand[dist.argmin(1)]
        d = dist.min(1)
        err = offset - np.einsum('tij,tj->ti', obj_r, nearest[:,:3,3])
        force = v[:,15:17]
        # Both fingers exhibit net contact. No per-pair actor identity in trace.
        both = (force > .15).all(1)
        one = (force > .15).any(1)
        row = dict(policy=folder.name, env_id=r.env_id, success=int(r.success),
                   outcome=r.outcome, lifted=int(r.ever_lifted), close=int(r.closure_found),
                   closest_mm=d.min()*1e3, both_longest_ms=longest(both)*dt*1e3)
        if r.closure_found:
            # closure_s is the END of the high-level step that triggered closure.
            pre = abs(ticks*dt-r.closure_s).argmin()-1
            assert 0 <= pre and ticks[pre] > 0 and abs(ticks[pre+1]*dt-r.closure_s)<1e-5
            k = ticks[pre]
            assert v[k-1,17] >= 0 and v[k,17] < 0
            if decision is not None:
                ix = pre, r.env_id
                # h[0] is the reset, h[t+1] contains the executed action at t.
                assert pre+2 <= r.steps
                assert np.isclose(decision['grip'][ix], h[pre+1, r.env_id, 35])
                row.update(chosen_horizon_s=decision['h'][ix],
                           standoff_mm=decision['gap'][ix],
                           correction_arm_z_mm=decision['dz'][ix],
                           retreat_arm_z_mm=decision['retreat_z'][ix],
                           command_gap_mm=decision['cmd_pos'][ix],
                           first_post_next=int((decision['mode'][pre+1,r.env_id] == 31)
                                               and not (decision['mode'][:pre+1,r.env_id] == 31).any()),
                           next_arm_z_action=h[pre+2,r.env_id,31])
            win = slice(k,min(k+round(.5/dt),len(v)))
            prior = slice(max(k-round(.5/dt),0),k)
            pair = np.r_[np.arange(len(v))[prior], np.arange(len(v))[win]]
            target_angle = np.degrees(np.arccos(np.clip(-tcp_r[k-1,2,2],-1,1)))
            open_close = (width[pair] >= min_hold)
            w300 = slice(k,min(k+round(.3/dt),len(v)))
            assert len(v[w300]) == round(.3/dt)
            assert k >= round(.5/dt)
            dz = v[:,2]-v[k-1,2]
            reach = np.linalg.norm(offset,axis=1)
            row.update(pre_candidate_mm=d[k-1]*1e3, pre_height_mm=(v[k-1,2]-data['height'][r.env_id])*1e3,
                       pre_vertical_mm=err[k-1,2]*1e3, pre_xy_mm=np.linalg.norm(err[k-1,:2])*1e3,
                       pre_belt_lead_mm=err[k-1,1]*np.sign(data['belt'][r.env_id])*1e3,
                       pre_down_deg=target_angle, pre_width_mm=width[k-1]*1e3,
                       command_width_mm=50*(1+v[k,17]), pre_near_ms=((d[prior] < .02).sum()*dt*1e3),
                       post300_dz_mm=dz[w300][-1]*1e3, post300_width_mm=width[w300][-1]*1e3,
                       post300_both_ms=both[w300].sum()*dt*1e3,
                       post_window_ms=len(d[win])*dt*1e3, post_best_mm=d[win].min()*1e3,
                       post_min_width_mm=width[win].min()*1e3, post_end_width_mm=width[win][-1]*1e3,
                       post_force_ms=one[win].sum()*dt*1e3, post_both_ms=both[win].sum()*dt*1e3,
                       post_longest_ms=longest(both[win])*dt*1e3,
                       min_open_error_mm=d[pair][open_close].min(initial=np.inf)*1e3 if open_close.any() else np.nan,
                       open_near_ms=((d[pair]<.02)&open_close).sum()*dt*1e3,
                       near_20_ms=(d[pair]<.02).sum()*dt*1e3,
                       post_dz_mm=dz[win][-1]*1e3,
                       post_max_object_lift_mm=(v[k:,9].max()-data['height'][r.env_id]-data['zrest'][r.env_id])*1e3,
                       post_both_near_longest_ms=longest((both & (reach<.2))[k:])*dt*1e3)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    out = pd.concat([summarize(root / x) for x in ('aligned', 'wide')])
    out.to_csv(HERE / 'drill.csv', index=False, float_format='%.6g')
    a, w = [out[out.policy == key].set_index('env_id') for key in ('aligned', 'wide')]
    match = (a.close == 1) & (w.close == 1)
    for label, mask in [('both close', match), ('both close and aligned wins', match & (a.success == 1))]:
        print(label, int(mask.sum()))
        print(pd.DataFrame({k:v[mask].median(numeric_only=True) for k,v in [('wide',w),('aligned',a)]}).round(1))
    # Selected time is an observation, not a randomized treatment.
    groups = w.assign(both=w.post300_both_ms.gt(0), up=w.next_arm_z_action.gt(0)).groupby('chosen_horizon_s')
    print(groups[['close','first_post_next','up','both','lifted','success']].sum())
    print(groups[['pre_belt_lead_mm','pre_vertical_mm','command_gap_mm','post300_both_ms']].median().T)
