"""Collect synchronized data from the repository evaluator. Do not update weights."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'DQ_high-level'))
import eval_level03_multi as ev
import train_multistate_DQ_teacher as tt  # Isaac Gym must precede torch
import numpy as np
import torch
from intervene import Probe, is_probe
from modules.reachability import query_frame, intercept_time
load_cfg, evaluate = tt.load_cfg, ev.evaluate
mode = os.environ['MODE']
zoom = os.getenv('EXTENDED_TRACE','0')=='1'
# The first three frames have no valid forecast, so early erases six
# available forecasts. Mid, near, and grip are duration-matched controls.
mask_spans = {'early':(1,9),'late':(10,18),'mid':(10,15),'near':(16,21),'grip':(22,27)}


def small_sim(path):
    cfg = load_cfg(path)
    cfg['sim']['physx'].update(default_buffer_size_multiplier=4., max_gpu_contact_pairs=524288)
    return cfg

def arr(z):
    return z.detach().cpu().numpy()

@torch.no_grad()
def collect(trainer, names, plan, args):
    env = trainer.env
    raw = env._env
    assert raw.eval and raw.table_level == 'Level02' and not raw.sgs_enabled
    print("TRACE", raw.body_names,raw.conveyor_cfg,raw.dt,raw.num_envs,mode,flush=True)
    finger = [raw.body_names.index('gripper_link'+str(j)) for j in (1,2)]
    assert abs(float(raw.dt)-.02) < 1e-6
    assert raw.hold_steps==10 and len(names)==45
    assert abs(raw.cfg['env']['baseCommandVelocityLimit']-.6)<1e-5
    is_i = bool(getattr(raw, 'margin_enabled',False))
    if is_i:
        model=raw._margin_query_model()
        original=[(p,p.detach().clone()) for p in model.parameters()]
        assert raw.margin_goal=='position' and raw.margin_potential_kind=='intercept'
    n = env.num_envs
    assert not getattr(raw,"_video_frame_callback",None)
    reset, step, start = env.reset,env.step,raw._start_conveyor
    probe=Probe(raw,mode) if is_probe(mode) else None
    assert mode in ('natural','slow','fast','up','down') or mode in mask_spans or probe is not None
    def belt_change(ids):
        if mode in ('slow','fast','up','down'):
            u = raw.vel_line_forward_y_level02
            u[ids] = u[ids].sign()*(.30 if mode in ('slow','up') else .50)
        start(ids)
    raw._start_conveyor=belt_change
    waves=[]
    # Test the role of *policy* lookahead, independent of training-time shaping.
    # Change only future pose fields, retain validity, history and EKF updates.
    future_obs=raw._future_object_observations
    altered=[0]
    def mask_future(ids,obs):
        data=future_obs(ids,obs)
        idx=len(waves[-1]['h']) if waves and not waves[-1].get('final') else 0
        if mask_spans[mode][0] <= idx <= mask_spans[mode][1]:
            assert data.shape[1]==19
            mask=data[:,-1]>0
            data=data.clone()
            data[mask,:18]=obs[mask].repeat(1,3)
            altered[0]+=int(mask.sum())
        return data
    if mode in mask_spans:
        raw._future_object_observations=mask_future
    def hi():
        # EE 0:3, velocity 3:6, orientation 6:10, object 10:23, base 23:36,
        # command 36:45, finger positions 45:47, current distance 47
        z = torch.cat((raw.ee_pos,raw._rigid_body_vel[:,raw.gripper_idx],raw.ee_orn,
                       raw._cube_root_states[:,:13],raw._robot_root_states[:,:13],
                       raw.actions[:,:9],raw._dof_pos[:,raw.finger_ids],raw.curr_dist[:,None]),dim=-1)
        assert z.shape==(n,48)
        return z
    def low():
        o=raw._cube_root_states
        # EE 0:3, object 3:6, two finger net contact forces 6:8 (not object-specific),
        # aperture 8, base 9:12. Used only for a coarse near-finger contact flag.
        forces=raw._contact_forces[:,finger].norm(dim=-1)
        f=raw._dof_pos[:,raw.finger_ids]
        item=torch.cat((raw.ee_pos,o[:,:3],forces,(f[:,:1]-f[:,1:]),raw._robot_root_states[:,:3]),dim=1)
        if zoom: # 12:16 object orientation, 16:20 wrist orientation
            item=torch.cat((item,o[:,3:7],raw.ee_orn),dim=-1)
        waves[-1]['lo'].append(item)
        if probe is not None:probe.after_low()
    def new_reset():
        if waves: waves[-1]['final']=True
        ret=reset()
        b=raw.vel_line_forward_y_level02.detach().clone()
        waves.append(dict(t=[0],h=[hi()],lo=[],belt=arr(b),arrival={},q0=arr(raw._dof_pos.clone())))
        if len(waves)==1:
            g=raw.T_grasp_in_obj[:,:30,:3,3]
            if zoom or mode in ('mid','near','grip'):assert torch.allclose(g,g[torch.arange(n, device=g.device)%45])
            np.save(args.output_dir/'grasps.npy',arr(raw.T_grasp_in_obj[:45,:30,:3,3]))
        return ret
    def sample_t(k,w):
        ids=raw.margin_all_ids
        x=raw._margin_reach_state(ids)
        rob=raw._robot_root_states
        o,a=query_frame(rob[:,:3],rob[:,3:7],raw.margin_arm_offset)
        p,q=raw._margin_privileged_future(ids)
        rows=[]
        for sub in ids.split(384):
            times,goals=raw._margin_times(model,x[sub],o[sub],a[sub],p[sub],q[sub],sub)
            rows.append(times.amin(dim=2))
        ts=torch.cat(rows,dim=0)
        tau=intercept_time(raw.margin_horizons[None,:]-ts,raw.margin_horizons,raw.margin_intercept_max_time)
        if (zoom or mode in ('mid','near','grip') or probe is not None) and k in (4,8):
            assert torch.allclose(tau,raw.margin_priv_intercept,rtol=2e-4,atol=1.e-3)
        w['arrival'][str(k)]=arr(torch.cat((ts,tau[:,None]),dim=1))
    def new_step(act):
        w=waves[-1]
        k=len(w['h'])-1
        if mode in ('up','down') and k==8:
            u=raw.vel_line_forward_y_level02
            u.copy_(u.sign()*(.50 if mode=='up' else .30))
            raw._conveyor_roots[:,8]=u
            raw._conveyor_roots[:,1]=raw._table_root_states[:,1]-u*raw.sim_params.dt
        if probe is not None:act=probe.act(k,act)
        ret=step(act)
        w['t'].append(w['t'][-1]+int(raw.control_freq_low))
        w['h'].append(hi())
        if is_i and k+1 in (4,8,12,16,20):
            sample_t(k+1,w)
            if zoom and k+1==8 and mode in ('slow','fast'):
                # Evaluate the other speed at the *same* state. This query
                # changes the extrapolation only and is restored before sim.
                u=raw.vel_line_forward_y_level02
                orig=u.clone()
                try:
                    u.copy_(u.sign()*(.5 if mode=='slow' else .3))
                    sample_t('alt',w)
                finally:
                    u.copy_(orig)
                assert np.allclose(w['arrival']['alt'][:,0],w['arrival']['8'][:,0],atol=2e-5)
        return ret
    env.reset,env.step=new_reset,new_step
    raw._video_frame_callback=low
    result=evaluate(trainer,names,plan,args)
    if is_i:
        assert all(torch.equal(p,before) for p,before in original)
    print('altered valid forecast frames',altered[0])
    assert (altered[0]>0)==(mode in mask_spans)
    assert len(waves)==len(plan)
    if probe is not None:
        assert len(waves)==1
        probe.save(args.output_dir)
    for j,w in enumerate(waves):
        assert len(w['lo'])==w['t'][-1]
        high=arr(torch.stack(w['h']))
        lowarr=arr(torch.stack(w['lo']))
        np.savez(args.output_dir/('wave%d.npz'%j),high=high,low=lowarr,t=w['t'],q0=w['q0'],
                 belt=w['belt'],**w['arrival'])
    return result

tt.load_cfg=small_sim
ev.evaluate=collect
ev.main()
