"""Synchronized traces for EKF and robot reachability. Test-only wrapper,
never imported by training. No state changes for observational runs except
the named speed switch applied to the conveyor in a dedicated condition.
"""
from pathlib import Path
import os,sys
sys.path.insert(0,str(Path.cwd()/'DQ_high-level'))
import eval_level03_multi as ev
import train_multistate_DQ_teacher as tt
import torch,numpy as np
from modules.reachability import query_frame
from modules.pose_prediction import RollingSE3Predictor

load0,eval0=tt.load_cfg,ev.evaluate
def low_memory(path):
    cfg=load0(path)
    cfg['sim']['physx'].update(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288)
    return cfg

@torch.no_grad()
def collect(trainer,names,plan,args):
    env=trainer.env
    raw=env._env
    assert len(plan)==1 and raw.eval and not raw.sgs_enabled
    assert len(names)==45 and getattr(raw,'perception',None) is None
    assert raw.margin_goal=='position' and raw.margin_potential_kind=='intercept'
    n=env.num_envs;ids=raw.margin_all_ids
    device=ids.device;model=raw._margin_query_model()
    old=[p.clone() for p in model.parameters()]
    pred=raw.object_pose_predictor
    assert list(pred.horizons)==[.3,.6,.9] and pred.history==5
    assert abs(raw.dt-.02)<1.e-6
    assert not getattr(raw,'_video_frame_callback',None)
    mode=os.environ['MOTION']
    assert mode in ('belt','switch','cart','hard')
    assert raw.table_level==('Level02' if mode in ('belt','switch') else 'Level03')
    fingers=[raw.body_names.index('gripper_link'+str(j)) for j in (1,2)]
    reset,step=env.reset,env.step
    ref=raw._start_conveyor
    if mode=='switch':
        def belt_start(idx):
            # Two well-separated speed magnitudes, all original signs.
            u=raw.vel_line_forward_y_level02
            u[idx]=u[idx].sign()*torch.where(u[idx].abs()>=.4,.5,.3)
            ref(idx)
        raw._start_conveyor=belt_start
    control=os.getenv('CONTROL','read')
    if control!='read':
        from intervention import Adapter
        adapter=Adapter(raw,control)
    else:
        adapter=None
    rows=[];low=[];ticks=[0]
    def record():
        base=raw._robot_root_states
        o=raw._cube_root_states
        state=raw._margin_reach_state(ids)
        assert state.shape[1]==40
        org,yaw=query_frame(base[:,:3],base[:,3:7],raw.margin_arm_offset)
        poses,quats=raw._margin_privileged_future(ids)
        future=torch.cat((poses,quats),-1)
        rows.append(dict(state=state.clone(),base=base[:,:7].clone(),org=org,yaw=yaw,
                     obj=o[:,:7].clone(),ee=raw.ee_pos.clone(),
                     relative=raw._current_object_pose_in_arm_frame().clone(),
                     forecast=pred.future_poses.clone(),valid=pred.valid.clone(),
                     priv=future,tau=raw.margin_priv_intercept.clone(),
                     action=raw.actions[:,:9].clone(),distance=raw.curr_dist.clone(),
                     used=raw.future_object_obs.clone(),measuretime=pred.times[:,-1].clone(),
                     lifted=raw.lifted_object.clone()))
    def record_low():
        f=raw._contact_forces[:,fingers].norm(dim=-1)
        width=raw._dof_pos[:,raw.finger_ids]
        low.append(torch.cat((raw._cube_root_states[:,:7],raw.ee_pos,f,width),-1))
    def r():
        if adapter:adapter.setup()
        ret=reset()
        g=raw.margin_grasp_in_object[:,:,:3,3]
        assert len(rows)==0 and torch.allclose(g,g[torch.arange(n,device=device)%45])
        record()
        return ret
    def s(a):
        k=len(rows)-1
        if mode=='switch' and k in (8,16):
            u=raw.vel_line_forward_y_level02
            u.copy_(u.sign()*torch.where(u.abs()>.4,.3,.5))
            raw._conveyor_roots[:,8]=u
            raw._conveyor_roots[:,1]=raw._table_root_states[:,1]-u*raw.sim_params.dt
        if adapter:a=adapter.act(k,a)
        ret=step(a)
        ticks.append(ticks[-1]+int(raw.control_freq_low))
        record()
        return ret
    env.reset,env.step=r,s
    raw._video_frame_callback=record_low
    result=eval0(trainer,names,plan,args)
    assert all(torch.equal(p,q) for p,q in zip(old,model.parameters()))
    assert len(low)==ticks[-1]
    def cpu(a):return a.detach().cpu().numpy()
    data={k:cpu(torch.stack([r[k] for r in rows])) for k in rows[0]}
    data.update(ticks=ticks,low=cpu(torch.stack(low)),offset=raw.margin_arm_offset,
                grasps=cpu(raw.margin_grasp_in_object[:45,:,:3,3]),names=names)
    if adapter:adapter.finish(data)
    np.savez(args.output_dir/'sample.npz',**data)
    return result
tt.load_cfg=low_memory
ev.evaluate=collect
ev.main()

