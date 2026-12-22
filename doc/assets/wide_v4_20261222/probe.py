"""Measure a single synchronized eval wave, no training. Run from repository root."""
import numpy as np, sys, os
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'DQ_high-level'))
import eval_level03_multi as ev
import train_multistate_DQ_teacher as tt
from modules import hybrid_grasp as hg
from utils.d1_piper_ik import quat_to_matrix
import torch
prior,load=ev.evaluate,tt.load_cfg
def small(path):
    cfg=load(path)
    cfg['sim']['physx'].update(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288)
    return cfg
tt.load_cfg=small
@torch.no_grad()
def instrument(trainer,names,plan,args):
    env=trainer.env
    raw=env._env; pi=trainer.agents.policy
    assert raw.eval and raw.table_level=='Level02' and len(plan)==1 and raw.hold_steps==10
    qids=raw.arm_ids
    lower,upper=raw.dof_limits_lower[qids],raw.dof_limits_upper[qids]
    n=raw.num_envs
    act=pi.act
    frames={};dt=[]
    if os.environ.get('TEST_KEY')=='D':
        # Counterfactual probe only. Shift by -1 cm in world Z after the first lock,
        # including the switch command, and stop on the first POST.
        saved=hg.decode_grasp
        ended=torch.zeros(n,dtype=torch.bool,device=raw.device)
        def lower_waypoint(sample,pos,rot,cmd,cmdr,post,cfg,limits):
            ended.logical_or_(post)
            active=(pi.mode>0)&~ended
            add('offset', active)
            up=quat_to_matrix(raw._robot_root_states[:,3:7])[:,2,:]
            return saved(sample,pos-.01*up*active[:,None],rot,cmd,cmdr,post,cfg,limits)
        hg.decode_grasp=lower_waypoint
    def add(key,val): frames.setdefault(key,[]).append(val.detach().cpu().numpy().copy())
    if os.environ.get('TEST_KEY')=='R':
        # Probe smoothing the local correction from the first locked step to the first POST.
        # Carry over the preceding correction (the one that triggered the lock).
        saved=hg.decode_grasp
        ended=torch.zeros(n,dtype=torch.bool,device=raw.device)
        last=torch.zeros(n,3,device=raw.device)
        def smooth_turn(sample,pos,rot,cmd,cmdr,post,cfg,limits):
            ended.logical_or_(post)
            active=(pi.mode>0)&~ended
            add('offset',active)
            bound=np.deg2rad(cfg['rotationLimitDeg'])
            predicted=hg.bounded_vector(sample[:,3:6],bound)
            limited=torch.where(active[:,None],.5*(last+predicted),predicted)
            last.copy_(limited)
            size=limited.norm(dim=1,keepdim=True)
            scaled=limited*(torch.atanh((size/bound).clamp(max=1.-1e-6))/size.clamp_min(1e-8))
            actual=sample.clone()
            actual[:,3:6]=torch.where(active[:,None],scaled,sample[:,3:6])
            return saved(actual,pos,rot,cmd,cmdr,post,cfg,limits)
        hg.decode_grasp=smooth_turn
    def measure(*a,**kw):
        u,lp,info=act(*a,**kw)
        add("tcp",torch.cat((raw.ee_pos,raw.ee_orn),1))
        add("cube",raw._cube_root_states);add("base",raw._robot_root_states)
        add("u",u); add("fingers",raw._dof_pos[:,raw.finger_ids])
        q=raw._dof_pos[:,qids];add("gap",torch.rad2deg(torch.minimum(q-lower,upper-q)))
        if 'candidate_rotation' in info:
            add('mode',info['mode']);add('next',pi.mode);add("choice",info['choice'])
            add('post',info['mode']==pi.post_mode)
            add("raw",info['packed'][:,2:])
            up=quat_to_matrix(raw._robot_root_states[:,3:7])
            add('candidate',up@info["candidate_rotation"])
            add('target',up@info["target_rotation"])
            add('center',info["center"]);add('wp',info["waypoint"])
        return u,lp,info
    pi.act=measure
    step=env.step
    def step2(actions):
        out=step(actions)
        dt.append(float(raw.control_freq_low*raw.dt))
        return out
    env.step=step2
    result=prior(trainer,names,plan,args)
    assert len(dt)==len(frames['tcp'])
    np.savez(args.output_dir/'trace.npz',dt=dt,names=names,**{k:np.stack(v) for k,v in frames.items()})
    return result
ev.evaluate=instrument
ev.main()
