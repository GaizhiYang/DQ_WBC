"""Balanced evaluation of a frozen teacher on the Level02 conveyor."""
import itertools,os,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'DQ_high-level'))
import eval_level03_multi as ev
import train_multistate_DQ_teacher as tt
from isaacgym.torch_utils import quat_mul,quat_from_euler_xyz
import torch
import numpy as np
load,evaluate=tt.load_cfg,ev.evaluate
def small(path):
    cfg=load(path)
    cfg['sim']['physx'].update(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288)
    return cfg
@torch.no_grad()
def capture(trainer,names,plan,args):
    env=trainer.env
    raw=env._env
    assert raw.eval and raw.table_level=='Level02' and len(plan)==1 and raw.hold_steps==10
    mode=os.environ['SWEEP']
    n=raw.num_envs
    m=len(names)
    reset,step,begin=env.reset,env.step,raw._start_conveyor
    frames,low,t=[],[],[0]
    finger=[raw.body_names.index('gripper_link'+str(j)) for j in (1,2)]
    def cpu(x):return x.detach().cpu().numpy().copy()
    def sample_low():
        q=raw._dof_pos[:,raw.finger_ids]
        forces=raw._contact_forces[:,finger].norm(dim=-1)
        low.append(cpu(torch.cat((raw.ee_pos,raw.ee_orn,raw._cube_root_states[:,:7],
                                   q[:,:1]-q[:,1:],forces,raw.actions[:,6:7]),1)))
    def sample():
        frames.append(cpu(torch.cat((raw.ee_pos,raw._cube_root_states[:,:13],
              raw._robot_root_states[:,:13],raw.actions[:,:9],raw._dof_pos[:,raw.finger_ids],raw.ee_orn,raw._dof_pos[:,raw.arm_ids],raw.ee_goal_global_orn_quat),1)))
    if mode=='random':
        design=np.zeros((n,4))
    else:
        angle=float(os.environ.get('OFFSET',0))
        yaw=float(os.environ.get('HEADING',0))
        matrix=list(itertools.product(np.arange(-180,180,30)+angle,[.32,.45,.58],[-.5,-.3,.3,.5],[yaw]))
        design=np.repeat(np.array(matrix),m,axis=0)
        assert len(design)==n
        grid=torch.tensor(design,dtype=torch.float32,device=raw.device)
        def start(ids):
            a,z,v,r=grid[ids].unbind(1)
            zero=torch.zeros_like(a)
            def rotation(y):
                return quat_from_euler_xyz(zero,zero,y*torch.pi/180)
            raw._robot_root_states[ids,3:7]=rotation(r)
            raw._cube_root_states[ids,3:7]=quat_mul(rotation(a),raw.init_quat[ids])
            raw._cube_root_states[ids,2]=z+raw.init_height[ids]
            raw.vel_line_forward_y_level02[ids]=v
            raw.table_heights[ids]=z
            raw.table_commands[ids,4]=z-raw.table_dimz/2.
            raw._table_root_states[ids,2]=raw.table_commands[ids,4]
            begin(ids)
        raw._start_conveyor=start
    if mode in ('across','along'):
        from wrist import attach
        attach(raw,mode)
    initial={}
    def reset2():
        ret=reset()
        sample()
        initial.update(q=cpu(raw._dof_pos),height=cpu(raw.table_heights),belt=cpu(raw.vel_line_forward_y_level02),
            zrest=cpu(raw.init_height),baseq=cpu(raw.init_quat),g=cpu(raw.T_grasp_in_obj[:m,:30]))
        return ret
    def step2(act):
        result=step(act)
        t.append(t[-1]+int(raw.control_freq_low))
        sample()
        return result
    env.reset,env.step=reset2,step2
    raw._video_frame_callback=sample_low
    result=evaluate(trainer,names,plan,args)
    print('Frame count',len(low),t[-1],flush=True)
    assert len(low)==t[-1]
    np.savez(args.output_dir/'traces.npz',h=np.stack(frames),lo=np.stack(low),ticks=t,
        dt=float(raw.dt),names=np.array(names),design=design,**initial)
    return result
tt.load_cfg=small
ev.evaluate=capture
ev.main()
