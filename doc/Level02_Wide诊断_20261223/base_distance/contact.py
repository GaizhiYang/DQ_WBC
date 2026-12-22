"""Observe wheel reactions, TCP, base and actual base reward. Evaluation only."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()/'DQ_high-level'))
import eval_level03_multi as ev
import train_multistate_DQ_teacher as tt
from utils.d1_piper_ik import quat_to_matrix
import torch

load, evaluate = tt.load_cfg, ev.evaluate
def small(path):
    cfg = load(path)
    cfg['sim']['physx'].update(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288)
    return cfg

@torch.no_grad()
def check(trainer,names,plan,args):
    env,pi = trainer.env._env,trainer.agents.policy
    assert len(plan)==1 and env.table_level=='Level02' and env.eval
    assert 'wheel_table' not in env.reward_names and env.reward_scales['base_approaching']==.01
    # Allocate the optional collision monitor alone. Restore the scale dict
    # immediately and never add a wheel reward function to the evaluator.
    env.reward_scales['wheel_table'] = -.2
    env._init_table_chassis_collision()
    del env.reward_scales['wheel_table']
    print('geometry',env.robot_spec.arm_base_position,env._wall_centers[0],env._wall_half_extents,
          env.base_object_distace_threshold,env.reward_names,flush=True)
    data={}
    def log(k,v): data.setdefault(k,[]).append(v.detach().clone())
    def geom():
        return torch.cat((env._robot_root_states[:,:7],env._cube_root_states[:,:3],
                          env._rigid_body_pos.index_select(1,env._wheel_body_ids).reshape(env.num_envs,-1)),dim=-1)
    first = torch.zeros_like(geom())
    seen = torch.zeros_like(env.wheel_table_collision)
    tick=env._update_table_chassis_collision
    def detect():
        tick()
        new = env.wheel_table_collision & ~seen
        first.copy_(torch.where(new[:,None],geom(),first))
        seen.logical_or_(new)
    env._update_table_chassis_collision=detect
    act=pi.act
    def before(*aa,**kw):
        u,lp,info=act(*aa,**kw)
        log('action',u)
        log('pre_obj',env._cube_root_states[:,:3])
        log('pre_arm',env.arm_base)
        log('pre_mode',info['mode'])
        log('next_mode',pi.mode)
        return u,lp,info
    pi.act=before
    old=env.compute_reward
    def end():
        log('collision',env.wheel_table_collision)
        log('arm',env.arm_base)
        log('root',env._robot_root_states)
        log('obj',env._cube_root_states)
        log('tcp',torch.cat([env.ee_pos,env.ee_orn],1))
        log('q',env._dof_pos[:,env.arm_ids])
        log('dt',env.arm_base.new_tensor(float(env.control_freq_low*env.dt)))
        log('target',env.curr_ee_goal_cart)
        log('grip',env._dof_pos[:,env.finger_ids])
        log('finger_force',(env._contact_forces[:,fingers]*quat_to_matrix(env.ee_orn)[:,None,:,1]).sum(-1))
        log('requested',env.gripper_dof_pos[:,0]-env.gripper_dof_pos[:,1])
        log('vx',env.commands[:,0])
        reward=old()
        log('base_reward',env.extras['reward_components']['base_approaching'])
        return reward
    fingers=[env.body_names_to_idx[k] for k in ('gripper_link1','gripper_link2')]
    env.compute_reward=end
    result=evaluate(trainer,names,plan,args)
    np.savez(args.output_dir/'distance.npz',first=first.cpu().numpy(),
             **{k:torch.stack(v).cpu().numpy() for k,v in data.items()})
    return result
tt.load_cfg=small
ev.evaluate=check
ev.main()
