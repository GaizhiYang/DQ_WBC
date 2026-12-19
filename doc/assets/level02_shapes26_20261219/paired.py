"""One policy, one wave. Use the repository's unmodified scoring and controller."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'DQ_high-level'))
import eval_level03_multi as ev
import train_multistate_DQ_teacher as tt
import torch
import numpy as np
load, evaluate = tt.load_cfg, ev.evaluate

def small(path):
    cfg=load(path)
    cfg['sim']['physx'].update(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288)
    return cfg

@torch.no_grad()
def capture(trainer,names,plan,args):
    env=trainer.env
    raw=env._env
    assert len(plan)==1 and len(names)==26 and raw.eval and raw.table_level=='Level02'
    assert not raw.sgs_enabled and raw.hold_steps==10
    from extra import instrument
    observe,finish=instrument(raw,args.checkpoint)
    reset,step=env.reset,env.step
    frames,t,start=[],[0.],{}
    def numpy(z):
        return z.detach().cpu().numpy().copy()
    def snapshot():
        # hand 0:3, object 3:16, base 16:29, action 29:38, fingers 38:40
        frames.append(numpy(torch.cat((raw.ee_pos,raw._cube_root_states[:,:13],
            raw._robot_root_states[:,:13],raw.actions[:,:9],raw._dof_pos[:,raw.finger_ids]),dim=1)))
    def reset2(*a,**kw):
        ret=reset(*a,**kw)
        snapshot()
        for key,z in [('q',raw._dof_pos),('v',raw._dof_vel),('belt',raw.vel_line_forward_y_level02),
                      ('height',raw.table_heights),('grasps',raw.T_grasp_in_obj[:,:30,:3,3])]:
            start[key]=numpy(z)
        return ret
    def step2(*a,**kw):
        out=step(*a,**kw)
        t.append(t[-1]+float(raw.control_freq_low*raw.dt))
        observe(len(t)-1)
        snapshot()
        return out
    env.reset,env.step=reset2,step2
    result=evaluate(trainer,names,plan,args)
    finish(args.output_dir)
    np.savez_compressed(args.output_dir/'trace.npz',t=t,state=np.stack(frames),**start)
    return result

tt.load_cfg=small
ev.evaluate=capture
ev.main()
