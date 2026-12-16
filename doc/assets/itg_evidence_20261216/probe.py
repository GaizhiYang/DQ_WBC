"""Frozen policy side study. Takes eval_level03_multi.py options from repository root.
Only the motion driver receives an intervention after reset. No measured signal is
passed to the policy or used to decide an action. The stock scorer stays in charge.
"""
from pathlib import Path
import sys, os, json, csv, hashlib
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path.cwd()/'DQ_high-level'))
import isaacgym
import eval_level03_multi as ev
import train_multistate_DQ_teacher as tt
import torch
from modules.reachability import grasp_positions_world, yaw_from_quat

LOAD = tt.load_cfg
def small(path):
    cfg = LOAD(path)
    cfg['sim']['physx'].update(default_buffer_size_multiplier=4., max_gpu_contact_pairs=524288)
    return cfg
tt.load_cfg = small

# Target cruise speed in the initial horizontal base-to-object frame.
# The native Level03 filters accelerate the carrier from rest.
MODES = {'still':0., 'cross18':.18, 'cross43':.43, 'away18':.18, 'away43':.43,
         'toward43':-.43, 'standard':None}
SELECT = os.environ.get('ITG_MODES','still,cross18,cross43,away18,away43').split(',')
ORIGINAL = ev.evaluate
def measured(trainer, names, plan, args, mode):
    env = trainer.env
    raw = env._env
    m = raw.level03_motion
    assert raw.eval and m.x_motion is not None
    n = env.num_envs
    captures = []
    shadows = []
    if mode in os.environ.get("ITG_FORECAST", "").split(","):
        from forecast import Shadow
        collect_shadow=True
    else:
        collect_shadow=False
    def snapshot():
        o = raw._cube_root_states
        f = raw._dof_pos[:,raw.finger_ids]
        # 0:3 EE xyz, 3:6 EE speed, 6:19 object state,
        # 19:22 carrier position, 22:25 carrier speed, 25 physical width, 26 closing cmd.
        return torch.cat([raw.ee_pos, raw._rigid_body_vel[:,raw.gripper_idx], o[:,:13],
                          raw._table_root_states[:,:3],raw._table_root_states[:,7:10],
                          (f[:,0]-f[:,1])[:,None],raw.actions[:,6:7]],dim=1)
    def reset():
        if mode=='standard':
            m.driver_enabled=m.x_motion.driver_enabled=True
        result = env.reset()
        r, o, b = raw._robot_root_states, raw._cube_root_states, raw._table_root_states
        ray = torch.nn.functional.normalize(o[:,:2]-r[:,:2],dim=1)
        if mode.startswith('cross'):
            side = ((torch.arange(n,device=ray.device)//len(names))%2)*2-1
            ray = torch.stack((-ray[:,1],ray[:,0]),1)*side[:,None]
        v = ray*(MODES[mode] or 0.)
        if mode != 'standard':
            yaw=yaw_from_quat(b[:,3:7])
            x=v[:,0]*yaw.cos()+v[:,1]*yaw.sin()
            y=-v[:,0]*yaw.sin()+v[:,1]*yaw.cos()
            m.set_manual_targets(y,0.,x)
        init=torch.cat([r[:,:7],o[:,:7],b[:,:7],v],1).clone()
        if collect_shadow:
            shadows.append(Shadow(raw))
            shadows[-1].tick(0)
        captures.append(([0.],[snapshot()],init))
        return result
    def step(actions):
        result = env.step(actions)
        t, frames, _ = captures[-1]
        t.append(t[-1]+float(raw.control_freq_low*raw.dt))
        frames.append(snapshot())
        if collect_shadow: shadows[-1].tick(len(t)-1)
        return result
    proxy=SimpleNamespace(_env=raw,num_envs=n,reset=reset,step=step)
    view=SimpleNamespace(env=proxy,agents=trainer.agents,timesteps=trainer.timesteps)
    rows,facts=ORIGINAL(view,names,plan,args)
    assert len(captures)==len(plan)
    for wave,(time,frames,init) in enumerate(captures):
        if collect_shadow:
            shadows[wave].export(time,args.output_dir/("shadow_%s_%d.npz" % (mode,wave)))
        z=torch.stack(frames).cpu()
        assert z.shape[-1]==27
        v=init.cpu()
        speed=torch.linalg.norm(z[8,:,22:24],dim=1)
        verr=torch.linalg.norm(z[8,:,22:24]-v[:,21:23],dim=1)
        gr=raw.T_grasp_in_obj[:,:30].cpu()
        selected=[r for r in rows if r['wave']==wave]
        ids=[r['env_id'] for r in selected if r['closure_found']]
        k=[int(np.argmin(abs(np.array(time)-r['closure_s']))) for r in selected if r['closure_found']]
        close={}
        if ids:
            j=torch.as_tensor(k)-1
            pos=z[j,ids]
            obj=pos[:,6:19]
            proposals=grasp_positions_world(obj[:,None,:3],obj[:,None,3:7],gr[ids])[:,0]
            d,near=(proposals-pos[:,None,:3]).norm(dim=2).min(dim=1)
            g=proposals[torch.arange(len(ids)),near]
            vel=obj[:,7:10]+torch.cross(obj[:,10:13],g-obj[:,:3],dim=1)
            rel=(pos[:,3:6]-vel).norm(dim=1)
            # Previous sample and end of the closing step, never a contact-force label.
            assert (z[j+1,ids,26]<0).all()
            for t,i in enumerate(ids):
                close[i]=dict(pre_distance_m=d[t].item(),pre_rel_mps=rel[t].item(),
                    pre_width_m=pos[t,25].item(),post_width_m=z[k[t],i,25].item(),
                    pre_origin_m=(pos[t,:3]-pos[t,6:9]).norm().item(),pre_s=time[k[t]-1])
        for r in selected:
            i=r['env_id']
            assert abs(r['seconds']-time[r['steps']])<1.e-5
            r.update(close.get(i,{}))
            r.update(scene=args.seed+wave,mode=mode,speed8_mps=speed[i].item() if r['steps']>=8 else None,
                     verr8_mps=verr[i].item() if r['steps']>=8 and mode!='standard' else None,
                     clock8=time[8],clock_hash=hashlib.sha256(np.round(time[:min(21,len(time))],5).tobytes()).hexdigest()[:16])
            for prefix,start in (('base',0),('obj',7),('table',14)):
                for a,b in enumerate(['x','y','z','qx','qy','qz','qw']):
                    r[prefix+'_'+b]=v[i,start+a].item()
            r['target_x'],r['target_y']=v[i,21:23].tolist()
    return rows,facts

def repeated(trainer,names,plan,args):
    for mode in SELECT:
        assert mode in MODES
        with torch.no_grad():
            rows, facts=measured(trainer,names,plan,args,mode)
        assert facts['deterministic_policy'] and facts['scalers_unchanged']
        folder=args.output_dir/mode
        folder.mkdir()
        with (folder/'episodes.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            w.writeheader()
            w.writerows(rows)
        (folder/'design.json').write_text(json.dumps(dict(env=facts,mode=mode,speed=MODES[mode],
            checkpoint=str(args.checkpoint),run=str(args.run_dir),seed=args.seed,
            objects=names,envs_per_object=args.envs_per_object,episodes_per_object=args.episodes_per_object,
            physx=dict(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288)),indent=2))
        print('COMPLETE',mode,len(rows),sum(r['success'] for r in rows),flush=True)
    # Return the last block only. ev.main's ordinary outputs are suppressed
    # so there is no possibility of labelling an intervention as standard Level03.
    return rows,facts
ev.evaluate=repeated
ev.write_outputs=lambda *a: None
ev.format_table=lambda *a: ''
ev.format_visibility_table=lambda *a: ''
if __name__=='__main__':
    ev.main()
