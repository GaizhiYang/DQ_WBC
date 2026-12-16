"""Randomized opening intervention at a pre-action event. Simulation only.
Per-policy seeds and parameters are locked in trial_design.txt.
"""
import os,csv,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import probe
from probe import ev,torch,grasp_positions_world
from modules.reachability import quat_to_matrix
from collect import BASE30,NAMES,ROOT
def assign(trial,wave):
    rng=np.random.Generator(np.random.PCG64(363630+trial*100+wave))
    wait=np.zeros((24,30),bool)
    for obj in range(30):wait[rng.permutation(24)[:12],obj]=True
    return wait.reshape(-1)
def randomize(trainer,names,plan,args):
    env=trainer.env
    raw=env._env
    model={23171:'I30',24171:'B30'}[args.seed]
    assert (ROOT/args.run_dir).resolve()==BASE30/NAMES[model] and int(args.checkpoint)==20000
    assert raw.eval and not raw.stop_pick and args.level03_preset is None
    assert args.envs_per_object==24 and args.episodes_per_object==144 and len(names)==30
    assert len(plan)==6 and env.num_envs==720
    dev=raw.actions.device
    base_reset,base_step=env.reset,env.step
    trials=[]
    features=['when','before_step_s','origin_m','nearest_m','relative_mps','width_m','previous','proposal',
              'vx_EE','vy_EE','vz_EE','dwidth_target','dt_s']
    def reset():
        obs=base_reset()
        w=len(trials)
        trials.append(SimpleNamespace(wait=torch.as_tensor(assign(args.seed,w),device=dev),
            live=torch.ones(720,device=dev,dtype=torch.bool),
            lifted=torch.zeros(720,device=dev,dtype=torch.bool),step=0,clock=0.,
            data=torch.full((720,len(features)),float('nan'),device=dev)))
        return obs
    def step(actions):
        v=trials[-1]
        v.step+=1
        assert actions.shape==(720,9)
        prev=raw.actions[:,6].clamp(-1.,1.)
        new=actions[:,6].clamp(-1.,1.)
        obj=raw._cube_root_states
        err=(raw.ee_pos-obj[:,:3]).norm(dim=-1)
        trigger=v.data[:,0].isnan()&v.live&~v.lifted&(prev>=0)&(new<0)&(err<.2)
        if bool(trigger.any()):
            o=obj[trigger]
            pt=grasp_positions_world(o[:,None,:3],o[:,None,3:7],raw.T_grasp_in_obj[trigger,:30])[:,0]
            dist,ix=(pt-raw.ee_pos[trigger,None,:]).norm(dim=2).min(dim=1)
            nearest=pt[torch.arange(ix.numel(),device=dev),ix]
            rel=raw._rigid_body_vel[trigger,raw.gripper_idx]-o[:,7:10]-torch.cross(o[:,10:13],nearest-o[:,:3],dim=1)
            body=(quat_to_matrix(raw.ee_orn[trigger]).transpose(-1,-2)@rel.unsqueeze(-1)).squeeze(-1)
            f=raw._dof_pos[trigger][:,raw.finger_ids]
            z=torch.stack([torch.full_like(dist,float(v.step)),torch.full_like(dist,v.clock),
                           err[trigger],dist,rel.norm(dim=1),f[:,0]-f[:,1],prev[trigger],new[trigger],
                           body[:,0],body[:,1],body[:,2],prev[trigger]-new[trigger]],dim=1)
            v.data[trigger,:-1]=z
        treatment=trigger&v.wait
        applied=actions.clone()
        applied[treatment,6]=prev[treatment]
        result=base_step(applied)
        seconds=float(raw.control_freq_low*raw.dt)
        v.clock+=seconds
        v.data[trigger,-1]=seconds
        assert torch.equal(raw.actions[v.live,6].clamp(-1.,1.),applied[v.live,6].clamp(-1.,1.))
        v.lifted|=raw.lifted_object.bool()
        v.live&=~(result[2].reshape(-1)|result[3].reshape(-1)).bool()
        return result
    env.reset,env.step=reset,step
    with torch.no_grad():
        rows,facts=probe.measured(trainer,names,plan,args,'standard')
    assert len(rows)==4320 and len(trials)==6
    assert facts['deterministic_policy'] and facts['scalers_unchanged']
    total=0
    for wave,rec in enumerate(trials):
        wait=rec.wait.cpu().numpy()
        measures=rec.data.cpu().numpy()
        for r in rows:
            if r['wave']!=wave:continue
            i=r['env_id']
            assert r['object']==names[i%30]
            seen=np.isfinite(measures[i,0])
            assert np.isfinite(measures[i]).all() if seen else np.isnan(measures[i]).all()
            r.update(random_wait=int(wait[i]),fired=int(seen),acted=int(wait[i] and seen))
            total+=int(wait[i] and seen)
            if seen:
                assert measures[i,0]<=r['steps'] and measures[i,6]>=0 and measures[i,7]<0
                r.update({'trigger_'+k:float(x) for k,x in zip(features,measures[i])})
    dest=args.output_dir
    with open(dest/'episodes.csv','w',newline='') as fp:
        out=csv.DictWriter(fp,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        out.writeheader();out.writerows(rows)
    meta=dict(env=facts,model=model,run=str(args.run_dir),checkpoint=str(args.checkpoint),
          seed=args.seed,preset='Level03',envs_per_object=args.envs_per_object,episodes_per_object=args.episodes_per_object,
          objects=names,stop_pick=raw.stop_pick,randomization='PCG64(363630+100*seed+wave), first 12 slots per object',
          physx=dict(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288))
    (dest/'design.json').write_text(json.dumps(meta,indent=2))
    print('COMPLETE',model,len(rows),sum(r['success'] for r in rows),'interventions',total,flush=True)
    return rows,facts
if __name__=='__main__':
    ev.evaluate=randomize
    ev.main()
