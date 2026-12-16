"""Process-local frozen simulation. Object mass and candidate coordinate diagnostic.
Not a training option. Run with exactly the object/wave settings in fixture_design.txt.
"""
import os,json,csv,hashlib
from pathlib import Path
import numpy as np
import probe
from probe import torch,ev
from isaacgym import gymapi
from envs import b1z1_pickmulti as core
from modules.reachability import quat_to_matrix
from collect import BASE45,NAMES,ROOT

OBJECTS=['conditioner','repellent','pudding_box','soap']
VARIANTS=['saved','turn','back','both']
def assignment():
    rng=np.random.Generator(np.random.PCG64(466127))
    groups=np.zeros((168,4),int)
    labels=np.repeat(np.arange(8),[42,14,14,14]*2)
    for j in range(4):groups[:,j]=rng.permutation(labels)
    return groups.reshape(-1)
GROUPS=assignment()
changes=[]
def transform(G):
    result=G.clone()
    turn=torch.as_tensor(np.isin(GROUPS%4,[1,3]),device=G.device)
    back=torch.as_tensor(GROUPS%4>=2,device=G.device)
    # Rotate about the original jaw X. Postmultiplying by diag(1,-1,-1)
    # equals a pi rotation about jaw Y in the corrected Piper TCP frame.
    result[turn,:,:3,1:3]=-result[turn,:,:3,1:3]
    result[back,:,:3,3]=result[back,:,:3,3]-.035*result[back,:,:3,2]
    assert torch.equal(result[~back,:,:3,3],G[~back,:,:3,3])
    assert torch.equal(result[:,:,:3,0],G[:,:,:3,0])
    return result

original_load=core.load_shape_inputs
frozen=None
def load(path,names,n):
    global frozen
    assert list(names)==OBJECTS and n==len(GROUPS)
    f,g=original_load(path,names,n)
    frozen=transform(g)
    return f,frozen.clone()

def vec(p):return np.array([getattr(p,b) for b in 'xyz'])
def mat(p):return np.stack([vec(getattr(p,a)) for a in 'xyz'])
def props(env,i):
    p,=env.gym.get_actor_rigid_body_properties(env.envs[i],env.cube_handles[i])
    return np.array([p.mass,*vec(p.com),*mat(p.inertia).flatten()])
def validate(dst,expected):
    a=np.asarray(dst);b=np.asarray(expected)
    assert np.max(abs(a[0]-b[0]))<1.e-6,(a,b)
    assert np.max(abs(a[1:4]-b[1:4]))<1.e-6,(a,b)
    assert np.allclose(a[4:],b[4:],atol=1.e-7,rtol=1.e-4),(a,b)
original_extra=core.B1Z1PickMulti._create_extra
def extra(env,i):
    original_extra(env,i)
    assert env.eval and env.num_envs==672 and list(env.obj_list)==OBJECTS and len(changes)==i
    old=props(env,i)
    native=.5 if i%4<2 else .1
    assert abs(old[0]-native)<1.e-5,(i,old)
    desired=.1 if GROUPS[i]<4 else .5
    expected=old.copy()
    expected[0]=desired
    expected[4:]*=desired/old[0]
    # Apply only to the object, before prepare_sim, keeping its COM unchanged.
    if native!=desired:
        vals=env.gym.get_actor_rigid_body_properties(env.envs[i],env.cube_handles[i])
        prop=vals[0]
        tensor=gymapi.Mat33()
        tensor.x,tensor.y,tensor.z=(gymapi.Vec3(*row) for row in expected[4:].reshape(3,3))
        prop.mass=desired
        prop.inertia=tensor
        env.gym.set_actor_rigid_body_properties(env.envs[i],env.cube_handles[i],vals,False)
    now=props(env,i)
    validate(now,expected)
    changes.append([old,expected,now])
def check(raw):
    assert len(changes)==672
    for i,(_,expected,_) in enumerate(changes):validate(props(raw,i),expected)
    assert torch.equal(raw.T_grasp_in_obj.cpu(),frozen)
def evaluate(trainer,names,plan,args):
    raw=trainer.env._env
    model=next(k for k in ('I45','C45') if (ROOT/args.run_dir).resolve()==(BASE45/NAMES[k]).resolve())
    assert list(names)==OBJECTS and args.seed==28361 and int(args.checkpoint)==25000
    assert args.level03_preset is None and plan==[168]*3 and raw.eval and not raw.stop_pick
    check(raw)
    print('VERIFIED',model,len(changes),'per-slot masses, COM, inertia matrices and candidate transforms',flush=True)
    env=trainer.env
    base_step,base_reset=env.step,env.reset
    for mode in ('standard','still'):
        states=[]
        def reset():
            result=base_reset()
            states.append([])
            return result
        def step(actions):
            result=base_step(actions)
            obj=raw._cube_root_states
            h=obj[:,2]-(raw._table_root_states[:,2]+.05)-raw.init_height.view(-1)
            z=quat_to_matrix(raw.ee_orn)[:,:,2]
            dt=torch.full_like(h,float(raw.control_freq_low*raw.dt))
            states[-1].append(torch.cat((h[:,None],z,dt[:,None]),dim=-1).clone())
            return result
        env.step,env.reset=step,reset
        try:
            with torch.no_grad():rows,facts=probe.measured(trainer,names,plan,args,mode)
        finally:
            env.step,env.reset=base_step,base_reset
        states=[torch.stack(z).cpu().numpy() for z in states]
        check(raw)
        for r in rows:
            i=r['env_id']
            assert r['object']==names[i%4]
            g=GROUPS[i]
            old,target,after=changes[i]
            hist=states[r['wave']][:r['steps'],i]
            assert len(hist)==r['steps'] and np.isfinite(hist).all()
            if r['closure_found']:
                clock=np.cumsum(hist[:,-1],dtype=float)
                ix=int(np.argmin(abs(clock-r['closure_s'])))
                assert abs(clock[ix]-r['closure_s'])<1.e-5
                r['marker_EEz_worldZ']=hist[ix,3]
            r.update(mass_g=100 if g<4 else 500,variant=VARIANTS[g%4],native_mass_g=int(round(old[0]*1000)),
                     read_mass_kg=after[0],inertia_trace=np.trace(after[4:].reshape(3,3)),
                     max_height_m=hist[:,0].max())
        assert len(rows)==2016
        folder=args.output_dir/mode
        folder.mkdir()
        with (folder/'episodes.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            w.writeheader();w.writerows(rows)
        info=dict(env=facts,model=model,run=str(args.run_dir),checkpoint='25000',mode=mode,
                  seed=args.seed,envs_per_object=168,episodes_per_object=504,objects=OBJECTS,
                  allocation='PCG64(466127), permuted within each object before simulation',
                  slot_hash=hashlib.sha256(GROUPS.astype('<i8').tobytes()).hexdigest(),
                  bank_tensor_sha256=hashlib.sha256(frozen.numpy().tobytes()).hexdigest(),
                  physx=dict(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288))
        (folder/'design.json').write_text(json.dumps(info,indent=2))
        np.savez_compressed(folder/'inertia.npz',values=np.asarray(changes))
        print('COMPLETE',mode,len(rows),sum(r['success'] for r in rows),flush=True)
    return rows,facts
if __name__=='__main__':
    core.load_shape_inputs=load
    core.B1Z1PickMulti._create_extra=extra
    ev.evaluate=evaluate
    ev.main()
