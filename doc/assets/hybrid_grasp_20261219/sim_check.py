"""Isolated check using a fresh 52-env Level02 trainer and two real PPO updates.
No changes to training sources. Outputs are written to a new temporary directory.
"""
from pathlib import Path
import sys,os,json,tempfile
from argparse import Namespace
D=Path(__file__).resolve().parent
root=D.parents[2]/'DQ_high-level'
sys.path.insert(0,str(root))
os.chdir(root)
import train_multistate_DQ_teacher as tt
import torch
import utils.esra_ppo as ep
from hybrid import hybrid_class,HybridPPO,RolloutScaler,PACK
saved=root/'DQ_teacher/d1-piper-pick-shapes26-ekf/esra_current_time_level02_shapes26_s44'
config=json.loads((saved/'teacher_run.json').read_text())['arguments']
scratch=Path(tempfile.mkdtemp(prefix='d1_hybrid_',dir='/tmp'))
settings=dict(vars(tt.get_params([])))
settings.update(config)
settings.update(wandb=False,headless=True,num_envs=52,experiment_dir=str(scratch),
                cfg_file=str(saved/'DQ_teacher_d1_piper_shapes26.yaml'),
                wandb_name='smoke',stop_after=48,checkpoint=None,resume=False,debug=False)
tt.get_params=lambda argv: Namespace(**settings)
normal_load=tt.load_cfg
def small(path):
    cfg=normal_load(path)
    cfg['sim']['physx'].update(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288)
    return cfg
tt.load_cfg=small
Base=tt.Policy
tt.Policy=hybrid_class(Base)
class TestAgent(HybridPPO):
    def __init__(self,*args,**kwargs):
        assert kwargs['action_space'].shape[-1]==9
        kwargs.update(action_space=PACK)
        kwargs['cfg']['state_preprocessor']=RolloutScaler
        kwargs['cfg']['experiment'].update(write_interval=0,checkpoint_interval=0)
        super().__init__(*args,**kwargs)
ep.ESRAPPO=TestAgent

print('SCRATCH',scratch,flush=True)
trainer=tt.get_trainer(is_eval=False,argv=[])
env,agent=trainer.env,trainer.agents
assert isinstance(agent,TestAgent)
P=agent.policy
assert env._env.table_level=='Level02' and env._env.num_envs==52
assert env._env.cfg['env']['margin']['potential']=='current_time'
assert len(env._env.obj_list)==26
assert P.action_scaling=='normalized'
print('LAYOUT',P.esra_layout)
states,_=env.reset()
assert states.shape==(52,2172)
warm=int(os.getenv("WARM_STEPS","0"))
if warm:
    # Use existing teacher only to reach realistic states near the belt.
    # These transitions are never passed to the hybrid buffer.
    assert warm==25
    checkpoint=torch.load(saved/'checkpoints/agent_30000.pt',map_location=env.rl_device,weights_only=True)
    baseline=Base(env.observation_space,env.action_space,env.rl_device,1024,128,None,None,None,
                  deterministic=True,action_scaling="normalized",**tt.teacher_gfm_kwargs(env))
    baseline.to(env.rl_device)
    baseline.load_state_dict(checkpoint['policy'],strict=True)
    scale=ep.ESRAStateScaler(env.observation_space,unclipped=baseline.stacked_geometry_channels(),device=env.rl_device)
    scale.load_state_dict(checkpoint['state_preprocessor'])
    baseline.attach_state_scaler(scale)
    baseline.eval()
    with torch.no_grad():
        for k in range(warm):
            move=baseline.act({"states":scale(states)},role="policy")[0]
            states,_,term,trunc,_=env.step(move)
            if term.any() or trunc.any():
                states,_=env.reset()
    print("WARM_START",warm,"near",int((env._env.curr_dist<.20).sum()))
summary=[]
for t in range(48):
    agent.pre_interaction(t,48)
    with torch.no_grad():
        x=states.clone()
        a,lp,info=agent.act(states,t,48)
        assert a.shape==(52,9) and lp.shape==(52,1) and torch.isfinite(a).all() and torch.isfinite(lp).all()
        assert a.abs().max()<=1
        obs,reward,done,trunc,extra=env.step(a)
        agent.record_transition(x,a,reward,obs,done,trunc,extra,t,48)
        if done.any() or trunc.any():
            states,_=env.reset()
        else:
            states=obs
    verify=(t+1)%24==0
    if verify:
        with torch.no_grad():
            old=agent.memory.get_tensor_by_name('log_prob').reshape(-1,1)
            sample=agent.memory.get_tensor_by_name('actions').reshape(-1,PACK)
            raw=agent.memory.get_tensor_by_name('states').reshape(-1,2172)
            order=torch.randperm(len(raw),device=raw.device)
            packed=sample[order]
            new=P.act({'states':agent._state_preprocessor(raw[order]),'taken_actions':packed})[1]
            err=float(((new-old[order]).exp()-1).abs().max())
            print('REPLAY',t+1,err,'mode_counts',[(packed[:,0]==0).sum().item(),
                   ((packed[:,0]>0)&(packed[:,0]<31)).sum().item(),(packed[:,0]==31).sum().item()])
            assert err<1e-4
            if warm and t==23:
                assert ((packed[:,0]>0)&(packed[:,0]<31)).any() and (packed[:,0]==31).any()
            assert torch.isfinite(new).all()
            assert torch.equal(agent.memory.get_tensor_by_name('actions').reshape(-1,PACK)[order],packed)
            w=[P.esra_selector.score_out.weight,P.correction.weight]
            before=[v.detach().clone() for v in w]
    agent.post_interaction(t,48)
    if verify:
        changes=[float((v.detach()-b).abs().max()) for v,b in zip(w,before)]
        assert min(changes)>0 and all(torch.isfinite(v).all().item() for v in P.parameters())
        summary.append(dict(step=t+1,max_ratio_error=err,selection_change=changes[0],correction_change=changes[1]))
        print('UPDATED',summary[-1])
print('CHECK_OK',json.dumps(summary))

