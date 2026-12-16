"""Frozen I30 and B30 actor substitutions, on the same I30 environment (simulation only).
Example invocation and interpretation in README.md and transfer_design.txt.
"""
import copy,csv,json,os
from pathlib import Path
from types import SimpleNamespace
import probe
from probe import ev,torch
from collect import NAMES,BASE30,ROOT,hashfile
CASES=('II','BB','IB','BI','Iwait','Bwait')
def copy_agent(agent,checkpoint):
    # ESRA inverts the state scaler inside its geometry branch. Retain both
    # normalizers separately, including that reference, when mixing actions.
    second=copy.deepcopy(agent.policy)
    scale=copy.deepcopy(agent._state_preprocessor)
    models=torch.load(checkpoint,map_location='cpu')
    second.load_state_dict(models['policy'],strict=True)
    scale.load_state_dict(models['state_preprocessor'],strict=True)
    second.attach_state_scaler(scale)
    second.eval()
    scale.eval()
    second.deterministic=True
    return second,scale
def run(trainer,names,plan,args):
    raw=trainer.env._env
    agent=trainer.agents
    assert not raw.stop_pick and raw.eval
    assert (ROOT/args.run_dir).resolve()==(BASE30/NAMES['I30']).resolve()
    assert int(args.checkpoint)==20000 and args.level03_preset is None
    other=BASE30/NAMES['B30']/'checkpoints'/'agent_20000.pt'
    agent.policy.deterministic=True
    agent.set_mode('eval')
    agent._state_preprocessor.eval()
    B,scale=copy_agent(agent,other)
    assert B._esra_scaler is scale and agent.policy._esra_scaler is agent._state_preprocessor
    assert B._esra_scaler is not agent.policy._esra_scaler
    before={k:v.clone() for k,v in scale.state_dict().items()}
    args.output_dir=Path(args.output_dir)
    cases=os.environ.get('ITG_TRANSFER',','.join(CASES)).split(',')
    standard_act=agent.act
    base_reset=trainer.env.reset
    base_step=trainer.env.step
    for case in cases:
        assert case in CASES
        print('TEST',case,flush=True)
        values=[]
        def reset():
            s=base_reset()
            device=raw.actions.device
            n=raw.num_envs
            values.append(SimpleNamespace(step=0,when=torch.zeros(n,device=device,dtype=torch.long),
                lifted=torch.zeros(n,device=device,dtype=torch.bool),live=torch.ones(n,device=device,dtype=torch.bool),
                gripdiff=torch.zeros(n,device=device),opp=torch.zeros(n,device=device),last=None))
            return s
        def pick(states,timestep,timesteps):
            A=standard_act(states,timestep,timesteps)[0]
            b=B.act({'states':scale(states)},role='policy')[0]
            assert A.shape==b.shape and A.shape[1]==9
            v=values[-1]
            v.step+=1
            m=A if case[0]=='I' else b
            grip=case[0] if case.endswith('wait') else case[1]
            g=A[:,6] if grip=='I' else b[:,6]
            actions=m.clone()
            actions[:,6]=g
            prev=raw.actions[:,6]
            pre=(raw.ee_pos-raw._cube_root_states[:,:3]).norm(dim=-1)
            trigger=(v.when==0)&v.live&~v.lifted&(prev>=0)&(g<0)&(pre<.2)
            v.when[trigger]=v.step
            if case.endswith('wait'):
                actions[trigger,6]=prev[trigger].clamp(0.,1.)
            v.gripdiff+=v.live*(A[:,6].clamp(-1,1)-b[:,6].clamp(-1,1)).abs()
            v.opp+=v.live*((A[:,6]<0)!=(b[:,6]<0))
            v.last=actions[:,6].clone()
            return (actions,None,{})
        def step(actions):
            r=base_step(actions)
            v=values[-1]
            # On the live subset ensure there is no additional stochastic
            # gripper transformation between the actor and the task.
            assert torch.equal(raw.actions[v.live,6].clamp(-1,1),v.last[v.live].clamp(-1,1))
            v.lifted|=raw.lifted_object.bool()
            v.live&=~(r[2].reshape(-1)|r[3].reshape(-1)).bool()
            return r
        trainer.env.reset,trainer.env.step=reset,step
        agent.act=pick
        with torch.no_grad():
            rows,facts=probe.measured(trainer,names,plan,args,'standard')
        assert all(torch.equal(t,scale.state_dict()[k]) for k,t in before.items())
        assert facts['deterministic_policy'] and facts['scalers_unchanged'] and not B.training
        assert len(values)==len(plan)
        for wave,v in enumerate(values):
            stacked=torch.stack([v.when.float(),v.gripdiff,v.opp],1).cpu().numpy()
            for r in rows:
                if r['wave']!=wave:continue
                when,diff,opp=stacked[r['env_id']]
                r.update(case=case,trigger_step=int(when),grip_disagreement=float(opp/r['steps']),
                         grip_mean_abs_difference=float(diff/r['steps']))
                assert when<=r['steps'] and opp<=r['steps']
        dest=args.output_dir/case
        dest.mkdir()
        with open(dest/'episodes.csv','w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
            writer.writeheader()
            writer.writerows(rows)
        info=dict(case=case,run=str(args.run_dir),checkpoint='20000',env=facts,
                  other=str(other.relative_to(BASE30.parents[2])),other_sha256=hashfile(other),
                  seed=args.seed,envs_per_object=args.envs_per_object,episodes_per_object=args.episodes_per_object,
                  objects=names,stop_pick=raw.stop_pick,host='I30',preset='Level03',scaler_B_unchanged=True,
                  physx=dict(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288))
        (dest/'design.json').write_text(json.dumps(info,indent=2))
        print('COMPLETE',case,len(rows),sum(r['success'] for r in rows),flush=True)
        agent.act=standard_act
        trainer.env.reset,trainer.env.step=base_reset,base_step
    return rows,facts
if __name__=='__main__':
    ev.evaluate=run
    ev.main()
