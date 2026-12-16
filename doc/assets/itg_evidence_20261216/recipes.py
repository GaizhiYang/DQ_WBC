"""Resolve launcher output through utils/config.py. No GPU and no training.
Also compare saved YAML directly and list diffs. Run under dqwbc from any cwd.
"""
import os,shlex,subprocess,sys,json
from pathlib import Path
from collections.abc import Mapping
import yaml
D=Path(__file__).resolve().parent
DQ=D.parents[2]/'DQ_high-level'
sys.path.insert(0,str(DQ))
from utils import config
from collect import BASE30,BASE45,NAMES
from paired import save
def flat(d,path=''):
    if isinstance(d,Mapping):
        for k,v in d.items():yield from flat(v,(path+'.'+k).lstrip('.'))
    else:yield path,repr(d)
def read(n):
    path=(BASE30 if n.endswith('30') else BASE45)/NAMES[n]
    m=json.loads((path/'teacher_run.json').read_text())
    return dict(flat(yaml.safe_load((path/m['config_file']).read_text())))
def diff(a,b):
    return {k:(a.get(k,'absent'),b.get(k,'absent')) for k in sorted(set(a)|set(b)) if a.get(k)!=b.get(k)}
def main(out):
    out.mkdir(exist_ok=True,parents=True)
    rows,commands=[],[]
    for A,B in [('I45','C45'),('I30','B30')]:
        delta=diff(read(A),read(B))
        assert set(delta)==({'env.esra.enabled','env.esra.privilegedCritic','env.margin.online','env.margin.reachModel',
                'env.margin.reward','reward.scales.margin_shaping'} if A=='I45' else
                {'env.margin.reward','reward.scales.margin_shaping'}),delta
        for k,(x,y) in delta.items():rows.append(dict(A=A,B=B,key=k,A_value=x,B_value=y))
    save(out/'yaml_diff.csv',rows)
    os.chdir(DQ)
    f='--future_pose_horizons 0.30 0.60 0.90'
    t='--esra '+f+' --reach_model new:mlp --reach_online --reach_goal position'
    p=t+' --esra_privileged_critic'
    jobs={'ITG':('esra_itg_pos',p+' --margin_reward --margin_potential intercept'),
          'B':('esra_no_margin',p+' --no_margin_reward'),
          'NS':('esra_current_time',p+' --margin_reward --margin_potential current_time'),
          'DIST':('esra_current_distance',p+' --margin_reward --margin_potential current_distance'),
          'C':('gfm_ekf',f),'E':('esra_only','--esra '+f),'P':('esra_potential',t+' --margin_reward --margin_potential intercept')}
    for seed in (44,45,46):
        for name,(label,flags) in jobs.items():
            run=f'{label}_shapes45_s{seed}'
            env=dict(os.environ,OBJECTS='shapes',SEED=str(seed),TIMESTEPS='120000',NUM_ENVS='8192',RUN_NAME=run,PYTHON_BIN=sys.executable)
            cli=flags+' --stop_after 30000 --no-wandb'
            command=['bash','train_teacher_d1_piper_ekf.sh',*cli.split(),'--dry-run']
            q=subprocess.check_output(command,env=env,text=True)
            a=config.get_params(shlex.split(q.split('Command: ',1)[1])[2:])
            cfg=config.load_cfg(a.cfg_file)
            config.configure_teacher_experiment(cfg,a)
            pred=config.apply_pose_prediction_config(cfg,a)
            vel=config.apply_velocity_obs_config(cfg,a)
            vis=config.apply_perception_config(cfg,a)
            if a.critic_time_obs is not None:cfg['env']['criticTimeObs']=a.critic_time_obs
            config.apply_reward_options(cfg,a)
            m=config.apply_margin_config(cfg,a)
            config.validate_teacher_robot_config(cfg,a)
            e=config.apply_esra_config(cfg,a)
            q=cfg['env']
            scales=cfg['reward']['scales']
            objs=config.select_objects(q['asset']['asset_multi'],a.object_name)
            assert len(objs)==45 and q['compactTeacherObs'] and q['holdSteps']==10 and q['criticTimeObs']
            assert q['actorHistoryFrames']==q['criticHistoryFrames']==4 and pred['horizons']==[.3,.6,.9]
            assert not vis['enabled'] and not vel and not e['supervision'] and not e['privilegedActor']
            assert e['enabled']==(name!='C') and e['privilegedCritic']==(name not in ('C','E','P'))
            assert not m['tokens'] and m['online']==(name not in ('C','E')) and m['keepTracking']
            assert m['reward']==(name not in ('B','C','E')) and m['horizonCount']==16 and m['horizonStep']==.3
            assert m['potential']==dict(NS='current_time',DIST='current_distance').get(name,'intercept')
            assert (scales['approaching'],scales['base_approaching'],scales['grasp_base_height'])==(.5,.01,0.)
            assert a.sgs_mode=='disabled' and a.timesteps==120000 and a.num_envs==8192 and a.stop_after==30000 and a.seed==seed
            assert a.motion_level=='Level03' and a.wandb_name==run and not a.wandb and m['reachGoal']=='position'
            assert q['asset']['shapeBank'] and Path(q['asset']['shapeBank']).is_file()
            saved=read('I45')
            assert list(objs)==list(dict.fromkeys(k.split('.')[3] for k in saved if k.startswith('env.asset.asset_multi.')))
            commands.append(dict(group=name,seed=seed,run=run,already_exists=(BASE45/run).exists(),
               objects=len(objs),actor='set' if e['enabled'] else 'GFM',priv=e['privilegedCritic'],
               online=m['online'],T=m['reachModel'],alpha=scales['margin_shaping'],
               phi=m['potential'] if m['reward'] else 'off',command=f'OBJECTS=shapes SEED={seed} RUN_NAME={run} bash DQ_high-level/train_teacher_d1_piper_ekf.sh {cli}'))
    save(out/'recipes.csv',commands)
    print('Parsed',len(commands),'configurations. No training. Existing runs:',[r['run'] for r in commands if r['already_exists']])
if __name__=='__main__':main(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else D)
