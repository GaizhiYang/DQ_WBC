"""Verify the parsed next.sh configurations without creating environments."""
import subprocess, os, shlex, sys
from pathlib import Path
here=Path(__file__).resolve().parent
path=here.parents[2]/'DQ_high-level'
os.chdir(path)
sys.path.insert(0,str(path))
from utils import config as c
from utils.config import get_params
def flatten(d,prefix=''):
    return {k:v for a,z in d.items() for k,v in (flatten(z,prefix+a+'.') if isinstance(z,dict) else {prefix+a:z}).items()}
def resolve(name,seed):
    line=subprocess.check_output(['bash',str(here/'next.sh'),name,str(seed),'--dry-run'],text=True)
    argv=shlex.split(line.split('Command: ')[-1].strip())
    assert argv[1]=='train_multistate_DQ_teacher.py'
    a=get_params(argv[2:])
    a.eval=False
    cfg=c.load_cfg(a.cfg_file);env=cfg['env']
    env['totalTimesteps']=a.timesteps
    c.configure_teacher_experiment(cfg,a)
    c.apply_pose_prediction_config(cfg,a);c.apply_velocity_obs_config(cfg,a);c.apply_perception_config(cfg,a)
    env['criticTimeObs']=a.critic_time_obs
    c.apply_reward_options(cfg,a);c.apply_margin_config(cfg,a)
    c.validate_teacher_robot_config(cfg,a);c.apply_esra_config(cfg,a)
    c.apply_action_scaling_config(cfg,a);c.apply_ee_delta_limits(cfg)
    assert a.seed==seed and a.stop_after==30000 and a.timesteps==120000 and a.num_envs==8192
    assert env['D1_bench_task_level']=='Level02' and env['actorHistoryFrames']==env['criticHistoryFrames']==4
    assert len(env['asset']['asset_multi'])==45 and a.object_name=='all'
    assert a.no_velocity_obs and a.sgs_mode=='disabled' and a.future_pose_horizons==[.3,.6,.9] and not a.wandb
    assert c.level02_conveyor_config(env)['width']==.3
    return flatten(cfg)
for seed in [44,45,46]:
    x=resolve('ITG',seed)
    assert x['env.esra.enabled'] and x['env.esra.privilegedCritic'] and x['env.margin.keepTracking']
    assert x['env.margin.reward'] and x['env.margin.potential']=='intercept' and x['env.margin.online']
    for case,expected in [('B',{'env.margin.reward','reward.scales.margin_shaping'}),
                          ('E',{'env.esra.privilegedCritic','env.margin.reward','env.margin.reachModel','env.margin.online','reward.scales.margin_shaping'}),
                          ('A',{'env.esra.enabled'}),
                          ('R',{'env.esra.privilegedCritic'}),
                          ('N',{'env.esra.privilegedCritic','env.margin.reward','reward.scales.margin_shaping'}),
                          ('NS',{'env.margin.potential'}),('DIST',{'env.margin.potential'}),
                          ('SLOPE',{'env.margin.potential','reward.scales.margin_shaping'}),
                          ('GFM',{'env.esra.enabled','env.esra.privilegedCritic','env.margin.reward',
                                  'env.margin.reachModel','env.margin.online','reward.scales.margin_shaping'}),
                          ('ANALYTIC',{'env.margin.reachModel','env.margin.online'})]:
        y=resolve(case,seed)
        assert set(y)==set(x)
        delta={k:y[k] for k in y if x[k]!=y[k]}
        print(seed,case,delta)
        assert set(delta)==expected
    if 'one_step' in c.MARGIN_POTENTIALS:
        for case,kind in [('ONE','one_step'),('D43','distance_043'),('FIX','fixed_09')]:
            y=resolve(case,seed)
            assert set(y)==set(x)
            assert {k:y[k] for k in y if x[k]!=y[k]}=={'env.margin.potential':kind}
            print(seed,case,kind)
print('OK:',42 if 'one_step' in c.MARGIN_POTENTIALS else 33,'launcher/configuration checks. No training started.')

