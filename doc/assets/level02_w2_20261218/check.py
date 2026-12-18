"""Check previewed flags without creating a trainer."""
import shlex,subprocess,sys,os
from pathlib import Path
D=Path(__file__).resolve().parent
os.chdir(D.parents[2]/'DQ_high-level')
sys.path.insert(0,os.getcwd())
from utils import config
for seed in (44,45,46):
    for k,w in {'W1':1,'W2':2,'NOW':2,'DIST':2,'B':0,'E':0,'G':0}.items():
        output=subprocess.check_output(['bash',str(D/'run.sh'),k,str(seed)],text=True)
        a=config.get_params(shlex.split(output.split('Command: ')[1])[2:])
        cfg=config.load_cfg(a.cfg_file)
        assert a.seed==seed and a.motion_level=='Level02' and a.num_envs==8192 and a.stop_after==30000
        assert a.future_pose_horizons==[.30,.60,.90] and a.timesteps==120000
        assert len(cfg['env']['asset']['asset_multi'])==45
        s=config.apply_margin_config(cfg,a)
        scales=cfg['reward']['scales']
        assert scales['margin_shaping']==w and scales['approaching']==.5
        assert s['potential']=={'NOW':'current_time','DIST':'current_distance'}.get(k,'intercept')
        assert bool(a.esra_privileged_critic)==(k not in ('G','E'))
        assert bool(a.esra)==(k!='G')
        print(a.wandb_name,s['potential'],w,scales['approaching'])

