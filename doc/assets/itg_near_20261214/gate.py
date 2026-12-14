"""Evaluation-only one-step deferral. No change to training, dynamics or task scoring."""
import csv
import inspect
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
import eval_level03_multi as ev
sys.path.insert(0,str(Path.cwd().parent/'doc/assets/itg_weights_20261214'))
from probe import instrument

def calibrate(folder):
    rows=sorted(csv.DictReader((folder/'episodes.csv').open()),key=lambda r:int(r['env_id']))
    with np.load(folder/'trace_0.npz') as data:
        t,j=np.where(data['flags'][:,:,2])
        pre=data['x'][t,j,18]
    values={}
    for i,d in zip(j,pre):
        if rows[i]['success']=='True':
            values.setdefault(rows[i]['object'],[]).append(float(d))
    return {name:float(np.quantile(v,.90)) for name,v in values.items()}

def insert(src,before,extra):
    assert src.count(before)==1
    return src.replace(before,extra+'\n'+before)

if __name__=='__main__':
    import json
    config=Path(__file__).with_name('thresholds.txt')
    ev.cutoffs=json.loads(config.read_text())
    src=instrument(inspect.getsource(ev.evaluate))
    src=insert(src,'            for _ in range(raw.max_episode_length):','''
            assert not raw.stop_pick
            bounds=torch.tensor([cutoffs[k] for k in object_names], device=device)[ids % num_objects]
            delay_at=torch.full_like(ids,-1)
            ''')
    src=insert(src,'                old_parts = sums()', '''
                distance_before = raw.curr_dist
                defer = (~completed & ~closure & gripper_open & (delay_at < 0) &
                         (actions[:,6] < 0.) & (distance_before < .20) & (distance_before > bounds))
                actions = actions.clone()
                actions[defer,6] = raw.actions[defer,6].clamp(0.,1.)
                delay_at[defer] = steps
''')
    src=insert(src, '            if not bool(completed.all()):','''
            np.savetxt(args.output_dir / "defer.txt",delay_at.cpu().numpy(),fmt="%d")''')
    exec(compile(src,str(ev.__file__),'exec'),ev.__dict__)
    ev.main()
