"""Read archived TB windows and verify counts against the individual scalar tags."""
from pathlib import Path
import hashlib, json
import yaml
import pandas as pd
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / 'DQ_high-level'
KEYS = dict(steps='Episode / Total timesteps (mean)', reward='Reward / Total reward (mean)',
            physx='PhysX / failed environments per step',
            mm='Hybrid grasp / translation mm', deg='Hybrid grasp / rotation deg',
            horizon='Hybrid grasp / chosen horizon s', retreat='Hybrid grasp / standoff mm',
            locked='Hybrid grasp / locked fraction', post='Hybrid grasp / post close fraction')
frames, objects, summaries = [], [], []
names = {}
for model in ('w2', 'a2', 'w3', 'a3'):
    n, bank = (26, 'v2') if model[1] == '2' else (45, 'v3_xdown')
    prefix = 'hybrid_wide' if model[0] == 'w' else 'esra_aligned'
    run = ROOT / 'DQ_teacher' / f'd1-piper-pick-shapes{n}-ekf' / f'{prefix}_{bank}_current_time_level02_shapes{n}_s44'
    meta = json.loads((run/'teacher_run.json').read_text())
    args = meta['arguments']
    assert (args['seed'], args['num_envs'], args['motion_level'], args['success_mode']) == (44, 8192, 'Level02', 'hold')
    cfg = yaml.safe_load((run/meta['config_file']).read_text())['env']
    a = cfg['asset']
    assert a['shapeBankSha256'] == hashlib.sha256((ROOT/a['shapeBank']).read_bytes()).hexdigest()
    items = names[model] = list(a['asset_multi'])
    assert len(items) == n and items[:26] == names['w2']
    tb = EventAccumulator(str(run), size_guidance={'scalars': 0}).Reload()
    tags = tb.Tags()['scalars']
    steps = np.array([x.step for x in tb.Scalars('SuccessWindow / completed')])
    np.testing.assert_array_equal(steps, np.arange(240, steps[-1]+1, 240))
    def data(tag):
        v = tb.Scalars(tag)
        np.testing.assert_array_equal([x.step for x in v], steps)
        return np.array([x.value for x in v])
    wins, counts = [np.stack([data(f'SuccessWindow / {name} / {key}') for name in items], 1)
                    for key in ('successes','completed')]
    for key, mat in [('successes', wins), ('completed', counts)]:
        np.testing.assert_array_equal(mat.sum(1), data('SuccessWindow / '+key))
    assert (counts.sum(1)==n*100).all() and (counts>0).all()
    rate = wins/counts
    np.testing.assert_allclose(rate, np.stack([data('SuccessRate / '+k) for k in items], 1))
    total = wins.sum(1)/counts.sum(1)
    np.testing.assert_allclose(total, data('SuccessRate / total'))
    df = pd.DataFrame(dict(model=model, step=steps, macro=rate.mean(1)*100, total=100*total,
                           common=100*rate[:,:26].mean(1), added=100*rate[:,26:].mean(1) if n==45 else np.nan,
                           **{k:data(tag) for k, tag in KEYS.items() if tag in tags}))
    frames.append(df)
    objects.append(pd.DataFrame(dict(model=model,step=steps.repeat(n),object=np.tile(items,len(steps)),
                  completed=counts.ravel().astype(int),wins=wins.ravel().astype(int),rate_pct=100*rate.ravel())))
    for end in (7200, 15000, 20000, 25000, 25962, 30000):
        if end > steps[-1]: continue
        chunk = df[df.step<=end].tail(10)
        summaries.append(dict(model=model, cutoff=end, first=chunk.step.min(), last=chunk.step.max(),
                              **chunk.drop(columns=['model','step']).mean().to_dict()))
    print(model, 'last step', steps[-1], 'window', counts[-1].sum(), 'last total/macro', total[-1], rate[-1].mean())
assert names['w3'] == names['a3']
for name, frame in [('training',pd.concat(frames)), ('training_objects',pd.concat(objects)), ('windows',pd.DataFrame(summaries))]:
    frame.to_csv(HERE/f'{name}.csv',index=False,float_format='%.7g')
s = pd.DataFrame(summaries)
print(s[s.cutoff.isin([15000,25962,30000])].round(3).to_string(index=False))
