"""Export on-disk D1 teacher curves. Run with dqwbc Python; no training or simulator."""
import csv, hashlib, json, math, re, sys
from pathlib import Path
import numpy as np
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT/'DQ_high-level'/'DQ_teacher'
HARD = 'pitcher power_drill book_holder_3 lipton_tea sugar_box plate_holder phillips_screwdriver plastic_banana'.split()
def write(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1<<20), b''): h.update(chunk)
    return h.hexdigest()
def main(out):
    out.mkdir(exist_ok=True,parents=True)
    info,points,per_obj,valid,files=[],[],[],[],[]
    for meta in sorted(RUNS.glob('d1-*/**/teacher_run.json')):
        base=meta.parent
        saved=json.loads(meta.read_text())
        a=saved['arguments']
        cfgfile=base/saved['config_file']
        cfg=yaml.safe_load(cfgfile.read_text())
        e=cfg['env']
        r=cfg['reward']['scales']
        names=list(e['asset']['asset_multi'])
        events=sorted(base.glob('events.out*'))
        assert len(events)==1,base
        for file in [meta,cfgfile,*events]:
            files.append(dict(file=str(file.relative_to(ROOT)),sha256=digest(file)))
        log=EventAccumulator(str(events[0]),size_guidance={'scalars':0}).Reload()
        def scalar(k):
            if k not in log.Tags()['scalars']:return {}
            records=log.Scalars(k)
            values={row.step:row.value for row in records}
            assert len(values)==len(records), (k,base)
            return values
        rates={k:scalar('SuccessRate / '+k) for k in ['total',*names]}
        assert set(HARD)<=set(names) and len(names) in (30,45)
        axes=sorted(rates['total'])
        means=lambda ns,i:float(np.mean([rates[k][i] for k in ns])) if all(i in rates[k] for k in ns) else None
        extra={'priv_nonneg':'Margin / privileged nonnegative fraction','tau_mean':'Margin / privileged intercept time mean (s)',
               'entropy':'ESRA / attention entropy (normalized)','value_ev':'Value / Explained variance',
               'scale_reward':'Reward components / margin_shaping (mean)'}
        extra={k:scalar(t) for k,t in extra.items()}
        vals={t.split('validation ')[1]:scalar(t) for t in log.Tags()['scalars'] if t.startswith('Reach / validation ')}
        for i in sorted(vals.get('learned_mae',{})):
            valid.append(dict(run=base.name,step=i,**{k:vals[k].get(i) for k in
                ('pairs','learned_mae','analytic_mae','floor_mae','learned_bias','learned_above_label_fraction','learned_correlation',
                 'learned_mae_label_0_0.5s','learned_mae_label_0.5_1s','learned_mae_label_1_2s','learned_mae_label_2_3s','learned_mae_label_3_infs')}))
        for i in axes:
            points.append(dict(run=base.name,step=i,rolling=rates['total'][i],macro=means(names,i),hard8=means(HARD,i),
                               other=means([k for k in names if k not in HARD],i),
                               **{k:v.get(i) for k,v in extra.items()}))
        for k in names:
            per_obj.append(dict(run=base.name,object=k,hard8=int(k in HARD),**{
                'w'+str(hi):np.mean([v for i,v in rates[k].items() if lo<=i<=hi]) if axes and max(axes)>=hi and min(axes)<=lo else None
                for lo,hi in [(6480,7440),(19200,20160),(24000,25440),(25200,26400)]}))
        def first(level):
            return next((i for i in axes if rates['total'][i]>=level),None)
        info.append(dict(run=base.name,folder=base.parent.name,seed=a['seed'],objects=len(names),envs=e['numEnvs'],
            compact=e.get('compactTeacherObs',False),history=e.get('actorHistoryFrames'),ekf=e.get('posePrediction',{}).get('enabled'),
            estimator=e.get('margin',{}).get('reachModel'),goal=e.get('margin',{}).get('reachGoal','position'),
            encoder='set' if e.get('esra',{}).get('enabled') else 'GFM',privileged=e.get('esra',{}).get('privilegedCritic',False),
            supervision=e.get('esra',{}).get('supervision',False),camera=e.get('perception',{}).get('enabled',False),
            approaching=r.get('approaching'),base_approaching=r.get('base_approaching'),base_height=r.get('grasp_base_height'),
            alpha=r.get('margin_shaping'),potential=e.get('margin',{}).get('potential'),plan=saved.get('planned_timesteps'),
            stop_after=a.get('stop_after'),logged_to=max(axes) if axes else None,n_points=len(axes),
            ckpt_max=max([int(x.stem[6:]) for x in base.glob('checkpoints/agent_*.pt')] or [0]),first80=first(.8),first90=first(.9)))
    for file in ['data/asset/d1_shapes/inputs_v1.npz','data/low_model/policy.onnx','utils/margin_task.py','modules/reachability.py',
                 'eval_level03_multi.py','train_multistate_DQ_teacher.py','utils/pick_success.py','utils/table_motion.py']:
        path=ROOT/'DQ_high-level'/file
        files.append(dict(file=str(path.relative_to(ROOT)),sha256=digest(path)))
    write(out/'catalog.csv',info)
    write(out/'training.csv',points)
    write(out/'training_objects.csv',per_obj)
    write(out/'reach.csv',valid)
    write(out/'sources.csv',files)
    print(len(info),'runs,',len(points),'rolling snapshots,',len(valid),'validation points')
    for x in info:
        curve=[p for p in points if p['run']==x['run']]
        last=curve[-1]['step'] if curve else 0
        window=(24000,25440) if x['objects']==45 else (25200,26400) if last>=26400 else (last-960,last)
        group=[p for p in curve if window[0]<=p['step']<=window[1]]
        print(x['run'],last,x['first80'],x['first90'],window,[(round(100*np.mean([p[k] for p in group]),2) if group and all(p[k]!=None for p in group) else None) for k in ['rolling','macro','hard8','other']])
if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
