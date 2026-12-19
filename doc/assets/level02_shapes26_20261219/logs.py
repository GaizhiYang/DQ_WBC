"""Validate and align all four Shapes26 TensorBoard streams. From repository root, python .../logs.py."""
from pathlib import Path
import csv, json, hashlib
import numpy as np
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[2]/'DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf'
RUNS=dict(N='no_margin',D='current_distance',T='current_time',I='itg_pos')
ENDS={'N':23760,'D':19200,'T':30000,'I':30000}

def save(name, rows):
    with (HERE/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def flatten(d,prefix=''):
    for k,v in d.items():
        if isinstance(v,dict):
            yield from flatten(v,prefix+k+'.')
        else:
            yield prefix+k,v

def read():
    conf, curves, quality, objects, hashes = {}, {}, [], [], []
    metrics=dict(episode_steps='Episode / Total timesteps (mean)',physx='PhysX / failed environments per step',
                 tau='Margin / privileged intercept time mean (s)',ev='Value / Explained variance',
                 h0='ESRA / attention mass h0',h3='ESRA / attention mass h3',
                 entropy='ESRA / attention entropy (normalized)')
    metrics.update({k:'Reward components / '+k+' (mean)' for k in ('approaching','lifting','pick_up','margin_shaping')})
    for m,label in RUNS.items():
        folder=SOURCE/('esra_'+label+'_level02_shapes26_s44')
        meta=json.loads((folder/'teacher_run.json').read_text())
        cfg=yaml.safe_load((folder/meta['config_file']).read_text())
        conf[m]=dict(flatten({'run':meta,'cfg':cfg}))
        names=list(cfg['env']['asset']['asset_multi'])
        assert len(names)==26 and (not objects or objects==names)
        objects=names
        paths=list(folder.glob('events.out*'))
        assert len(paths)==1 and meta['arguments']['seed']==44
        for f in sorted(folder.rglob('*')):
            if f.is_file() and (f.parent in [folder,folder/'checkpoints']) and f.name!='best_agent.pt':
                hashes.append(dict(file=str(f.relative_to(SOURCE)),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        tb=EventAccumulator(str(paths[0]),size_guidance={'scalars':0},purge_orphaned_data=False).Reload()
        steps=np.arange(240,ENDS[m]+1,240)
        ns={}
        for tag in tb.Tags()['scalars']:
            ev=tb.Scalars(tag)
            vali=tag.startswith('Reach / validation ')
            np.testing.assert_array_equal([x.step for x in ev],steps[7::8] if vali else steps)
            ns[tag]=np.array([x.value for x in ev])
            assert np.isfinite(ns[tag]).all(),tag
        for j,s in enumerate(steps[7::8]):
            quality.append(dict(model=m,step=s,**{k[19:]:v[j] for k,v in ns.items() if k.startswith('Reach / validation ')}))
        rates,den,num=[np.column_stack([ns[p.format(o)] for o in names])
            for p in ['SuccessRate / {}','SuccessWindow / {} / completed','SuccessWindow / {} / successes']]
        assert (den>0).all() and (den.sum(1)==2600).all() and (ns['SuccessWindow / completed']==2600).all()
        np.testing.assert_allclose(rates,num/den,atol=1.e-7)
        total=num.sum(1)/2600
        np.testing.assert_allclose(total,ns['SuccessRate / total'],atol=1.e-7)
        np.testing.assert_array_equal(num.sum(1),ns['SuccessWindow / successes'])
        for k,tag in metrics.items():
            if tag not in ns: assert k=='margin_shaping' and m=='N'
        curves[m]=dict(step=steps,total=100*total,macro=100*rates.mean(1),rates=100*rates,
                       **{k:ns.get(tag,np.zeros(len(steps))) for k,tag in metrics.items()})
    diff=[dict(key=k,**{m:conf[m][k] for m in RUNS}) for k in conf['N']
          if len({str(conf[m][k]) for m in RUNS})>1]
    assert all(set(c)==set(conf['N']) for c in conf.values())
    save('input_hashes',hashes)
    save('config_diff',diff)
    save('reach',quality)
    save('curves',[dict(model=m,**{k:v[j] for k,v in x.items() if k!='rates'},**dict(zip(objects,x['rates'][j])))
                   for m,x in curves.items() for j in range(len(x['step']))])
    return curves,objects

def summarize(curves,objects):
    windows, paired, per, milestones=[],[],[],[]
    for m,x in curves.items():
        def first(th):
            ok=np.convolve((x['total']>=th).astype(int),np.ones(3),'valid')==3
            return x['step'][np.argmax(ok)] if ok.any() else None
        milestones.append(dict(model=m,last=ENDS[m],**{'first3_ge'+str(t):first(t) for t in range(50,86,5)}))
    # The last 5, 10 and 20 points check sensitivity to the smoothing window.
    for end in (9600,14400,19200,23760,24960,30000):
        for n in sorted({5,10,20,end//240}):
            sl=slice(end//240-n,end//240)
            meta=dict(start=end-240*(n-1),end=end,points=n)
            active=[m for m in RUNS if end<=ENDS[m]]
            means={}
            for m in active:
                x=curves[m]
                avg={k:v[sl].mean() for k,v in x.items() if k not in ('step','rates')}
                windows.append(dict(**meta,model=m,**avg))
                means[m]=x['rates'][sl].mean(0)
            if n==10:
                for j,o in enumerate(objects):
                    per.append(dict(**meta,object=o,**{m:means[m][j] if m in active else '' for m in RUNS}))
            for a,b in ('DN','TN','IN','TD','ID','IT'):
                if a in active and b in active:
                    delta=means[a]-means[b]
                    gap=curves[a]['total'][sl]-curves[b]['total'][sl]
                    paired.append(dict(**meta,contrast=a+'-'+b,total_pp=gap.mean(),macro_pp=delta.mean(),
                        median_object_pp=np.median(delta),won_objects=sum(delta>0),lost_objects=sum(delta<0),
                        won_times=sum(gap>0),lost_times=sum(gap<0)))
    save('windows',windows)
    save('deltas',paired)
    save('objects',per)
    save('milestones',milestones)
    for row in windows:
        if row['points'] in (10,80,99,125):
            print(row['end'],row['points'],row['model'],*(round(row[k],4) for k in ['total','macro','episode_steps','physx','tau','ev','margin_shaping']))
if __name__=='__main__':
    summarize(*read())
