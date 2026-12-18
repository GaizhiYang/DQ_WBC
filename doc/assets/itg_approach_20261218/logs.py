"""Read all local events from both pilot runs and audit window denominators."""
from pathlib import Path
import csv, os, json, hashlib, math, statistics as stats
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import yaml
here=Path(__file__).resolve().parent
root=here.parents[2]
base=root/'DQ_high-level/DQ_teacher/d1-piper-pick-shapes-ekf'
names={'G':'gfm_ekf_level02_shapes45_s44_2','I':'esra_itg_pos_level02_shapes45_s44_2'}
def save(name,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (here/name).open('w', newline='') as out:
        w=csv.DictWriter(out,keys);w.writeheader();w.writerows(rows)
def flatten(d,prefix=''):
    return {k:v for a,z in d.items() for k,v in (flatten(z,prefix+a+'.') if isinstance(z,dict) else {prefix+a:z}).items()}
def main():
    configs={};history={};objects=[];summary=[];sources=[];val=[];metrics=[]
    for m,run in names.items():
        path=base/run
        meta=json.loads((path/'teacher_run.json').read_text())
        cfg=yaml.safe_load((path/meta['config_file']).read_text())
        configs[m]=flatten(cfg)
        a=meta['arguments']
        assert a['motion_level']=='Level02' and a['num_envs']==8192 and a['seed']==44 and a['sgs_mode']=='disabled'
        assert a['future_pose_horizons']==[.3,.6,.9] and a['no_velocity_obs'] and a['actor_history_frames']==4
        events=list(path.glob('events.out*'));assert len(events)==1
        for f in events+[path/'teacher_run.json',path/meta['config_file']]+sorted(path.glob('checkpoints/agent_*.pt')):
            sources.append(dict(run=m,file=f.relative_to(root),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
        acc=EventAccumulator(str(events[0]),size_guidance={'scalars':0}).Reload()
        series={}
        for tag in acc.Tags()['scalars']:
            ss=acc.Scalars(tag)
            series[tag]={j.step:j.value for j in ss}
            assert len(ss)==len(series[tag]) and all(math.isfinite(j.value) for j in ss)
        steps=sorted(series['SuccessRate / total'])
        assert steps==list(range(240,steps[-1]+1,240))
        keys=list(cfg['env']['asset']['asset_multi'])
        assert len(keys)==45
        history[m]={}
        for step in steps:
            def value(k):return series[k][step]
            n=value('SuccessWindow / completed')
            success=value('SuccessWindow / successes')
            assert n==4500 and abs(value('SuccessRate / total')-success/n)<1e-6
            ns=ws=0;rates=[]
            for ob in keys:
                nn=value('SuccessWindow / '+ob+' / completed')
                nw=value('SuccessWindow / '+ob+' / successes')
                assert nn and abs(value('SuccessRate / '+ob)-nw/nn)<1e-6
                ns+=nn;ws+=nw;rates.append(nw/nn)
                objects.append(dict(model=m,step=step,object=ob,completed=int(nn),won=int(nw),success_rate=nw/nn))
            assert ns==n and ws==success
            info=dict(model=m,step=step,n=int(n),won=int(success),total=success/n,macro=stats.mean(rates))
            info.update({k:v.get(step) for k,v in series.items() if not k.startswith(('SuccessRate','SuccessWindow'))})
            history[m][step]=info
            metrics.append(info)
            if info.get('Reach / validation pairs'):val.append({k:v for k,v in info.items() if k.startswith('Reach / validation ') or k=='step'})
        print(m,'last',steps[-1],history[m][steps[-1]]['total'], 'nTags',len(series))
    diff=[dict(key=k,G=v,I=configs['I'][k]) for k,v in configs['G'].items() if configs['I'][k]!=v]
    assert set(configs['G'])==set(configs['I']) and len(diff)==6
    both=sorted(history['G'].keys() & history['I'].keys())
    for m,h in history.items():
        def avg(field,steps):return stats.mean(h[s][field] for s in steps if h[s].get(field)!=None)
        def threshold(p):return next((s for s in both if s+480<=both[-1] and all(h[s+j]['total']>=p for j in (0,240,480))),None)
        summary.append(dict(model=m,common_last=both[-1],last10=avg('total',both[-10:]),last10_macro=avg('macro',both[-10:]),all_shared_mean=avg('total',both),step_3x_50=threshold(.5),step_3x_40=threshold(.4),
                            step_3x_30=threshold(.3),via10=h[10080]['total'],via15=h[14880]['total'],latest=max(h),latest_rate=h[max(h)]['total']))
        print(summary[-1])
        for f in ('PhysX / failed environments per step','ESRA / attention entropy (normalized)','Reach / validation learned_mae','Reach / validation analytic_mae','Reach / validation learned_bias','Episode / Total timesteps (mean)','Value / Explained variance','Margin / privileged intercept time mean (s)','Action saturation / base_vx','Action saturation / base_wz','Reward components / margin_shaping (mean)'):
            if f in h[both[-1]]:print(f,round(avg(f,both[-10:]),5))
    print('I>G',sum(history['I'][s]['total']>history['G'][s]['total'] for s in both),'of',len(both))
    save('events.csv',metrics);save('window.csv',summary); save('training_objects.csv',objects)
    save('config_diff.csv',diff);save('sources.csv',sources);save('T_validation.csv',val)
if __name__=='__main__':main()
