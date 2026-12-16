"""Extract a compact record of an isolated 24-step launch and reload. No training."""
import sys,re,math,csv,json
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from collect import hashfile,HERE,ROOT

def capture(source):
    run=source/'smoke_runs/smoke_SOFT4_s44'
    config=json.loads((run/'itg_variant.json').read_text())
    assert config['smoke'] and config['group']=='SOFT4'
    for name,sha in config['sha256'].items():assert hashfile(ROOT/name)==sha
    event,=run.glob('events.out.*')
    a=EventAccumulator(str(event)).Reload()
    values={}
    for key in ['Reward components / margin_shaping (mean)','Reach / loss','Loss / Policy loss','Loss / Value loss']:
        z=a.Scalars(key)[-1]
        assert z.step==24 and math.isfinite(z.value)
        values[key]=z.value
    logs={}
    for name in ('smoke','smoke_eval'):
        f=source/(name+'.log')
        txt=f.read_text(errors='replace')
        assert re.findall(r'^\s*Exit status: (\d+)',txt,re.M)==['0']
        assert not re.search(r'(?i)Traceback|contact.*overflow|buffer.*overflow|out of memory|illegal memory access|dropped contacts|CUDA error',txt)
        logs[name]=dict(exit_code=0,log_sha256=hashfile(f),
                        schedule_warning_count=txt.count('Cannot load the esra_schedule module'),
                        peak_kb=int(re.search(r'Maximum resident set size \(kbytes\): (\d+)',txt)[1]))
    assert 'COMPLETE standard 45 0' in txt
    dest=source/'smoke_eval/standard'
    rows=list(csv.DictReader((dest/'episodes.csv').open()))
    info=json.loads((dest/'design.json').read_text())
    assert info['env']['scalers_unchanged'] and info['env']['hold_steps']==10
    assert info['checkpoint']=='24' and Path(info['run'])==run and info['seed']==17253
    assert len(rows)==len(set(r['object'] for r in rows))==45 and all(r['success']=='False' for r in rows)
    files=[event,run/'checkpoints/agent_24.pt',run/'reach_model_final.pt',run/'teacher_run.json',run/'itg_variant.json',
           run/'DQ_teacher_d1_piper_shapes.yaml',dest/'episodes.csv',dest/'design.json']
    data=dict(description='Isolated smoke test only. Not a trained policy comparison.',
              group='SOFT4',train_seed=44,train_envs=90,step=24,physx=config['smoke_physx'],
              scalars=values,eval_seed=info['seed'],eval=info['env'],episodes=45,success=0,
              logs=logs,artifacts_sha256={str(f.relative_to(source)):hashfile(f) for f in files},
              source_sha256=config['sha256'])
    (HERE/'smoke_receipt.txt').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':capture(Path(sys.argv[1]).resolve())
