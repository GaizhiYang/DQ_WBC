from pathlib import Path
import hashlib, json, sys
import yaml, numpy as np, pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
d=Path('DQ_high-level/DQ_teacher/d1-piper-pick-shapes45-ekf')
here=Path(sys.argv[1])
runs=dict(W='hybrid_wide_limit_v4',A='esra_aligned_v4',N='hybrid_wide_nearest_limit_v4',T='hybrid_wide_no_margin_limit_v4',P='hybrid_wide_no_pose_limit_v4')
all_rows=[]
for key,pattern in runs.items():
 r,=list(d.glob(pattern+'*s44'))
 meta=json.loads((r/'teacher_run.json').read_text()); a=meta['arguments']
 config=yaml.safe_load((r/meta['config_file']).read_text())['env'];asset=config['asset']
 assert asset['shapeBankSha256']==hashlib.sha256((Path('DQ_high-level')/asset['shapeBank']).read_bytes()).hexdigest()
 names=list(asset['asset_multi'])
 if key=='W': base=names
 assert names==base and len(names)==45
 tb=EventAccumulator(str(r),size_guidance={"scalars":0}).Reload()
 tags=tb.Tags()['scalars']; df=pd.DataFrame({tag:{i.step:i.value for i in tb.Scalars(tag)} for tag in tags})
 df.index.name='step';df.to_csv(here/(key+'tb.csv.gz'))
 print(key,df.shape,df.index.min(),df.index.max(),list(df.index[-4:]),df['SuccessRate / total'].tail(3).values,df['SuccessWindow / completed'].tail(3).values,flush=True)
 for name in names:
  wins=df['SuccessWindow / '+name+' / successes'];n=df['SuccessWindow / '+name+' / completed']
  assert np.allclose((wins/n).dropna(),df['SuccessRate / '+name].dropna())
  x=pd.DataFrame(dict(run=key,obj=name,n=n,w=wins,rate=100*wins/n,**{t.split('/')[1]:100*df[t] for t in tags if t.startswith('Grasp geometry/') and t.split('/')[-1]==name})).reset_index()
  all_rows.append(x.dropna(subset=['n']))
 assert np.allclose(df.filter(regex=r'^SuccessWindow / .+ / completed$').sum(axis=1).loc[df['SuccessWindow / completed'].notna()],df['SuccessWindow / completed'].dropna())
 assert np.allclose((df['SuccessWindow / successes']/df['SuccessWindow / completed']).dropna(),df['SuccessRate / total'].dropna())
 if key=='W': print([t for t in tags if 'Success' not in t and (not t.startswith("Grasp geometry/") or t.endswith('/all'))],flush=True)
pd.concat(all_rows).to_csv(here/'tb_obj.csv.gz',index=False)
