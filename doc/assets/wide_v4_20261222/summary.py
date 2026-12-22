"""Check train windows, produce per-object scorecard and matched differences."""
from pathlib import Path
import numpy as np,pandas as pd,sys,re
w=Path(sys.argv[1]); out=Path(__file__).resolve().parent
df=pd.read_csv(w/'tb_obj.csv.gz')
evals={k:pd.read_csv(out/(k+'.csv.gz')) for k in 'WANTPDR' if (out/(k+'.csv.gz')).is_file()}
ref=evals['W']
labels=pd.read_csv(out.parent/'d1_shapes45_grasps_v4/poses.csv').groupby('object').agg(label=('label','first'),bank_top=('top_grasp','sum'))
def bank(name):
 return pd.read_csv(out.parent/'xdown_mix_20261221'/(name+'_v4.csv')).query("bank=='v4'").set_index('object')
score=labels.join(bank('physics').pass3).join(bank('fresh').none5)
curves=[]; summaries=[]; perf=[];byobj=[];pairs=[]
for k,a in evals.items():
 assert (ref.object==a.object).all() and np.allclose(ref.belt_vy_mps,a.belt_vy_mps,atol=1e-7)
 if k not in 'DR':
  train=pd.read_csv(w/(k+'tb.csv.gz')).set_index('step')
  r=df[df.run==k];groups=r.groupby('step')
  assert groups.size().eq(45).all() and (groups.n.sum()==4500).all()
  np.testing.assert_allclose(groups.w.sum()/4500,train['SuccessRate / total'])
  assert np.array_equal(train.index,np.arange(240,train.index.max()+1,240))
  curve=train[['SuccessRate / total','Episode / Total timesteps (mean)','PhysX / failed environments per step','Reward components / approaching (mean)']].copy()
  for name in train:
   if name.startswith('Hybrid grasp / ') or (name.startswith('Grasp geometry/') and name.endswith('/all')):curve[name]=train[name]
  curve['macro_pct']=groups.rate.mean();curve['run']=k
  curves.append(curve.reset_index())
  for end in sorted(set([7200,14880,18480,24960,int(train.index.max())])):
   if end>train.index.max():continue
   piece=curve.loc[:end].tail(10)
   summaries.append(dict(run=k,start=piece.index.min(),end=end,**piece.drop(columns='run').mean().to_dict()))
  r=r[r.step.between(22800,24960) if k!='P' else r.step.between(16320,18480)].groupby('obj').mean(numeric_only=True)
  score[k+'_train_pct']=r.rate
  if k=='W':score=score.join(r[['candidate top at lock','target top at lock','top at close','arm near','arm near pre','arm near post','J5 near']].add_prefix('tb_W_pct_'))
 def md(x):return x.dropna().median() if x.notna().any() else np.nan
 def metrics(x):
  return dict(n=len(x),wins=x.success.sum(),pct=100*x.success.mean(),reach30=x.reach30.sum(),closed=x.closure_found.sum(),lift=x.ever_lifted.sum(),lost=x.lost_hold.sum(),top=x.top.sum(),top_pct=x.top.mean()*100,hit=x.chassis_collision.sum(),fall=x.object_fell.sum(),near_s=x.near_s.mean(),j5_s=x.j5_s.mean(),near_pct=100*x.near_s.sum()/x.seconds.sum(),long_near=(x.near_s.round(6)>=1).sum(),stable_clear=x.stable_clear.sum(),mean_seconds=x.seconds.mean(),mean_close_s=x.closure_s.mean(),med_down=md(x.down_deg),med_tip=md(x.tip_deg),med_z_cm=md(x.dz_cm),med_xy_cm=md(x.horizontal_cm),med_speed_mps=md(x.closure_rel_speed_mps),med_short_angle=md(x.jaw_short_deg),**({} if 'post' not in x else dict(post=x.post.sum(),pre_near_s=x.pre_near_s.mean(),post_near_s=x.post_near_s.mean(),med_axis_error_enter=md(x.axis_error_enter))))
 perf.append(dict(run=k,**metrics(a)))
 summary=pd.DataFrame([dict(object=o,model=k,**metrics(x)) for o,x in a.groupby('object')]).set_index('object')
 byobj.append(summary)
 score[k+'_wins']=summary.wins
 if k in 'WA':score=score.join(summary[['near_s','top_pct','med_z_cm','med_down','hit','closed','lift']].add_prefix(k+'_'))
 if k in 'ANT':
  delta=(ref.success.astype(int)-a.success.astype(int)).values.reshape(-1,45)
  rng=np.random.default_rng(1222)
  # Re-sample slots per object. Also separately re-sample all 45 object groups.
  draws=[]
  for j in range(100):
   ii=rng.integers(len(delta),size=(100,*delta.shape))
   draws.extend(delta[ii,np.arange(45)].mean((1,2))*100)
  obj=rng.choice(delta.mean(0),size=(10000,45)).mean(1)*100
  pairs.append(dict(vs=k,pp=delta.mean()*100,w_only=(delta>0).sum(),other_only=(delta<0).sum(),obj_win=(delta.sum(0)>0).sum(),obj_loss=(delta.sum(0)<0).sum(),scene_low=np.percentile(draws,2.5),scene_high=np.percentile(draws,97.5),obj_low=np.percentile(obj,2.5),obj_high=np.percentile(obj,97.5)))
 # A PhysX warning on an idle slot after its first completed episode is not a failure of that episode.
 log=w/(k+'.log')
 if log.exists():
  for step,ids in re.findall(r'\[PhysX\].*?env_step=(\d+).*?env=\[([^\]]+)\]',log.read_text()):
   for idx in map(int,ids.split(',')):
    print('physics',k,idx,int(step)-(15000 if k=='P' else 25000),a.steps[idx],a.outcome[idx])
score['W_minus_A_pp']=100*(score.W_wins-score.A_wins)/40
score['W_minus_A_train_pp']=score.W_train_pct-score.A_train_pct
score=score.sort_values('W_minus_A_pp',ascending=False)
for name,table in [('objects',score.reset_index()),('eval',pd.DataFrame(perf)),('episodes_by_object',pd.concat(byobj).reset_index()),('pairs',pd.DataFrame(pairs)),('train',pd.concat(curves)),('windows',pd.DataFrame(summaries))]:
 table.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.6g')
print(pd.DataFrame(perf).round(3).to_string(index=False))
print(pd.DataFrame(pairs).round(3).to_string(index=False))
print('bank pass3 correlation',score.W_train_pct.corr(score.pass3))
lines=['# 45 件物体的训练和固定权重对照','',
 '[返回完整分析](../../Level02_WideV4_五组实验与修正评分_20261222.md)　·　[下载明细](objects.csv)','',
 '训练列为 22,800 至 24,960 步的平均抓稳率。评估列为 25,000 步固定权重，在相同 40 个场景中抓稳的次数。净增为 Wide 减 ESRA。贴限列为每回合累计秒数的平均值。去位姿修正组只有 15,000 步编号权重，所有物体均为 0/40。','',
 '| 物体 | Wide 训练 | ESRA 训练 | Wide | ESRA | 净增 | 最近候选 | 去时间塑形 | Wide 贴限秒 | ESRA 贴限秒 |',
 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for obj,rr in score.iterrows():
 lines.append(f"| {rr.label}（{obj}） | {rr.W_train_pct:.1f}% | {rr.A_train_pct:.1f}% | {rr.W_wins} | {rr.A_wins} | {int(rr.W_wins-rr.A_wins):+d} | {rr.N_wins} | {rr.T_wins} | {rr.W_near_s:.2f} | {rr.A_near_s:.2f} |")
(out/'objects.md').write_text('\n'.join(lines)+'\n')
