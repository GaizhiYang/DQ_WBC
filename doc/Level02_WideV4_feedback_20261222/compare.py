"""Aggregate verified episode records from both seeds and pair within object and scene."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
names=pd.read_csv(out.parent/'assets/wide_v4_20261222/objects.csv').set_index("object").label
groups={"全部":list(names.index),"四种长盒":["lipton_tea","sugar_box","pudding_box","toothpaste_1"],
        "茶盒与白糖盒":["lipton_tea","sugar_box"],"三种高瓶":["bleach_cleanser","blue_moon","magic_clean"],
        "两种盘子":["grey_plate","square_plate_1"],"三种碗":["bowl","doraemon_bowl","green_bowl"],
        "书立":["book_holder_3"],"电钻":["power_drill"],"水壶":["pitcher"],"扑克牌":["poker_1"],
        "驱蚊剂":["repellent"],"迷你羊角锤":["mini_claw_hammer_1"]}
seeds=sys.argv[1:] or ["42201","42202"]
def load(seed):
    keys=["W","F","Zero"]+(["NoJ","NoR","F20"] if seed=="42201" else [])
    return {k:pd.read_csv(out/seed/(k+'.csv.gz')) for k in keys}
sets={s:load(s) for s in seeds}
if len(seeds)>1:
    assert not np.allclose(sets[seeds[0]]["W"].d0,sets[seeds[1]]["W"].d0)
    sets["pooled"]={k:pd.concat([g[k] for g in sets.values()],ignore_index=True) for k in ("W","F","Zero")}
def med(x):
    return x.dropna().median() if x.notna().any() else np.nan
def metrics(a):
    return dict(n=len(a),wins=a.success.sum(),success_pct=100*a.success.mean(),lift=a.ever_lifted.sum(),
        lost=a.lost_hold.sum(),no_lift=a.no_lift.sum(),hit=a.chassis_collision.sum(),
        closed=a.closure_found.sum(),top=a.top.sum(),top_pct=100*a.top.mean(),
        down_med=med(a.down_deg),tilt=a.tilted30.sum(),peak_gt30=a.tilt_peak_deg.gt(30).sum(),
        peak_n=a.tilt_peak_deg.count(),closure_s=a.closure_s.mean(),sec=a.seconds.mean(),
        near_s=a.near_s.mean(),j5_s=a.j5_s.mean(),pre_near_s=a.pre_near_s.mean(),post_near_s=a.post_near_s.mean(),
        free_near_s=a.free_near_s.mean(),locked_near_s=a.locked_near_s.mean(),near_pct=100*a.near_s.sum()/a.seconds.sum(),
        near_p90_s=a.near_s.quantile(.9),any_near=a.near_s.gt(0).sum(),long_near=a.under_5_s.ge(1).sum(),
        two_s=a.under_5_s.ge(2).sum(),clear=a.stable_clear.sum(),clear_pct=100*a.stable_clear.mean(),
        never_near_success=(a.success & (a.near_s==0)).sum(),
        near_enter_pct=a.near_enter.mean()*100,post=a.post.sum(),saturation_pct=100*a.enter_sat.mean(),
        axis_error=med(a.axis_error_enter),target_top=a.target_enter.le(30).sum(),
        candidate_top=a.candidate_enter.le(30).sum(),actual_top=a.actual_enter.le(30).sum(),
        jaw_short_deg=med(a.jaw_short_deg),xy_cm=med(a.horizontal_cm),z_cm=med(a.dz_cm),
        speed_mps=med(a.closure_rel_speed_mps),arm_cost_s=a.arm_cost_s.mean())
def paired(f,b,field):
    x=f[field].to_numpy(dtype=float)-b[field].to_numpy(dtype=float)
    assert (f[["seed","env_id","object","belt_vy_mps"]]==b[["seed","env_id","object","belt_vy_mps"]]).all().all()
    ns=len(f)//1800
    assert np.array_equal(np.tile(f.object.to_numpy()[:45],ns*40),f.object.to_numpy())
    delta=x.reshape(ns,40,45)
    rng=np.random.default_rng(1222)
    scale=1 if field=='near_s' else 100
    draws=[]
    for _ in range(100):
        ix=rng.integers(0,40,size=(100,*delta.shape))
        boot=delta[np.arange(ns)[None,:,None,None],ix,np.arange(45)]
        draws.extend(boot.mean(axis=(1,2,3))*scale)
    obj=delta.mean(axis=(0,1))
    obj_draw=rng.choice(obj,size=(10000,45)).mean(1)*scale
    return dict(metric=field,diff=scale*x.mean(),scene_lo=np.percentile(draws,2.5),scene_hi=np.percentile(draws,97.5),
                object_lo=np.percentile(obj_draw,2.5),object_hi=np.percentile(obj_draw,97.5),
                pos=(x>0).sum(),neg=(x<0).sum(),obj_pos=(obj>0).sum(),obj_neg=(obj<0).sum())
rows=[];pairs=[];thresh=[];obj=[];checks=[]
for s,case in sets.items():
    f=case["F"]
    for key,a in case.items():
        for g,objs in groups.items():
            rows.append(dict(batch=s,model=key,group=g,**metrics(a[a.object.isin(objs)])))
        if key!="F":
            for field in ["success","stable_clear","near_s"] if key in ("W","Zero") else ["success"]:
                pairs.append(dict(batch=s,contrast="F-"+key,**paired(f,a,field)))
        for d in [1,2,3,5,10]:
            col=a[f"under_{d}_s"]
            thresh.append(dict(batch=s,model=key,degrees=d,n=len(a),mean_s=col.mean(),any_near=(col>0).sum(),
                               at_least_one_s=(col>=1.).sum(),stable_and_never_near=(a.success & col.eq(0)).sum()))
        if key in ["W","F"]:
            w=case["W"]
            for cond,mask in {"both_top":w.top.eq(1)&f.top.eq(1),"both_success":w.success&f.success}.items():
                checks.append(dict(batch=s,model=key,pair=cond,**metrics(a[mask])))
        if key in ("W","F","Zero"):
            for name,g in a.groupby("object"):
                obj.append(dict(batch=s,model=key,object=name,label=names[name],**metrics(g)))
for fn,table in (("groups",rows),("paired",pairs),("thresholds",thresh),("per_object",obj),("matched",checks)):
    pd.DataFrame(table).to_csv(out/(fn+".csv"),index=False,encoding="utf-8-sig",float_format="%.9g")
r=pd.DataFrame(rows)
print(r[r.group=="全部"][["batch","model","wins","success_pct","near_s","any_near","long_near","clear","never_near_success","hit","closed","top_pct"]].round(3).to_string(index=False))
print(pd.DataFrame(pairs).query("metric=='success'").round(3).to_string(index=False))
tr=pd.read_csv(out/'train_objects.csv.gz')
tr=tr[tr.step.between(22800,24960)].groupby(["object","run"]).train_pct.mean().unstack()
def wide(rows):
    case=rows[rows.batch==list(sets)[-1]]
    return {k:case[case.model==k].set_index("object") for k in ("W","F","Zero")}
by=wide(pd.DataFrame(obj))
score=names.to_frame().join(tr.add_prefix('train_'))
for key,x in by.items():
    score=score.join(x[["wins","near_s","clear","top_pct","hit","lift","closed","any_near","axis_error","z_cm","speed_mps"]].add_prefix(key+"_"))
score['net']=score.F_wins-score.W_wins
score['train_pp']=score.train_F-score.train_W
score=score.sort_values(["net","train_pp"],ascending=False)
score.to_csv(out/"objects.csv",encoding='utf-8-sig',float_format='%.7g')
n=len(seeds)*40
lines=["# 45 种物体逐项对照","","[回到分析](README.md)　·　[详细表格](objects.csv)　·　[按评估种子展开](per_object.csv)","",
       f"原版与反馈版都用 25k 权重。每件各 {n} 个相同场景。训练列是 22,800 到 24,960 步的平均抓稳率。其余列为固定权重回放。箭头从原版指向反馈版。",
       "","贴限按六个臂关节中任一关节余量小于 5° 计。俯抓率只统计出现首次近距闭爪的回合。末列用反馈版权重，推理时五个输入都置零。",
       "","| 物体 | 训练抓稳率 % | 抓稳次数 | 净增 | 贴限秒/回合 | 抓稳且贴限 < 1 秒 | 俯抓率 % | 全置零抓稳 |",
       "|---|---:|---:|---:|---:|---:|---:|---:|"]
for name,a in score.iterrows():
    lines.append(f"| {a.label}（{name}） | {a.train_W:.1f} → {a.train_F:.1f} | {a.W_wins} → {a.F_wins} | {a.net:+d} | {a.W_near_s:.2f} → {a.F_near_s:.2f} | {a.W_clear} → {a.F_clear} | {a.W_top_pct:.0f} → {a.F_top_pct:.0f} | {a.Zero_wins} |")
(out/"objects.md").write_text("\n".join(lines)+"\n")
