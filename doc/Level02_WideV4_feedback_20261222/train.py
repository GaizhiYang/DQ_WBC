"""Compare logs on common training steps. Run from the repo root with the isaac interpreter."""
from pathlib import Path
import hashlib, json, yaml
import numpy as np
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = Path("DQ_high-level")
runs = root / "DQ_teacher/d1-piper-pick-shapes45-ekf"
out = Path(__file__).resolve().parent
curves, objects = [], []
for key, variant in (("W", "limit"), ("F", "feedback_limit")):
    run = runs / f"hybrid_wide_{variant}_v4_current_time_level02_shapes45_s44"
    meta = json.loads((run / "teacher_run.json").read_text())
    config = yaml.safe_load((run / meta["config_file"]).read_text())
    assert config["env"]["hybridGrasp"].pop("executionFeedback", "off") == ("both" if key=="F" else "off")
    assert meta["arguments"].pop("execution_feedback", "off") == ("both" if key=="F" else "off")
    del meta["arguments"]["wandb_name"]
    if key == "W":
        reference = (meta, config)
    assert (meta, config) == reference
    bank = config["env"]["asset"]
    assert bank["shapeBankSha256"] == hashlib.sha256((root / bank["shapeBank"]).read_bytes()).hexdigest()
    names = list(bank["asset_multi"])
    assert len(names) == 45
    tb = EventAccumulator(str(run), size_guidance={"scalars":0}).Reload()
    tags = tb.Tags()["scalars"]
    data = pd.DataFrame({label:{i.step:i.value for i in tb.Scalars(label)} for label in tags})
    data.index.name = "step"
    assert np.array_equal(data.index, np.arange(240,data.index.max()+1,240))
    counts = pd.DataFrame({name:data[f"SuccessWindow / {name} / completed"] for name in names})
    wins = pd.DataFrame({name:data[f"SuccessWindow / {name} / successes"] for name in names})
    assert (counts > 0).all().all() and (counts.sum(axis=1) == 4500).all()
    np.testing.assert_allclose(wins.sum(axis=1) / 4500, data["SuccessRate / total"])
    for name in names:
        rate = wins[name] / counts[name]
        np.testing.assert_allclose(rate, data["SuccessRate / "+name])
        part = pd.DataFrame(dict(run=key, object=name, completed=counts[name], wins=wins[name], train_pct=100*rate))
        for metric in tags:
            if metric.startswith("Grasp geometry/") and metric.endswith("/"+name):
                part[metric.split("/")[1]+"_pct"] = 100*data[metric]
        objects.append(part.reset_index())
    series = pd.DataFrame(dict(run=key, macro_pct=100*(wins/counts).mean(axis=1),
                               total_pct=100*data["SuccessRate / total"]))
    for metric in data:
        if metric.startswith("Grasp geometry/") and metric.endswith("/all"):
            series[metric.split("/")[1]+"_pct"] = 100*data[metric]
        if metric.startswith(("Reward components /", "Hybrid grasp /", "Episode /", "Reward /", "PhysX /")):
            series[metric] = data[metric]
    series["wall_hours"] = [i.wall_time for i in tb.Scalars("SuccessRate / total")]
    series["wall_hours"] = (series.wall_hours - series.wall_hours.iloc[0])/3600
    curves.append(series.reset_index())
df = pd.concat(curves, ignore_index=True)
df.to_csv(out/"train.csv", index=False, float_format="%.9g")
pd.concat(objects, ignore_index=True).to_csv(out/"train_objects.csv.gz", index=False, float_format="%.9g")
table = df.pivot(index="step",columns="run",values="macro_pct").dropna()
print("Rolling five log points, first reach 75%", (table.rolling(5).mean() >=75).idxmax().to_dict())
print("Last non-leading point", table[table.F<=table.W].index.max())
rows = []
for a,b in [(4800,9600),(10080,14880),(15120,19920),(20160,24960),(22800,24960),(23280,25440)]:
    for k,group in df[df.step.between(a,b)].groupby("run"):
        rows.append(dict(run=k,start=a,end=b,n=len(group),std_pp=group.macro_pct.std(),
                         **group.drop(columns=["step","run","wall_hours"]).mean().to_dict()))
win = pd.DataFrame(rows)
win.to_csv(out/"windows.csv", index=False, float_format="%.9g")
print(win[["run","start","end","macro_pct","total_pct","std_pp","arm near_pct","J5 near_pct","top at close_pct"]].round(3).to_string(index=False))
