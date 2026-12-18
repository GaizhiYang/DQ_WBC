"""Read saved teacher configs and TensorBoard files. CPU only, no simulator."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[3] / "DQ_high-level/DQ_teacher/d1-piper-pick-shapes-ekf"
RUNS = dict(GFM="gfm_ekf_level02_shapes45_s44_new",
            W2="esra_itg_w2_level02_shapes45_s44_1",
            old_GFM="gfm_ekf_level02_shapes45_s44_2",
            old_W1="esra_itg_pos_level02_shapes45_s44_2")

def flat(d, path=""):
    for key, val in d.items():
        name = (path + "." if path else "") + key
        if isinstance(val, dict):
            yield from flat(val, name)
        else:
            yield name, val


def load(run):
    folder = BASE / RUNS[run]
    with (folder / "teacher_run.json").open() as f:
        meta = json.load(f)
    cfg = yaml.safe_load((folder / meta["config_file"]).read_text())
    names = list(cfg["env"]["asset"]["asset_multi"])
    assert meta["arguments"]["motion_level"] == "Level02" and len(names) == 45
    assert meta["arguments"]["num_envs"] == 8192 and meta["arguments"]["seed"] == 44
    assert cfg["env"]["successMode"] == "hold" and cfg["env"]["holdSteps"] == 10
    tb = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    scalar, validation = {}, {}
    for key in tb.Tags()["scalars"]:
        entries = tb.Scalars(key)
        data = np.array([x.value for x in entries])
        assert np.isfinite(data).all()
        if key.startswith("Reach / validation "):
            assert [x.step for x in entries] == list(range(1920, 1920 * len(entries) + 1, 1920))
            validation[key[19:]] = data
        else:
            assert [x.step for x in entries] == list(range(240, 240 * len(entries) + 1, 240))
            scalar[key] = data
    total = scalar["SuccessRate / total"]
    if not run.startswith("old"):
        assert len(total) == 125
    assert np.all(scalar["SuccessWindow / completed"] == 4500)
    rates, counts, wins = [np.array([scalar[pattern.format(o)] for o in names])
                          for pattern in ("SuccessRate / {}", "SuccessWindow / {} / completed",
                                          "SuccessWindow / {} / successes")]
    assert np.all(counts > 0)
    np.testing.assert_allclose(wins / counts, rates, atol=1e-7)
    np.testing.assert_allclose(wins.sum(0) / counts.sum(0), total, atol=1e-7)
    assert np.all(counts.sum(0) == 4500)
    return dict(names=names, config=dict(flat(cfg)), args=meta["arguments"], scalar=scalar, total=total,
                rates=rates, counts=counts, wins=wins, macro=rates.mean(0), validation=validation,
                step=np.arange(1, len(total)+1)*240)


def summary(run, z, start, end):
    mask = (z["step"] >= start) & (z["step"] <= end)
    total, macro = z["total"][mask], z["macro"][mask]
    return dict(run=run, start=start, end=end, points=mask.sum(), total_mean=total.mean(),
                total_sd=total.std(), total_min=total.min(), total_max=total.max(),
                macro_mean=macro.mean(), macro_sd=macro.std(), macro_min=macro.min(), macro_max=macro.max())


def write(folder, name, rows):
    with (folder / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: round(float(v), 9) if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()})


def analyze(folder):
    folder.mkdir(exist_ok=True, parents=True)
    data = {run: load(run) for run in RUNS if (BASE / RUNS[run]).exists()}
    g, i = data["GFM"], data["W2"]
    assert all(z["names"] == g["names"] for z in data.values())
    diffs = []
    for left, right in [("GFM", "W2"), ("old_W1", "W2"), ("old_GFM", "GFM")]:
        if left not in data:
            continue
        for kind in ["config", "args"]:
            a, b = data[left][kind], data[right][kind]
            for key in sorted(set(a) | set(b)):
                if a.get(key) != b.get(key):
                    diffs.append(dict(left=left, right=right, source=kind, field=key,
                                      before=json.dumps(a.get(key)), after=json.dumps(b.get(key))))
    write(folder, "config_diff", diffs)
    valid = i["validation"]
    write(folder, "reach_validation", [dict(step=(j+1)*1920, **{k:v[j] for k,v in valid.items()})
                                      for j in range(len(valid["pairs"]))])
    windows, steps, thresholds, diagnostics = [], [], [], []
    for run,z in data.items():
        for start,end in [(19200,21360), (22080,24240), (22560,24480), (27840,30000),
                          (240,24000), (240,30000), (10080,19920)]:
            if z["step"][-1] >= end:
                windows.append(summary(run,z,start,end))
        for idx,t in enumerate(z["step"]):
            steps.append(dict(run=run,step=t,total=z["total"][idx],macro=z["macro"][idx],
                              successes=z["wins"][:,idx].sum(),completed=z["counts"][:,idx].sum()))
        for metric in ["total","macro"]:
            for x in [.30,.50,.60,.70,.75]:
                values=z[metric]
                hits=np.nonzero((values[:-2]>=x)&(values[1:-1]>=x)&(values[2:]>=x))[0]
                thresholds.append(dict(run=run,metric=metric,threshold=x,
                    first_of_3=int(z["step"][hits[0]]) if hits.size else "",
                    confirmation=int(z["step"][hits[0]+2]) if hits.size else ""))
    keys=sorted({k for z in [g,i] for k in z["scalar"] if not k.startswith(("SuccessRate","SuccessWindow"))})
    for run in ["GFM","W2"]:
        z=data[run]
        for idx,t in enumerate(z["step"]):
            diagnostics.append(dict(run=run,step=t,**{k:z["scalar"][k][idx] if k in z["scalar"] else "" for k in keys}))
    write(folder,"metrics",diagnostics)
    write(folder,"windows",windows)
    write(folder,"curves",steps)
    write(folder,"thresholds",thresholds)
    obj_rows=[]
    for idx, name in enumerate(g["names"]):
        row=dict(object=name)
        for start,end in [(7920,10080),(17760,19920),(22080,24240),(27840,30000)]:
            mask=(g["step"]>=start)&(g["step"]<=end)
            assert mask.sum()==10
            for run in ["GFM","W2"]:
                z=data[run]
                row[f"{run}_{end}"]=z["rates"][idx,mask].mean()
                row[f"{run}_{end}_mean_n"]=z["counts"][idx,mask].mean()
            row[f"delta_{end}"]=row[f"W2_{end}"]-row[f"GFM_{end}"]
        obj_rows.append(row)
    obj_rows.sort(key=lambda r:-r["delta_30000"])
    write(folder,"objects",obj_rows)
    print("Mean success by window (total, macro)")
    for row in windows:
        print(row["run"],row["start"],row["end"],round(100*row["total_mean"],3),round(100*row["macro_mean"],3))
    print("Max consecutive drop")
    for run,z in [("GFM",g),("W2",i)]:
        idx=np.diff(z["total"]).argmin()
        print(run,z["step"][idx:idx+2],z["total"][idx:idx+2])
    for end in [10080,19920,24240,30000]:
        diff=np.array([r[f"delta_{end}"] for r in obj_rows])
        print(end,"wins ties losses mean median", (diff>0).sum(),(diff==0).sum(),(diff<0).sum(),
              diff.mean(),np.median(diff))
    return data, obj_rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    analyze(parser.parse_args().out)
