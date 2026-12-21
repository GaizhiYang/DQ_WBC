"""Paired outcomes with exact prefix checks. Use the pandas environment."""
from pathlib import Path
import os, runpy, sys, shutil
import pandas as pd
import numpy as np

root = Path(os.environ["OUT"])
tags = sys.argv[1:] or ["full", "local", "no_rot", "no_pos", "no_pose"]
assert tags[0] == "full"
base = root / "base"
base.mkdir(exist_ok=True)
if not (base / "starts.npz").exists():
    shutil.copyfile(root / "full" / "starts.npz", base / "starts.npz")
sys.argv[1:] = tags
# Reuse the 5 ms near-limit count with the duplicate refresh removed.
runpy.run_path(str(Path(__file__).resolve().parents[1] / "wrist_20261221" / "report.py"))
d = pd.read_csv(root / "episodes_all.csv.gz")
assert (d.near_ms_lo.ge(1000) == d.near_ms_hi.ge(1000)).all()
ref = pd.read_csv(root / "full" / "episodes.csv").sort_values("env_id").reset_index(drop=True)
n = len(ref)
with np.load(root / "full" / "locked.npz") as f:
    lock = dict(f)
used = lock["used"] & (lock["index"] < ref.steps.to_numpy())
ti = lock["index"]
with np.load(root / "full" / "probe.npz") as z:
    a = {k: z["x"][:, :, i] for i, k in enumerate(z["keys"])}
clock = (a["ticks"] - 1).cumsum(0) * 0.005
idx = np.arange(n)
j = idx[used & ref.closure_found]
close_idx = np.abs(clock - ref.closure_s.fillna(0).to_numpy()[None]).argmin(0)
assert np.all(a["mode"][ti[used], idx[used]] == 0)
assert np.all(a["mode"][ti[j] + 1, j] == lock["choice"][j] % 30 + 1)
print(
    "locks",
    used.sum(),
    "with close",
    len(j),
    "before close s",
    np.median(clock[close_idx[j], j] - clock[ti[j], j]),
    "to end",
    np.median(ref.steps[j] - ti[j]),
    "more than 24",
    (ref.steps[j] - ti[j] > 24).sum(),
)
g = ref[["object", "slot", "env_id"]].copy()
g["locked"] = used
g["lock_step"] = np.where(used, ti, -1)
g["steps_including_lock"] = np.where(used, ref.steps - ti, 0)
g["chosen_id"] = np.where(used, lock["choice"] % 30, -1)
g["horizon_id"] = np.where(used, lock["choice"] // 30, -1)
for k in ["nominal", "goal", "cmd", "tcp", "qdeg", "swing"]:
    g[k] = np.where(used, a[k][ti, idx], np.nan)


def check(tag):
    with np.load(root / tag / "locked.npz") as f:
        accepted = used & f["used"]
        for k in lock.keys():
            if k == "controls":
                end = min(len(lock[k]), len(f[k]))
                same = (lock[k][:end] == f[k][:end]).all(2)
                equal = (same | (np.arange(end)[:, None] >= ti)).all(0)
            else:
                equal = (lock[k] == f[k]).reshape(n, -1).all(1)
            if (used & ~equal).any():
                print(tag, k, "unequal", (used & ~equal).sum())
            accepted &= equal
        return accepted


rows = []
for tag in tags:
    y = d[d.version == tag].sort_values("env_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(g[["object", "slot", "env_id"]], y[["object", "slot", "env_id"]])
    g[tag + "_grab"] = y.success
    g[tag + "_long"] = y.near_ms_lo.ge(1000)
    g[tag + "_ok"] = y.success & ~g[tag + "_long"]
    matched = check(tag)
    g[tag + "_paired"] = matched
    b, g0 = g[tag + "_ok"], g.full_ok
    row = dict(
        method=tag,
        grab=y.success.sum(),
        near=g[tag + "_long"].sum(),
        good=b.sum(),
        paired=matched.sum(),
        both=(matched & b & g0).sum(),
        gains=(matched & b & ~g0).sum(),
        losses=(matched & ~b & g0).sum(),
        neither=(matched & ~b & ~g0).sum(),
    )
    print(row)
    rows.append(row)
g.to_csv(root / "pairs.csv", index=False, float_format="%.6g")
pd.DataFrame(rows).to_csv(root / "paired_counts.csv", index=False)
