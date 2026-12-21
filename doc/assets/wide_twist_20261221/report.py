"""Match first approaches before intervention. Run from repository root with OUT set."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path.cwd() / "DQ_high-level/utils"))
from d1_piper_robot import load_d1_piper_spec

root = Path(os.environ["OUT"])
robot = load_d1_piper_spec()
lo, hi = np.array(robot.lower[16:22]), np.array(robot.upper[16:22])
angles = ["0", "-15", "15"]
variants = angles + [v for v in ("median", "shuffle", "hold", "direct", "single") if (root / v / "turn.npz").exists()]


def tilt(matrix):
    return np.rad2deg(np.arccos(np.clip(-matrix[..., 2, 2], -1., 1.)))


def matrix(q):
    return R.from_quat(q).as_matrix()


def read(tag):
    folder = root / tag
    d = pd.read_csv(folder / "episodes.csv").sort_values("env_id").reset_index(drop=True)
    with np.load(folder / "turn.npz") as f:
        x = dict(f)
    with np.load(folder / "traces.npz") as tr:
        h, t = tr["h"], tr["ticks"] * float(tr["dt"])
        x["init"] = np.column_stack((h[0], tr["height"], tr["belt"], tr["q"]))
    assert np.array_equal(d.env_id, np.arange(len(d))) and d.wave.nunique() == 1
    np.testing.assert_allclose(t[d.steps], d.seconds, atol=1.e-5)
    x["i"] = x["start"].argmax(0)
    x["valid"] = (x["i"] < d.steps.to_numpy()) & x["start"].any(0)
    j = np.arange(len(d))
    at = x["i"], j
    x["pre"] = h[at]
    x["nom"] = x["nominal"][at]
    x["orig"] = x["original"][at]
    x["t"] = t
    frame = matrix(h[at][:, 19:23])
    live = np.arange(len(h) - 1)[:, None] < d.steps.to_numpy()
    active = live & x["active"]
    if tag not in ("direct","single"):
        np.testing.assert_allclose(x["target"][active][:, :, 1], x["original"][active][:, :, 1], atol=2e-6)
    residual = x["nominal"][active].transpose(0, 2, 1) @ x["target"][active]
    assert np.rad2deg(R.from_matrix(residual).magnitude()).max() < 60.001
    q = h[1:, :, 44:50]
    gap = np.rad2deg(np.minimum(q - lo, hi - q))
    cost = (.1 * np.clip(1. - gap / 10., 0., 1.)**2).sum(2) * live
    yaw = R.from_quat(h[0, :, 6:10]).as_matrix() @ matrix(tr_base).transpose(0, 2, 1)
    row = d[["env_id", "object", "slot", "success", "closure_found", "chassis_collision", "steps"]].copy()
    row["belt"] = x["init"][:, h.shape[2] + 1]
    row["height"] = x["init"][:, h.shape[2]]
    row["yaw_deg"] = np.rad2deg(np.arctan2(yaw[:, 1, 0], yaw[:, 0, 0]))
    row["lock"] = x["valid"]
    row["lock_step"] = x["i"]
    row["grasp"] = x["choice"][at] % 30
    row["horizon"] = .3 * (x["choice"][at] // 30)
    row["change"] = np.rad2deg(x["change"][at])
    row["twist"] = np.rad2deg(x["twist"][at] + x["change"][at])
    row["candidate"] = tilt(frame @ x["nom"])
    row["target"] = tilt(frame @ x["target"][at])
    row["cost"] = cost.sum(0)
    row["near_steps"] = ((gap.min(2) < 5.) & live).sum(0)
    row["pre_cost"] = (cost * (x["mode"] != 31)).sum(0)
    row.loc[~row.lock, "lock_step":"target"] = np.nan
    closed = np.flatnonzero(d.closure_found)
    step = np.abs(t[:, None] - d.closure_s.to_numpy()[closed][None, :]).argmin(0) - 1
    np.testing.assert_allclose(t[step + 1], d.closure_s.iloc[closed], atol=1.e-5)
    row.loc[closed, "tcp"] = tilt(matrix(h[step, closed, 40:44]))
    row["n_turns"] = active.sum(0)
    return x, row


with np.load(root / "0" / "traces.npz") as f:
    tr_base = f["baseq"]
base, data = read("0")
idx = np.arange(len(data))
out = data[["env_id", "object", "slot", "height", "belt", "yaw_deg", "lock", "lock_step",
            "grasp", "horizon", "candidate"]].copy()
cols = ["success", "twist", "change", "target", "tcp", "cost", "pre_cost", "near_steps",
        "chassis_collision", "n_turns"]
for tag in variants:
    alt, d = (base, data) if tag == "0" else read(tag)
    pd.testing.assert_frame_equal(data[["env_id", "object", "slot"]], d[["env_id", "object", "slot"]])
    ok = base["valid"] & alt["valid"]
    for k in ["init", "i", "pre", "states", "hidden", "sample", "orig", "nom"]:
        ok &= (base[k] == alt[k]).reshape(len(idx), -1).all(1)
    n = min(len(base["a"]), len(alt["a"]))
    ok &= ((base["a"][:n] == alt["a"][:n]).all(2) |
           (np.arange(n)[:, None] >= base["i"][None])).all(0)
    assert np.array_equal(base["t"][:n], alt["t"][:n])
    out[tag + "_paired"] = ok
    out = pd.concat([out, d[cols].add_prefix(tag + "_")], axis=1)
    print(tag, "success", d.success.sum(), "target top", (d.target <= 30).sum(), "actual top",
          (d.tcp <= 30).sum(), "/", d.tcp.count(), "cost", round(d.cost.mean(), 3), "paired", ok.sum(),
          "gained/lost", (ok & d.success & ~data.success).sum(), (ok & ~d.success & data.success).sum(),
          "median change", round(d.change.median(), 2))

paired = out[[k + "_paired" for k in angles]].all(axis=1)
wins = out.loc[paired, [k + "_success" for k in angles]].to_numpy()
print("three-way matched", paired.sum(), "base", wins[:, 0].sum(), "upper bound", wins.any(1).sum(),
      "wins vary", (wins.any(1) & ~wins.all(1)).sum(), "unique", (wins & (wins.sum(1, keepdims=True) == 1)).sum(0))
for tag in angles[1:]:
    delta = out[tag + "_success"].astype(int) - data.success.astype(int)
    for keys in [["object"], ["object", "grasp"], ["object", "grasp", "horizon"]]:
        group = out[paired].assign(delta=delta[paired]).groupby(keys).delta
        changes = (group.min() < 0) & (group.max() > 0)
        print(tag, keys, "both gains and losses", changes.sum(), list(changes[changes].index)[:10])
out.to_csv(root / "pairs.csv", index=False, float_format="%.6f")
x = np.column_stack((base["hidden"], base["sample"][:, 2:], base["nom"].reshape(len(data), 9),
                     base["pre"][:, 44:50], (base["sample"][:, 1] // 30) * .3,
                     base["twist"][base["i"], idx]))
np.savez_compressed(root / "features.npz", x=x.astype(np.float32), env_id=idx)
