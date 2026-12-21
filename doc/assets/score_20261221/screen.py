"""Can a lock-time score beat always applying Wide? Small paired-label pilot.

Rebuild features from raw simulations with --extract, otherwise use the compact
feature table supplied next to this script. No PPO updates or checkpoint writes.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
import torch
from torch import nn

root = Path(os.getenv("OUT", Path(__file__).parent))
torch.set_num_threads(1)


def bounded(u, limit):
    norm = np.linalg.norm(u, axis=-1, keepdims=True)
    return limit * np.tanh(norm) * u / np.maximum(norm, 1e-8)


def extract(d):
    with np.load(root / "full" / "locked.npz") as f:
        idx = d.env_id.values
        p, r, cmd, cmd_r, u, dist = [
            f[k][idx].astype(np.float64)
            for k in ("candidate", "rotation", "command", "cmd_r", "sample", "distance")
        ]
    with np.load(root / "no_pose" / "locked.npz") as f:
        hidden = f["hidden"][idx]
    # A valid pre-lock input and the same proposal are required in all three replays.
    assert d.local_paired.all() and d.no_pose_paired.all()
    grasp, command = R.from_matrix(r), R.from_matrix(cmd_r)
    center = p + grasp.apply(bounded(u[:, :3], 0.06))
    retreat = 0.08 / (1 + np.exp(-u[:, 6:7]))
    q = R.from_rotvec(bounded(u[:, 3:6], np.pi / 3)).as_quat()
    narrow = q.copy()
    sin_half = np.linalg.norm(q[:, :2], axis=1)
    limit = np.deg2rad(15) / 2
    affected = sin_half > np.sin(limit)
    narrow[affected, :2] *= np.sin(limit) / sin_half[affected, None]
    narrow[affected, 2:] *= np.cos(limit) / np.linalg.norm(q[affected, 2:], axis=1, keepdims=True)

    def error(quat):
        target = grasp * R.from_quat(quat)
        offset = center - retreat * target.as_matrix()[:, :, 2] - cmd
        return np.column_stack([offset, (target * command.inv()).as_rotvec()])

    data = np.column_stack(
        [
            hidden,
            p,
            r[:, :, :2].reshape(len(r), 6),
            u,
            dist,
            d.horizon_id * 0.30,
            d.qdeg,
            d.tcp,
            d.swing,
            error(q),
            error(narrow),
        ]
    ).astype("float32")
    assert data.shape[1] == 164 and np.isfinite(data).all()
    np.savez_compressed(root / "features.npz", x=data, env_id=idx)


def validate(data, y, group, objective):
    # 0 = original Wide, 1 = limited swing. Only relative preference ignores ties.
    pred = np.zeros(len(data), np.float32)
    for fold in range(5):
        test = group == fold
        train = ~test if objective == "outcome" else ~test & (y[:, 0] != y[:, 1])
        x = (data - data[~test].mean(0)) / np.maximum(data[~test].std(0), 1e-4)
        x = torch.from_numpy(x)
        torch.manual_seed(44 + fold)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 64), nn.ELU(), nn.Linear(64, 32), nn.ELU(), nn.Linear(32, 2)
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
        label = torch.from_numpy(y[train, 1].astype("int64"))
        targets = torch.from_numpy(y[train].astype("float32"))
        for _ in range(60):
            logits = net(x[train])
            loss = (
                nn.functional.cross_entropy(logits, label)
                if objective == "preference"
                else nn.functional.binary_cross_entropy_with_logits(logits, targets)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            out = net(x[test])
            pred[test] = (out[:, 1] - out[:, 0]).numpy()
    return pred


d = pd.read_csv(root / "pairs.csv")
d = d[d.filter(regex="_paired$").all(axis=1)].reset_index(drop=True)
if "--extract" in sys.argv:
    extract(d)
with np.load(root / "features.npz") as f:
    np.testing.assert_array_equal(f["env_id"], d.env_id)
    x = f["x"]
y = d[["full_ok", "local_ok"]].to_numpy(bool)
print(
    "n, decisive, full, local, oracle",
    len(d),
    int((y[:, 0] != y[:, 1]).sum()),
    y[:, 0].sum(),
    y[:, 1].sum(),
    y.any(1).sum(),
)
out = d[["object", "slot", "env_id", "full_ok", "local_ok"]].copy()
for split, group in [("slot", d.slot.values % 5), ("object", pd.factorize(d.object, sort=True)[0] % 5)]:
    out[split + "_fold"] = group
    for objective in ("preference", "outcome"):
        diff = validate(x, y, group, objective)
        use = diff > 0
        wins = use & ~y[:, 0] & y[:, 1]
        losses = use & y[:, 0] & ~y[:, 1]
        out[split + "_" + objective + "_local_minus_full"] = diff
        print(
            split,
            objective,
            "chose limited, gained, lost, good",
            use.sum(),
            wins.sum(),
            losses.sum(),
            np.where(use, y[:, 1], y[:, 0]).sum(),
        )
out.to_csv(root / "held_out.csv", index=False, float_format="%.7g")
