"""Offline sanity check: can a small network choose a signed offset from lock-time features?"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

torch.set_num_threads(1)
folder = Path(os.environ.get("OUT", Path(__file__).resolve().parent))
data = pd.read_csv(folder / "pairs.csv")
variants = ["0", "-15", "15"]
with np.load(folder / "features.npz") as f:
    assert np.array_equal(data.env_id, f["env_id"])
    X = f["x"]
keep = data[[k + "_paired" for k in variants]].all(axis=1)
d = data[keep].copy()
x = X[keep]
y = d[[k + "_success" for k in variants]].to_numpy(dtype=np.float32)
assert np.isfinite(x).all()
print(len(x), x.shape[1], "baseline", y[:, 0].sum(), "oracle", y.max(1).sum())
out = d[["env_id", "slot", "object"]].copy()
for split in ["scenario", "object"]:
    groups = (d.slot.to_numpy() if split == "scenario" else pd.factorize(d.object, sort=True)[0]) % 5
    for loss in ["outcome", "pair"]:
        scores = np.zeros(y.shape, dtype=np.float32)
        for fold in range(5):
            test = groups == fold
            train = ~test
            Xn = (x - x[train].mean(0)) / x[train].std(0).clip(min=1e-4)
            torch.manual_seed(44 + fold)
            model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ELU(), nn.Linear(64, 32), nn.ELU(), nn.Linear(32, 3))
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            obs = torch.from_numpy(Xn[train])
            target = torch.from_numpy(y[train])
            win = target.unsqueeze(2) > target.unsqueeze(1)
            for _ in range(60):
                s = model(obs)
                if loss == "outcome":
                    L = nn.functional.binary_cross_entropy_with_logits(s, target)
                else:
                    L = nn.functional.softplus((s.unsqueeze(1)-s.unsqueeze(2))[win]).mean()
                opt.zero_grad()
                L.backward()
                opt.step()
            with torch.no_grad():
                scores[test] = model(torch.from_numpy(Xn[test])).numpy()
        choice = scores.argmax(1)
        win = y[np.arange(len(y)), choice]
        diff = win - y[:, 0]
        print(split, loss, "picks", np.bincount(choice, minlength=3), "success", int(win.sum()),
              "gain/loss", (diff > 0).sum(), (diff < 0).sum())
        out[split + "_" + loss] = np.array([0, -15, 15])[choice]
out.to_csv(folder / "heldout.csv", index=False)
