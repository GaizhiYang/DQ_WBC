"""Counterfactual availability by approach angle on V4. Only the kinematic test."""
from pathlib import Path
import csv, sys
import numpy as np

sys.path.insert(0, str(Path("doc/assets/xdown_mix_20261221").resolve()))
from compare import evaluate, objects
from audit import bank

rng = np.random.default_rng(2026)
rows = []
with np.load(bank / "inputs_v4_45.npz") as b:
    for name, entry in objects.items():
        probe = [rng.uniform(a, b, 256) for a, b in ((0.35, 0.56), (0.30, 0.60), (0, 360), (-0.10, 0.10))]
        pool = b["grasp/" + name]
        _, ok = evaluate(entry, pool, *probe)
        side = b["screen/tilt_deg/" + name] > 30
        ns = ok[:, side].sum(1)
        nt = ok[:, ~side].sum(1)
        rows.append(
            dict(
                object=name,
                side_count=int(side.sum()),
                layouts=len(ns),
                side_only=((nt == 0) & (ns > 0)).sum(),
                top_only=((nt > 0) & (ns == 0)).sum(),
                both=((nt > 0) & (ns > 0)).sum(),
                none=((nt + ns) == 0).sum(),
                at_least_5_side=(ns >= 5).sum(),
                both_at_least_5_side=((ns >= 5) & (nt > 0)).sum(),
                few=((nt + ns) < 5).sum(),
                few_if_remove_top=(ns < 5).sum(),
            )
        )
with (Path(__file__).parent / "availability.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print({k: sum(int(r[k]) for r in rows) for k in list(rows[0])[1:]})
