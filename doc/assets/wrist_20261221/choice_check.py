"""At a fixed policy state and horizon, re-score all 30 candidate corrections."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(os.environ["OUT"])
p = root / "capchoices"
d = pd.read_csv(p / "episodes.csv").sort_values("env_id").reset_index(drop=True)
cap = pd.read_csv(root / "cap" / "episodes.csv").sort_values("env_id").reset_index(drop=True)
pd.testing.assert_frame_equal(d, cap, check_exact=True)
with np.load(root / "cap" / "starts.npz") as start, np.load(p / "starts.npz") as repeated:
    for key in start.files:
        np.testing.assert_array_equal(start[key], repeated[key])
with np.load(p / "probe.npz") as z:
    x = {k: z["x"][:, :, i] for i, k in enumerate(z["keys"])}
angles = np.load(p / "alternatives.npz")["angles"]
clock = (x["ticks"] - 1).cumsum(0) * 0.005
j = np.flatnonzero(d.closure_found)
close = np.abs(clock - d.closure_s.fillna(0).to_numpy()[None]).argmin(0)
np.testing.assert_allclose(clock[close[j], j], d.closure_s.values[j], atol=1.0e-4)
rows = []
for offset in (-10, -5, 0):
    t = close[j] + offset
    assert (t >= 0).all()
    mask = x["post"][t, j] == 0
    t, idx = t[mask], j[mask]
    ids = x["choice"][t, idx].astype(int) % 30
    cand = angles[t, idx]
    actual = cand[np.arange(len(cand)), ids]
    np.testing.assert_allclose(actual[:, 0], x["nominal"][t, idx], atol=0.06)
    np.testing.assert_allclose(actual[:, 1], x["goal"][t, idx], atol=0.06)
    row = d.loc[idx, ["object", "slot", "success"]].copy()
    row["offset"] = offset
    row["selected"] = ids
    row["selected_top"] = actual[:, 0] <= 30
    row["corrected_top"] = actual[:, 1] <= 30
    row["all_nominal_top_count"] = (cand[:, :, 0] <= 30).sum(1)
    row["all_corrected_top_count"] = (cand[:, :, 1] <= 30).sum(1)
    for threshold in (15, 20, 25, 35):
        row[f"corrected_le{threshold}_count"] = (cand[:, :, 1] <= threshold).sum(1)
    row["other_corrected_top_count"] = row.all_corrected_top_count - row.corrected_top
    row["selected_deg"] = actual[:, 0]
    row["corrected_deg"] = actual[:, 1]
    row["measured_deg"] = x["tcp"][t, idx]
    rows.append(row)
    print(
        offset,
        len(row),
        "selected top before/after",
        row.selected_top.sum(),
        row.corrected_top.sum(),
        "alternative top",
        row.other_corrected_top_count.sum(),
        len(row) * 29,
        "all 30 top",
        (row.all_corrected_top_count == 30).sum(),
        ">=25 top",
        (row.all_corrected_top_count >= 25).sum(),
        "median",
        row.all_corrected_top_count.median(),
    )
pd.concat(rows).to_csv(root / "choices.csv", index=False, float_format="%.5f")
