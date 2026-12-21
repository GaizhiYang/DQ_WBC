"""Approach angles relative to first near-object close and IK diagnostics by controller mode."""
import numpy as np
import pandas as pd
from pathlib import Path
import os

root = Path(os.getenv("OUT", Path(__file__).parent))
d = pd.read_csv(root / "base" / "episodes.csv").sort_values("env_id").reset_index(drop=True)
z = np.load(root / "base" / "probe.npz")
a = {k: z["x"][:, :, i] for i, k in enumerate(z["keys"])}
clock = np.cumsum(a["ticks"] - 1, 0) * 0.005
idx = np.abs(clock - d.closure_s.fillna(0).to_numpy()[None, :]).argmin(0)
rows = []
for k in range(-18, 1):
    j = np.flatnonzero(d.closure_s.notna() & (idx + k >= 0))
    ix = idx[j] + k, j
    j = j[a["post"][ix] == 0]
    ix = idx[j] + k, j
    row = dict(
        offset=k, n=len(j), time_before_close_command_s=round(np.median(clock[idx[j], j] - clock[ix]), 3)
    )
    for m in ["nominal", "goal", "cmd", "tcp"]:
        row[m + "_median_deg"] = round(float(np.median(a[m][ix])), 3)
        row[m + "_top"] = int((a[m][ix] <= 30).sum())
    rows.append(row)
pd.DataFrame(rows).to_csv(root / "angles.csv", index=False)

# Collect paired approach and closure observations, without crossing a reset.
j = np.flatnonzero(d.closure_found)
t = idx[j]
assert (t >= 10).all()
np.testing.assert_allclose(clock[t, j], d.closure_s.values[j], atol=1.0e-4)
modes = a["mode"][t[:, None] + np.arange(-5, 1), j[:, None]]
same = (modes == modes[:, :1]).all(1) & (modes[:, 0] >= 1) & (modes[:, 0] <= 30)
events = d.loc[j, ["object", "slot", "success"]].copy()
events["same_id"] = same
for delay in (10, 5, 0):
    assert not a["post"][t - delay, j].any()
    for name in ("nominal", "goal", "cmd", "tcp"):
        events[f"{name}_{delay}"] = a[name][t - delay, j]
side = events.nominal_10 > 30
redirected = side & (events.goal_10 <= 30)
late = same & (events.nominal_5 > 30) & (events.goal_5 <= 30) & (events.goal_0 > 30)
print("selected oblique, changed to top", side.sum(), redirected.sum())
for names in (
    ["sugar_box", "lipton_tea", "blue_tea_box", "clear_box"],
    ["grey_plate", "square_plate_1"],
    ["power_drill", "repellent", "conditioner"],
):
    match = events.object.isin(names)
    print(
        names,
        "oblique, changed to top, grabbed after change",
        (match & side).sum(),
        (match & redirected).sum(),
        events.success[match & redirected].sum(),
    )
print(
    "same ID, target returned to oblique, command still top, actual still top, both still top",
    same.sum(),
    late.sum(),
    (late & (events.cmd_0 <= 30)).sum(),
    (late & (events.tcp_0 <= 30)).sum(),
    (late & (events.cmd_0 <= 30) & (events.tcp_0 <= 30)).sum(),
)
print(
    "late: median changes relative to 5 steps ago",
    {
        k: round((events[k + "_0"] - events[k + "_5"])[late].median(), 2)
        for k in ("nominal", "goal", "cmd", "tcp")
    },
)
events["redirected"] = redirected
events["returned"] = late
events.to_csv(root / "transitions.csv", index=False, float_format="%.5f")
