"""Reduce live first-episode probes. Run with the isaac environment (pandas)."""
from pathlib import Path
import os, sys
import numpy as np
import pandas as pd

p = Path(os.getenv("OUT", Path(__file__).parent))


def read(tag):
    d = pd.read_csv(p / tag / "episodes.csv").sort_values("env_id").reset_index(drop=True)
    assert (d.env_id == np.arange(len(d))).all()
    with np.load(p / "base" / "starts.npz") as base, np.load(p / tag / "starts.npz") as state:
        for k in base.files:
            np.testing.assert_array_equal(base[k], state[k])
    with np.load(p / tag / "probe.npz") as r:
        x = r["x"]
        a = {k: x[:, :, i] for i, k in enumerate(r["keys"])}
    row = np.arange(len(d))
    t = np.arange(len(x))[:, None]
    live = t < d.steps.to_numpy()[None, :]
    ticks = a["ticks"] - 1
    assert np.isin(ticks, [28, 32]).all()
    clock = ticks.cumsum(0) * 0.005
    end = d.steps.to_numpy() - 1
    np.testing.assert_allclose(clock[end, row], d.seconds, atol=1.0e-4)
    # _refresh_sim_tensors is called once more after the last simulation tick.
    # The duplicate is exactly the next observed state, except for finished lanes.
    # Bound that one final tick both ways. Never use states from a reset episode.
    nxt = np.roll(a["qdeg"] < 5, -1, axis=0)
    dup = (t < end[None, :]) & nxt
    near = (a["near"] - dup) * live
    assert (near >= 0).all()
    hi = near.sum(0) - (near[end, row] > ticks[end, row])
    lo = near.sum(0) - (near[end, row] > 0)
    assert (hi >= lo).all()
    d["near_ms_hi"] = hi * 5
    d["near_ms_lo"] = lo * 5
    d["ever_edge"] = ((a["edge"] > 0) & live).any(0)
    post = (a["post"] > 0) & live
    d["post"] = post.any(0)
    ix = np.abs(clock - d.closure_s.fillna(0).to_numpy()[None, :]).argmin(0)
    found = d.closure_found.to_numpy()
    np.testing.assert_allclose(clock[ix[found], row[found]], d.closure_s[found], atol=1.0e-4)
    for k in ["nominal", "goal", "cmd", "tcp", "qdeg"]:
        d[k] = np.where(
            found & ((k not in ["nominal", "goal"]) | (a["post"][ix, row] == 0)), a[k][ix, row], np.nan
        )
    d["version"] = tag
    for mode, m in (("pre", live & ~post), ("post", post)):
        print(
            tag,
            mode,
            "steps",
            int(m.sum()),
            "exact/hasmargin/iknear",
            *[round(a[k][m].mean(), 3) for k in ("exact", "has_margin", "ik_near")],
            "deg5 ms share",
            round(near[m].sum() / near.sum(), 3),
            "near by fallback",
            round((near[m] * (1 - a["exact"][m])).sum() / max(1, near[m].sum()), 3)
        )
    print(
        "tilt at close",
        [
            (k, d[k].count(), round(d[k].median(), 1), int((d[k] <= 30).sum()))
            for k in ["nominal", "goal", "cmd", "tcp"]
        ],
    )
    print(
        tag,
        "n,success,close,near1 lo hi,succ_clear,hard,phys",
        len(d),
        d.success.sum(),
        found.sum(),
        (lo >= 200).sum(),
        (hi >= 200).sum(),
        (d.success & (hi < 200)).sum(),
        d.chassis_collision.sum(),
        (d.outcome == "physics_failed").sum(),
    )
    return d[
        [
            "version",
            "env_id",
            "object",
            "slot",
            "success",
            "outcome",
            "seconds",
            "closure_s",
            "near_ms_lo",
            "near_ms_hi",
            "ever_edge",
            "nominal",
            "goal",
            "cmd",
            "tcp",
            "qdeg",
        ]
    ]


df = pd.concat([read(t) for t in sys.argv[1:]])
df.to_csv(p / "episodes_all.csv.gz", index=False, float_format="%.6g")
rows = []
for (tag, ob), g in df.groupby(["version", "object"]):
    rows.append(
        dict(
            version=tag,
            object=ob,
            n=len(g),
            success=g.success.sum(),
            closures=g.tcp.notna().sum(),
            tcp_top=(g.tcp <= 30).sum(),
            near1_lo=(g.near_ms_lo >= 1000).sum(),
            near1_hi=(g.near_ms_hi >= 1000).sum(),
            stable_clear=(g.success & (g.near_ms_hi < 1000)).sum(),
            ever_lt1=g.ever_edge.sum(),
            chassis=(g.outcome == "chassis_collision").sum(),
        )
    )
pd.DataFrame(rows).to_csv(p / "by_object.csv", index=False)
