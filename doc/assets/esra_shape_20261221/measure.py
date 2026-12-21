"""Diagnose the original Shapes26 ESRA policy. All angles are for parallel fingers."""
from pathlib import Path
import os, sys
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

here = Path(__file__).resolve().parent
archive = here.parent / "shapes26_hard_20261219"
poses = here.parent / "shapes26_joint_20261219"
dest = Path(os.environ.get("OUT", here))
dest.mkdir(exist_ok=True, parents=True)
names = ["sugar_box", "lipton_tea", "blue_tea_box"]
runs = ["front", "left", "right", "offset", "random"]
rot = lambda q: Rotation.from_quat(q).as_matrix()


def extract(path):
    sys.path.insert(0, str(archive))
    from audit_hulls import cached_hulls

    meta = pd.read_csv(archive / "hulls.csv").set_index("object")
    halfspaces = {}
    for name in names:
        hulls, sha = cached_hulls(name)
        assert len(hulls) == 1 and sha == meta.loc[name, "sha256_cache"]
        halfspaces[name] = ConvexHull(hulls[0]).equations
    np.savez_compressed(dest / "planes.npz", **halfspaces)
    data = []
    for run in runs:
        src = pd.read_csv(archive / "episodes" / (run + ".csv.gz"))
        d = src[src.object.isin(names)].sort_values("env_id").copy()
        idx = d.env_id.to_numpy()
        with np.load(path / run / "traces.npz") as z:
            t = z["ticks"]
            h = z["h"][:, idx]
            low = z["lo"][:, idx]
            seconds = t * z["dt"]
            assert np.array_equal(z["names"][idx % len(z["names"])], d.object)
        j = np.arange(len(d))
        t0 = np.argmax(np.linalg.norm(h[:, :, :3] - h[:, :, 3:6], axis=2) < 0.2, axis=0)
        np.testing.assert_allclose(seconds[t0], d.first_near_s, atol=1.0e-5)
        v = h[t0, j]
        obj = rot(v[:, 6:10])
        tcp = rot(v[:, 40:44])
        jaw = np.abs((obj.transpose(0, 2, 1) @ tcp)[:, :, 1])
        mean_dir = v[:, 3:6] - v[:, :3]
        d["near_forward_cos"] = np.einsum("ij,ij->i", tcp[:, :, 2], mean_dir) / np.linalg.norm(
            mean_dir, axis=1
        )
        d["near_short_deg"] = np.degrees(
            np.arccos(np.clip(np.where(d.object == "sugar_box", jaw[:, 2], jaw[:, 1]), 0, 1))
        )
        d.loc[d.object == "blue_tea_box", "near_short_deg"] = np.nan
        force = low[:, :, 15:17].max(axis=2)
        d["near_no_force"] = ~((force > 1) & (np.arange(len(force))[:, None] < t[t0])).any(0)
        # first sample before each close, and two high-level commands earlier
        close = np.abs(seconds[:, None] - d.close_step_end_s.fillna(0).to_numpy()[None]).argmin(0)
        for lag in [1, 3]:
            before = np.arange(len(force))[:, None] < t[np.maximum(close - lag, 0)]
            d[f"quiet_{lag}"] = ~((force > 1) & before).any(0)
        data.append(
            d[
                [
                    "model",
                    "env_id",
                    "object",
                    "ok",
                    "group",
                    "near_d_cm",
                    "near_tilt_deg",
                    "near_short_deg",
                    "near_forward_cos",
                    "near_no_force",
                    "quiet_1",
                    "quiet_3",
                    "early_jaw_cm",
                    "pre_jaw_cm",
                    "post_jaw_mm",
                ]
            ]
        )
    pd.concat(data).rename(columns={"model": "run"}).to_csv(
        dest / "near.csv.gz", index=False, float_format="%.7g"
    )


def trace(d, planes):
    # Sample 12 directions across the two open pads. Coordinates in metres in the object frame.
    R = d[[f"r{i}" for i in range(9)]].to_numpy().reshape(-1, 3, 3)
    p = d[["p0", "p1", "p2"]].to_numpy()
    normals = planes[:, :3]
    dy = R[:, :, 1] @ normals.T
    results = []
    for x in (-0.010, 0, 0.010):
        for z in (0.010, 0.020, 0.030, 0.040):
            o = p + x * R[:, :, 0] + z * R[:, :, 2]
            base = o @ normals.T + planes[:, 3]
            div = np.divide(-base, dy, out=np.zeros_like(dy), where=abs(dy) > 1e-9)
            lo = np.where(dy < -1e-9, div, -np.inf)
            hi = np.where(dy > 1e-9, div, np.inf)
            l = lo.max(1)
            r = hi.min(1)
            rows = np.arange(len(l))
            normal = np.minimum(-dy[rows, lo.argmax(1)], dy[rows, hi.argmin(1)])
            hit = (r > l) & ~((abs(dy) <= 1e-9) & (base > 0)).any(1)
            results.append((hit, np.maximum(-l, r), normal))
    hit, half, normal = (np.column_stack(c) for c in zip(*results))
    jaw = np.where(d.lag == 1, d.pre_jaw_cm, d.early_jaw_cm)[:, None] / 200.0
    for angle in [30, 45, 60]:
        good = hit & (normal >= np.cos(np.deg2rad(angle)))
        d[f"fit{angle}"] = (good & (half <= jaw)).any(1)
    d["fit_max"] = (hit & (normal >= 2**-0.5) & (half <= 0.05)).any(1)
    return d


def summarize():
    folder = dest if (dest / "planes.npz").exists() else here
    near = pd.read_csv(folder / "near.csv.gz")
    near["split"] = np.where(near.run == "random", "random", "sweep")
    grid = near[(near.split == "sweep") & near.group.isin(["A", "B"])]
    summary = grid.groupby(["object", "group"]).agg(
        n=("ok", "size"),
        grab=("ok", "sum"),
        no_force=("near_no_force", "sum"),
        distance_cm=("near_d_cm", "median"),
        tilt=("near_tilt_deg", "median"),
        forward_cos=("near_forward_cos", "median"),
        short_deg=("near_short_deg", "median"),
        gap_mm=("post_jaw_mm", "median"),
    )
    summary.to_csv(dest / "angles.csv", float_format="%.4f")
    print(summary.round(3).to_string())
    source = pd.concat([pd.read_csv(poses / f) for f in ["snapshots.csv.gz", "natural.csv.gz"]])
    source = source[source.object.isin(names)].merge(
        near, on=["run", "env_id", "object", "ok"], validate="many_to_one"
    )
    assert len(source) == sum(
        pd.read_csv(poses / f).object.isin(names).sum() for f in ["snapshots.csv.gz", "natural.csv.gz"]
    )
    parts = []
    with np.load(folder / "planes.npz") as hs:
        for name in names:
            recorded = trace(source[source.object == name].copy(), hs[name])
            changed = recorded.copy()
            keys = [f"r{i}" for i in range(9)]
            q = changed[keys].to_numpy().reshape(-1, 3, 3)
            q2 = q @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
            np.testing.assert_array_equal(q2[:, :, 2], q[:, :, 2])
            changed[keys] = q2.reshape(-1, 9)
            recorded["fit_turn90"] = trace(changed, hs[name]).fit45
            parts.append(recorded)
    r = pd.concat(parts)
    q = r[(r.split == "sweep") & (r.lag == 1)]
    counter = q.groupby(["object", "fit45", "fit_turn90"]).size().reset_index(name="n")
    counter.to_csv(dest / "turn90.csv", index=False)
    other = here.parent / "wide_v3_xdown_20261221"
    both = pd.read_csv(other / "closure.csv.gz")
    both = both[both.object.isin(names[:2])]
    top = both[(both.model == "w3_30") & (both.down <= 30)]
    print("Wide same top angle category")
    print(top.groupby(top.short_deg < 20).success.agg(["sum", "size"]))
    print(counter.to_string(index=False))
    r["quiet"] = np.where(r.lag == 1, r.quiet_1, r.quiet_3)
    r[
        [
            "object",
            "run",
            "env_id",
            "ok",
            "lag",
            "quiet",
            "dist_cm",
            "jaw_deg",
            "fit30",
            "fit45",
            "fit60",
            "fit_max",
            "fit_turn90",
        ]
    ].to_csv(dest / "checks.csv.gz", index=False)
    rows = []
    for (split, name, lag), group in r.groupby(["split", "object", "lag"]):
        for subset, s in [
            ("all", group),
            ("no_force", group[group.quiet]),
            ("near_candidate", group[group.dist_cm < 3]),
        ]:
            for col in ["fit30", "fit45", "fit60", "fit_max"]:
                f = s[col]
                rows.append(
                    dict(
                        split=split,
                        object=name,
                        lag=lag,
                        subset=subset,
                        test=col,
                        yes_ok=s.ok[f].sum(),
                        yes=f.sum(),
                        no_ok=s.ok[~f].sum(),
                        no=(~f).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(dest / "fit.csv", index=False)
    print(
        out.query("test=='fit45' and (subset=='all' or (split=='sweep' and lag==3))").to_string(index=False)
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        extract(Path(sys.argv[1]))
    summarize()
