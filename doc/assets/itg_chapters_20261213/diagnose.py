"""Offline diagnostics for ITG. Python >= 3.8 and NumPy. Never imports the simulator."""
from pathlib import Path
import csv
import hashlib
import io
import json
import os
import zipfile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

OUT = Path(__file__).resolve().parent
ARCHIVE = OUT.parent / "itg_hold_20261213" / "review.zip"
SHA = "2fa18fe907df7c980076f9be246ebe08a9fd8b398b38b148be0136d7c8f7a9a1"
TICKS = [4, 8, 10]
CAPS = [6, 8, 10, 16]


def read(archive, policy):
    def get(file):
        return archive.read(policy + "/" + file)

    summary = json.loads(get("summary.json"))
    s = summary["settings"]
    assert summary["checkpoint_step"] == 25000 and s["perception"] is None
    assert s["closure_radius_m"] == 0.2 and s["cameras"]["placeholder_front_mount"]
    with np.load(io.BytesIO(get("diagnostics.npz")), allow_pickle=False) as f:
        z = dict(f)
    rows = sorted(csv.DictReader(io.StringIO(get("episodes.csv").decode())),
                  key=lambda r: (int(r["wave"]), int(r["env_id"])))
    assert len(rows) == len(z["env_id"]) == 3000
    for key in ("wave", "env_id"):
        assert np.array_equal(z[key], [int(r[key]) for r in rows])
    for key, col in [("duration", "seconds"), ("post", "closure_s"), ("lift", "first_lift_s")]:
        assert np.allclose(z[key], [float(r[col] or "nan") for r in rows], equal_nan=True)
    z["object"] = np.array([r["object"] for r in rows])
    assert np.all(np.unique(z["object"], return_counts=True)[1] == 100)
    for key in ("success", "closure_found", "visible_at_closure"):
        z[key] = np.array([r[key] == "True" for r in rows])
    for key in ("max_gap_before_closure_s", "max_gap_after_closure_s"):
        z[key] = np.array([float(r[key] or "nan") for r in rows])
    assert np.array_equal(z["closure_found"], np.isfinite(z["post"]))
    assert all(r["visible_at_closure"] in ("True", "False") for r in rows if r["closure_found"] == "True")
    return z


def events(policy, z):
    closed, ok = z["closure_found"], z["success"]
    masks = {"all": np.ones_like(ok), "closed": closed,
             "outside_at_closing_step_end": closed & ~z["visible_at_closure"]}
    masks["outside_and_no_prior_gap"] = (masks["outside_at_closing_step_end"]
                                         & (z["max_gap_before_closure_s"] == 0))
    for part in ("before", "after"):
        gap = z["max_gap_" + part + "_closure_s"]
        assert np.isfinite(gap[closed]).all()
        for limit in (.25, .5, .75):
            masks["gap_%s_ge_%gs" % (part, limit)] = closed & (gap >= limit)
    # Last completed transition BEFORE the first qualifying finger-closing command.
    x, y = z["prev_x"], z["pre_x"]
    assert np.isfinite(x[closed, 6:36]).all() and np.isfinite(y[closed, 6:36]).all()
    dd = y[:, 6:36].min(1) - x[:, 6:36].min(1)
    for mm in (2, 5, 10):
        masks["distance_rise_gt_%dmm" % mm] = closed & (dd > mm / 1000)
    # Stronger check: a previous sampled decrease AND a later increase in this episode.
    h = z["history4"]
    early_drop = (h[:, 1:4] - h[:, :3] > 0.005).any(1)
    masks["early_drop_then_rise_gt_5mm"] = closed & (z["step_pre"] > 4) & early_drop & (dd > .005)
    masks["rise_gt_5mm_and_index_changed"] = (closed & (dd > .005)
                                              & (x[:, 6:36].argmin(1) != y[:, 6:36].argmin(1)))
    if policy != "C":
        masks["static_rise_gt_50ms"] = closed & (y[:, 4] - x[:, 4] > .05)
    for name, m in masks.items():
        yield [policy, name, int(m.sum()), int((m & ok).sum()), int((m & ~ok).sum())]


def design(z, controls):
    """Same baseline per tick across all specifications of the extra dynamic term."""
    stages = []
    for t in TICKS:
        a = z["active%d" % t]
        assert np.all(z["step_pre"][a & z["closure_found"]] >= t)
        h = z["history%d" % t][a].astype(float)
        d, origin, static, speed = h[:, ::4].T
        tau = z["state%d" % t][a, 3].astype(float)
        assert np.array_equal(static, z["state%d" % t][a, 4])
        u = tau - static
        baseline = [np.ones(len(h)), h]
        if controls == "squares":
            baseline.extend([d*d, static*static])
        if controls == "interactions":
            cur = [d, origin, static, speed]
            baseline.extend([v*w for j, v in enumerate(cur) for w in cur[j:]])
        rhs = [np.where(z["success"][a], np.minimum(z["duration"][a], cap), cap)
               - z["start%d" % t][a] for cap in CAPS]
        # Columns are indexed relative to the end of the outcome block.
        rhs.extend([u, u*t, u*t*t, u*d, u*d*d, u*static, u*static*static,
                    u*speed, u*speed*speed, u*u, u*u*u])
        rhs.extend([u*(t == k) for k in TICKS])
        rhs.extend([static*d, static*speed])
        stages.append((a, np.column_stack(baseline), np.column_stack(rhs)))
    return stages


MODELS = {"shared": [0], "step_linear": [0, 1], "step_quad": [0, 1, 2],
          "distance_linear": [0, 3], "distance_quad": [0, 3, 4],
          "static_linear": [0, 5], "static_quad": [0, 5, 6],
          "speed_linear": [0, 7], "speed_quad": [0, 7, 8],
          "delta_cubic": [0, 9, 10], "step_buckets": [11, 12, 13],
          "step_plus_static": [0, 1, 5], "step_plus_distance": [0, 1, 3],
          "distance_plus_static": [0, 3, 5],
          "step_plus_speed": [0, 1, 7], "distance_plus_speed": [0, 3, 7],
          "static_plus_speed": [0, 5, 7],
          "buckets_plus_distance": [11, 12, 13, 3], "buckets_plus_static": [11, 12, 13, 5],
          "buckets_plus_speed": [11, 12, 13, 7],
          "no_dynamic": [], "shared_plus_static_terms": [0, 14, 15]}


def ols(x, y):
    return np.linalg.lstsq(x, y, rcond=1e-9)[0]


def scores(policy, z, controls, fold, audit, strata):
    # Frisch-Waugh-Lovell: partial out the tick-specific baseline on training rows
    # for EACH candidate column, then learn the common coefficients across ticks.
    stages = design(z, controls)
    groups = z[fold]
    errors, objects, bands = [], [], []
    split_speed = controls == "squares" and fold == "object"
    for held_out in np.unique(groups):
        residuals, train = [], []
        for t, (a, x, rhs) in zip(TICKS, stages):
            tr = groups[a] != held_out
            train.append(tr)
            residuals.append(rhs - x @ ols(x[tr], rhs[tr]))
            objects.extend(z["object"][a][~tr])
            if split_speed:
                speed = z["history%d" % t][a, 12]
                limits = np.quantile(speed[tr], [1/3, 2/3])
                bands.extend(zip([t]*int((~tr).sum()), np.searchsorted(limits, speed[~tr])))
        r, tr = np.vstack(residuals), np.concatenate(train)
        y, features = r[:, :len(CAPS)], r[:, len(CAPS):]
        fold_errors = []
        for cols in MODELS.values():
            v = features[:, cols]
            if controls == "interactions" and cols == MODELS["shared_plus_static_terms"]:
                # Both static interactions are already present separately at each tick.
                v = features[:, [0]]
            weights = ols(v[tr], y[tr])
            pred = v[~tr] @ weights
            if split_speed:
                for name in ("buckets_plus_speed", "distance_plus_speed"):
                    if cols == MODELS[name]:
                        parameters = [*np.round(weights[:, CAPS.index(8)], 8)]
                        if name == "distance_plus_speed":
                            parameters.insert(2, "")
                        audit.append([policy, held_out, name, *parameters])
            fold_errors.append((pred - y[~tr])**2)
        errors.append(np.stack(fold_errors, axis=2))
    e = np.concatenate(errors)
    objects = np.asarray(objects)
    assert np.isfinite(e).all() and len(e) == sum(int(a.sum()) for a, _, _ in stages)
    keys = list(MODELS)
    # Three distinct ticks allow exact interpolation of three independent slopes.
    assert np.allclose(e[:, :, keys.index("step_quad")], e[:, :, keys.index("step_buckets")],
                       atol=1e-8, rtol=1e-8)
    if split_speed:
        ticks, bins = np.asarray(bands).T
        for t in TICKS:
            for b, label in enumerate(["low", "middle", "high"]):
                ix = (ticks == t) & (bins == b)
                err = e[ix, CAPS.index(8), :].mean(0)
                base, shared, joint = [err[keys.index(k)] for k in
                                       ("no_dynamic", "shared", "distance_plus_speed")]
                strata.append([policy, t, label, ix.sum(), *np.round(np.sqrt([base, shared, joint]), 7),
                               round(100*(1-joint/base), 5), round(100*(1-joint/shared), 5)])
    mse = e.mean(0)
    by_obj = np.stack([e[objects == o].mean(0) for o in np.unique(objects)])
    for i, cap in enumerate(CAPS):
        for j, name in enumerate(keys):
            if controls == "interactions" and name == "shared_plus_static_terms":
                continue
            yield [policy, controls, fold, cap, len(e), name, len(MODELS[name]),
                   round(np.sqrt(mse[i, j]), 8), round(100*(1-mse[i, j]/mse[i, 0]), 6),
                   int((by_obj[:, i, j] + 1e-10 < by_obj[:, i, 0]).sum()),
                   int((by_obj[:, i, j] + 1e-10 < by_obj[:, i, keys.index("step_buckets")]).sum())]


def write(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


def main():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == SHA
    counts, fits, audit, strata = [], [], [], []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for policy in ["pos", "pose", "C"]:
            z = read(archive, policy)
            counts.extend(events(policy, z))
            if policy != "C":
                for controls in ("history", "squares", "interactions"):
                    for fold in ("object", "wave"):
                        fits.extend(scores(policy, z, controls, fold, audit, strata))
    write("events.csv", "policy event count held failed", counts)
    write("fits.csv", "policy controls fold cap_s n model extra_params rmse_s mse_gain_pct better_objects better_than_buckets", fits)
    write("coefficients.csv", "policy held_out model beta4_or_const beta8_or_distance beta10 beta_speed", audit)
    write("speed.csv", "policy tick speed_tercile n base_rmse shared_rmse joint_rmse gain_vs_base_pct gain_vs_shared_pct", strata)
    print("Validated 9,000 episodes. Wrote %d event rows and %d model rows." % (len(counts), len(fits)))


if __name__ == "__main__":
    main()

