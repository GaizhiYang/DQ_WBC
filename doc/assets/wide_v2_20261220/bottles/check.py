"""Read sweep.py traces, checking matched scenes, restrictions, and close timing."""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

BANK = Path("DQ_high-level/data/asset/d1_shapes/inputs_v2.npz")
CASES = ["full", "exclude_top", "top", "side"]
OBJECTS = ["bleach_cleanser", "blue_moon", "magic_clean", "potato_chip_1"]


def angle(x):
    return np.degrees(np.arccos(np.clip(x, -1, 1)))


def mat(q):
    return Rotation.from_quat(q).as_matrix()


def analyze(root, name):
    folder = root / name
    log = folder.with_suffix(".log").read_text()
    assert hashlib.sha256(BANK.read_bytes()).hexdigest() in log
    assert not re.search(
        "out of memory|overflow|buffer too small|illegal memory|CUDA error|lost contacts|dropped contacts|fail to allocate",
        log,
        re.I,
    )
    df = pd.read_csv(folder / "episodes.csv").sort_values("env_id").reset_index(drop=True)
    ck = json.loads((folder / "summary.json").read_text())["checkpoint_step"]
    assert ck == 15000 and f"Saved {len(df)} episodes:" in log
    end = df.steps.to_numpy()
    for step, envs in re.findall(r"\[PhysX\] Level02 env_step=(\d+) failed=\d+ env=(\[.*?\])", log):
        assert all(int(step) - ck > end[i] for i in json.loads(envs))
    assert "physics_failed" not in set(df.outcome)
    z = dict(np.load(folder / "traces.npz"))
    h, lo, ticks = z["h"], z["lo"], z["ticks"]
    t = ticks * z["dt"]
    assert np.isclose(z["dt"], 0.02)
    ids = np.arange(len(df))
    slot = ids % len(z["names"])
    assert np.array_equal(df.env_id, ids) and np.array_equal(df.object, z["names"][slot])
    with np.load(BANK) as bank:
        np.testing.assert_array_equal(z["g"], np.stack([bank["grasp/" + k] for k in z["names"]]))
    init = np.column_stack((h[0, :, :29], z["q"], z["belt"], z["height"]))
    pre = np.array([abs(t - v).argmin() - 1 if np.isfinite(v) else 0 for v in df.closure_s])
    ok = df.closure_found.to_numpy()
    np.testing.assert_allclose(t[pre[ok] + 1], df.closure_s[ok], atol=1e-5)
    np.testing.assert_allclose(t[end], df.seconds, atol=1e-5)
    np.testing.assert_allclose(lo[ticks[1:] - 1, :, :3], h[1:, :, :3], atol=1e-5)
    out = df[["env_id", "object", "success", "outcome", "closure_found"]].copy()
    out["case"] = name
    if name in CASES:
        assert len(ids) == 720 and list(z["names"]) == OBJECTS
        a = dict(np.load(folder / "choices.npz"))
        mode, ix = a["mode"], a["ix"]
        active = (np.arange(len(mode))[:, None] < end) & (mode != 31)
        assert mode.shape == (len(t) - 1, len(ids)) and not mode[0].any()
        assert a["allowed"][slot, ix][active].all()
        with np.load(BANK) as bank:
            np.testing.assert_array_equal(
                a["tilt"], np.stack([bank["screen/tilt_deg/" + k] for k in OBJECTS])
            )
        print(name, "allowed", a["allowed"].sum(1), "actions checked", active.sum())
    else:
        assert len(ids) == 1560
    delta = h[:, :, :3] - h[:, :, 3:6]
    for cm in [100, 60, 30]:
        reach = np.linalg.norm(delta, axis=-1) < cm / 100
        first = reach.argmax(0)
        valid = reach.any(0) & (first <= pre) & ok
        index = (first, ids)
        out[f"wrist_{cm}"] = np.where(valid, angle(-mat(h[index][:, 40:44])[:, 2, 2]), np.nan)
        if name in CASES:
            out[f"bank_{cm}"] = np.where(valid, a["tilt"][slot, ix[index]], np.nan)
        if cm == 30:
            diff = delta[index] - delta[pre, ids]
            path = np.degrees(np.arctan2(np.linalg.norm(diff[:, :2], axis=1), diff[:, 2]))
            out["path"] = np.where(valid, path, np.nan)
    if name in CASES:
        for label, step in [("30cm", first), ("2steps", pre - 2), ("close", pre)]:
            index = step.clip(0, len(ix) - 1), ids
            use = valid if label == "30cm" else (ok & (step >= 0))
            root_r = mat(h[index][:, 19:23])
            for key, tag in [("R", "nominal"), ("r", "target"), ("rc", "previous")]:
                rot = root_r @ a[key][index]
                out[f"{tag}_{label}"] = np.where(use, angle(-rot[:, 2, 2]), np.nan)
            out[f"hand_{label}"] = np.where(use, angle(-mat(h[index][:, 40:44])[:, 2, 2]), np.nan)
            out[f"ms_{label}"] = np.where(use, (t[pre] - t[index[0]]) * 1000, np.nan)
    for ms in [-300, 0, 200, 400]:
        i = ticks[pre] + ms // 20 - 1
        valid = ok & (i >= 0) & (i < ticks[end])
        v = lo[i.clip(0, len(lo) - 1), ids]
        tcp, obj = mat(v[:, 3:7]), mat(v[:, 10:14])
        local = obj.transpose(0, 2, 1) @ tcp
        p = np.einsum("nji,nj->ni", obj, v[:, :3] - v[:, 7:10])
        measures = dict(
            wrist=angle(-tcp[:, 2, 2]),
            tilt=angle(obj[:, 2, 2]),
            axis=angle(-local[:, 2, 2]),
            jaw=90 - angle(abs(local[:, 2, 1])),
            radial_mm=np.linalg.norm(p[:, :2], axis=1) * 1000,
            z_cm=p[:, 2] * 100,
            opening_mm=v[:, 14] * 1000,
            both=(v[:, 15:17] > 0.15).all(1),
        )
        for key, x in measures.items():
            out[f"{key}_{ms}ms"] = np.where(valid, x, np.nan)
    if name in CASES:
        out["bank_close"] = np.where(ok, a["tilt"][slot, ix[pre, ids]], np.nan)
    return out, init


if __name__ == "__main__":
    for folder, names, target in [
        (sys.argv[1], CASES, "masks"),
        (sys.argv[2], ["wide", "aligned"], "approach"),
    ]:
        results = []
        for name in names:
            frame, scene = analyze(Path(folder), name)
            if results:
                np.testing.assert_array_equal(initial, scene)
            else:
                initial = scene
            results.append(frame)
        df = pd.concat(results, ignore_index=True)
        df.to_csv(Path(__file__).parent / (target + ".csv.gz"), index=False, float_format="%.7g")
        print(target, "matched", len(initial), "scenes")
