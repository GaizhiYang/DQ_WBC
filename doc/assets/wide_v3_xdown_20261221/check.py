"""Read one or more instrumented first-wave Level02 evaluations from sense.py.
Run from the repo root with the isaac Python. Do not use this file for training.
"""
import sys, re, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HIGH = Path("DQ_high-level").resolve()
sys.path.insert(0, str(HIGH))
from utils.d1_piper_robot import load_d1_piper_spec
spec = load_d1_piper_spec()
STEP_MS = 5


def process(f):
    tag = f.name
    df = pd.read_csv(f / "episodes.csv").sort_values("env_id").reset_index(drop=True)
    n, E = len(df), np.arange(len(df))
    meta = json.loads((f / "summary.json").read_text())
    ck, settings = meta["checkpoint_step"], meta["settings"]
    names = meta["objects"]
    assert ck in (15000, 20000, 30000), ck
    assert len(names) > 0
    assert n == len(names) * settings["episodes_per_object"]
    assert settings["episodes_per_object"] == settings["envs_per_object"]
    assert np.array_equal(E, df.env_id) and df.wave.nunique() == 1
    run = Path(meta["run_dir"])
    if not run.exists():
        run = HIGH / "DQ_teacher" / run.parent.name / run.name
    args = json.loads((run / "teacher_run.json").read_text())["arguments"]
    version = Path(args["shape_bank"]).stem[len("inputs_"):]
    assert version in ("v3_45_xdown", "v2", "v2_45"), version
    label = re.fullmatch(r"([wa])([23])_(15|20|30)_(\d+)", tag)
    if label:
        assert bool(args["hybrid_grasp"]) == (label[1] == "w")
        assert version[1] == label[2] and ck == int(label[3]) * 1000 and len(names) == int(label[4])
    log = f.with_suffix(".log").read_text()
    assert "Saved {} episodes".format(n) in log and not re.search(
        "out of memory|overflow|buffer too small|illegal memory|CUDA error|lost contacts|dropped contacts|fail to allocate",
        log, re.I)
    end = df.steps.to_numpy()
    failures = set()
    for step, envs in re.findall(r"\[PhysX\] Level02 env_step=(\d+) failed=\d+ env=(\[.*?\])", log):
        failures.update(i for i in json.loads(envs) if int(step) - ck < end[i])
    assert failures == set(df.loc[df.outcome == "physics_failed", "env_id"]), failures
    print(tag, "flagged unstable episodes", sorted(failures), flush=True)
    z = np.load(f / "traces.npz")
    with np.load(f / "table.npz") as tab:
        table = dict(tab)
    h = z["h"]
    ticks = z["ticks"] * 4
    t = ticks * 0.005
    assert (f / "wheel.bin").stat().st_size == int(ticks[-1]) * n * 63 * 4
    assert np.array_equal(z["names"], names)
    assert np.array_equal(df.object, z["names"][E % len(names)])
    with np.load(HIGH / args["shape_bank"]) as bank:
        np.testing.assert_array_equal(z["g"], np.stack([bank["grasp/" + name] for name in names]))
        if version == "v3_45_xdown":
            assert bank["metadata/tcp_x_down"].item() is True and bank["metadata/grasp_frame"].item() == "piper_tcp"
    np.testing.assert_allclose(table["walls"][:, 0, 2] + table["half"][0, 2], z["height"] - 0.05, atol=2e-5)
    np.testing.assert_allclose(table["lower"], spec.lower[16:22], atol=2e-5)
    np.testing.assert_allclose(table["upper"], spec.upper[16:22], atol=2e-5)
    assert table["names"].tolist() == list(spec.arm_joint_names)
    start = np.column_stack([h[0, :, :29], z["q"], z["height"], z["belt"], table["walls"].reshape(n, -1)])
    df["init"] = [hashlib.sha256(row.tobytes()).hexdigest()[:24] for row in start]
    df["case"], df["bank"], df["height"], df["ck"] = tag, version, z["height"], ck
    df["belt_mps"] = z["belt"].reshape(-1)
    had = df.closure_found.to_numpy()
    pre = np.array([abs(t - v).argmin() - 1 if np.isfinite(v) else 0 for v in df.closure_s])
    np.testing.assert_allclose(t[pre[had] + 1], df.closure_s[had], atol=1e-5)
    done, close = ticks[end], ticks[pre]
    assert (close[had] < done[had]).all()
    np.testing.assert_allclose(t[end], df.seconds, atol=1e-5)
    v = h[pre, E]
    R = Rotation.from_quat(v[:, 40:44]).as_matrix()
    root = Rotation.from_quat(v[:, 19:23])
    delta = v[:, :3] - v[:, 16:19] - root.apply(np.array(spec.arm_base_position))
    dist = np.linalg.norm(delta[:, :2], axis=1)
    for k, data in dict(
        close_time=t[pre],
        down=np.degrees(np.arccos(np.clip(-R[:, 2, 2], -1, 1))),
        x_elevation_deg=np.degrees(np.arcsin(np.clip(R[:, 2, 0], -1, 1))),
        base_x=-v[:, 16],
        reach_xy=dist,
        radial=(delta[:, :2] * R[:, :2, 2]).sum(1) / dist,
    ).items():
        df[k] = np.where(had, data, np.nan)
    shoulder = v[:, 16:19] + root.apply([0.20, 0.0, 0.213])
    wrist = v[:, :3] - 0.191 * R[:, :, 2]
    df["wrist_forward_m"] = np.where(had, 0.191 * R[:, 0, 2], np.nan)
    df["arm_span_m"] = np.where(had, np.linalg.norm(wrist - shoulder, axis=1), np.nan)
    # Preserve the original 20261220 geometric and contact-force tests.
    wall = table["walls"][:, 0]
    half = table["half"][0]
    min_margin = np.full((n, 6), np.inf)
    count = np.zeros((n, 4), "i4")
    sensitivity = np.zeros((n, 6), bool)
    jclose = np.degrees(np.minimum(v[:, 44:50] - table["lower"], table["upper"] - v[:, 44:50]))
    diagnostics = []
    counter = {k:np.zeros(n, "i4") for k in (
        "wheel", "before", "wheel_10N", "j5_and_wheel", "any", "any_before")}
    joint = {k:np.zeros((n, 6), "i4") for k in ("lo", "hi", "before")}
    first = {k:np.full(n, np.inf) for k in ("wheel", "j5", "any")}
    press, chassis = np.zeros(n, bool), np.zeros(n, bool)
    gap_min, gap_close = np.full(n, np.inf), np.full(n, np.nan)
    impulse, peak_max = np.zeros(n), np.zeros(n)
    # Read contiguous blocks of 32 ticks, never map the full trajectory.
    with (f / "wheel.bin").open("rb") as data:
        for i in range(0, ticks[-1], 32):
            a = np.fromfile(data, dtype="f4", count=32*n*63).reshape(-1,n,63)
            ix = np.arange(i, i+len(a))[:,None]
            valid = ix < done
            before = (ix < close) & had
            high = np.flatnonzero((ticks > i) & (ticks <= i+len(a)))
            if len(high):
                np.testing.assert_allclose(a[ticks[high]-i-1, :, 46:52], h[high, :, 44:50], atol=1e-5)
                np.testing.assert_allclose(a[ticks[high]-i-1, :, 53:56], h[high, :, :3], atol=1e-5)
            chassis |= (valid & (a[..., 52] > 0)).any(0)
            u = a[:, :, :40].reshape(len(a), n, 4, 10)
            X, Y, Z, W = u[..., 3:7].transpose(3, 0, 1, 2)
            ry = 2 * (X * Y - Z * W)
            rz = 2 * (X * Z + Y * W)
            axis = rz * (1 - 2 * 0.699716075347**2) - ry * (2 * 0.714421034056 * 0.699716075347)
            cx = u[..., 0] + ry * np.array([0.025, -0.025, 0.025, -0.025], dtype="f4")
            xmax = cx + 0.087 * np.sqrt(np.maximum(1 - axis**2, 0)) + 0.02 * abs(axis)
            gap4 = wall[None, :, None, 0] - half[0] - xmax
            in_box = (abs(u[..., 1] - wall[None, :, None, 1]) < half[1] - 0.12) & (
                abs(u[..., 2] - wall[None, :, None, 2]) < half[2] - 0.12)
            gap4 = np.where(in_box, gap4, 10.0)
            gap = gap4.min(2)
            force, reaction = -u[..., 7], a[:, :, 40]

            def detect(space, th, atol=0.05):
                near = (gap4 <= space) & (force > 0)
                summed = np.where(near, force, 0.0).sum(2)
                return valid & (reaction > th) & (summed > th) & (
                    abs(reaction - summed) < np.maximum(0.1, atol * reaction))

            hit = detect(0.003, 1.0)
            count += ((gap4 <= 0.003) & (force > 1) & hit[:, :, None]).sum(0)
            peak = np.where(hit, reaction, 0)
            peak_max = np.maximum(peak_max, peak.max(0))
            impulse += peak.sum(0,dtype=np.float64)*0.005
            gap_min = np.minimum(gap_min, np.where(valid, gap, np.inf).min(0))
            at = np.where((ix == close-1) & had)
            press[at[1]] = hit[at]
            gap_close[at[1]] = gap[at]
            for col, signal in enumerate([detect(0.001,1), detect(0.005, 1), detect(0.003,10),
                detect(0.003,1,0.001), ((force > 1) & (gap4 <= 0.005)).any(2) & (reaction > 1),
                (force > 1).any(2) & (reaction > 1)]):
                sensitivity[:, col] |= (valid & signal).any(0)
            q = a[:, :, 46:52]
            lo, hi = np.degrees(q - table["lower"]), np.degrees(table["upper"] - q)
            margin = np.minimum(lo, hi)
            min_margin = np.minimum(min_margin, np.where(valid[:, :, None], margin, 999).min(0))
            near = (margin < 5) & valid[..., None]
            joint["lo"] += ((lo < 5) & valid[...,None]).sum(0)
            joint["hi"] += ((hi < 5) & valid[...,None]).sum(0)
            joint["before"] += (near & before[..., None]).sum(0)
            any_joint = near.any(2)
            for key, mask in dict(wheel=hit, before=hit & before, wheel_10N=peak > 10,
                j5_and_wheel=hit & near[...,4], any=any_joint, any_before=any_joint & before).items():
                counter[key] += mask.sum(0)
            for key, mask in dict(wheel=hit, j5=near[...,4], any=any_joint).items():
                first[key] = np.minimum(first[key], np.where(mask.any(0), i+1+mask.argmax(0), np.inf))
            diagnostics.append([np.sum(valid[:, :, None] & ~in_box & (force > 1)),
                               np.sum(valid & (reaction > 1)), np.sum(hit)])
    assert np.array_equal(chassis, df.chassis_collision.to_numpy())
    print(tag, "sensitivity", sensitivity.sum(0), "outside, side, paired", np.sum(diagnostics, axis=0))
    assert np.isfinite(min_margin).all()
    for key, arr in counter.items():
        arr = arr * STEP_MS
        df[key+"_ms"] = np.where(had,arr,np.nan) if "before" in key else arr
    for key, arr in first.items():
        df[key+"_s"] = np.where(np.isfinite(arr), arr*0.005, np.nan)
    df["wheel"] = counter["wheel"] > 0
    df["press_at_close"] = press
    df["touch_before"] = counter["before"] > 0
    df["front"] = count[:, :2].sum(1) > 0
    df["impulse_Ns"], df["peak_N"] = impulse, peak_max
    df["gap_min_mm"], df["gap_close_mm"] = gap_min*1000, gap_close*1000
    for col, name in enumerate(["1mm", "5mm", "10N", "tight", "broad", "force"]):
        df["test_" + name] = sensitivity[:, col]
    for col, name in enumerate(["FL", "FR", "RL", "RR"]):
        df[name] = count[:, col] * STEP_MS
    df["any_close_deg"] = np.where(had, jclose.min(1), np.nan)
    df["any_min_deg"] = min_margin.min(1)
    df = df.copy()
    for j in range(6):
        k = j + 1
        df[f"joint{k}_close"] = np.where(had, jclose[:, j], np.nan)
        df[f"joint{k}_min"] = min_margin[:, j]
        df[f"q{k}"] = np.where(had, np.degrees(v[:, 44+j]), np.nan)
        df[f"j{k}_close_side"] = np.where(had & (jclose[:,j] < 5),
             np.where(v[:,44+j] > (table["upper"][j]+table["lower"][j])/2, "upper","lower"), "-")
        df[f"j{k}_lo_ms"] = joint["lo"][:,j] * STEP_MS
        df[f"j{k}_hi_ms"] = joint["hi"][:,j] * STEP_MS
        df[f"j{k}_ms"] = (joint["lo"][:,j] + joint["hi"][:,j]) * STEP_MS
        df[f"j{k}_before_ms"] = np.where(had, joint["before"][:,j]*STEP_MS, np.nan)
    assert np.array_equal(df.any_min_deg < 5, df.any_ms > 0)
    print(tag, "n, success, chassis, wheel, closure, J5 close, J5 ever, any close, any ever, X up close", n,
          df.success.sum(),df.chassis_collision.sum(),df.wheel.sum(),had.sum(),(df.joint5_close < 5).sum(),
          (df.joint5_min < 5).sum(),(df.any_close_deg < 5).sum(), (df.any_ms>0).sum(),(df.x_elevation_deg>0).sum())
    df.to_csv(f.parent / (tag + ".csv.gz"), index=False, float_format="%.8g")


if __name__ == "__main__":
    for k in sys.argv[1:]:
        process(Path(k))
