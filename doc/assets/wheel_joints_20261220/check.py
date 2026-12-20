import sys, re, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path("DQ_high-level").resolve()))
from utils.d1_piper_robot import load_d1_piper_spec

spec = load_d1_piper_spec()


def process(f):
    tag = f.name
    df = pd.read_csv(f / "episodes.csv").sort_values("env_id").reset_index(drop=True)
    n = len(df)
    E = np.arange(n)
    assert n == 1560 and np.array_equal(E, df.env_id)
    log = f.with_suffix(".log").read_text()
    ck = json.loads((f / "summary.json").read_text())["checkpoint_step"]
    assert "Saved 1560 episodes" in log and not re.search(
        "out of memory|overflow|buffer too small|illegal memory|CUDA error|lost contacts|dropped contacts|fail to allocate",
        log,
        re.I,
    )
    end = df.steps.to_numpy()
    failures = set()
    for step, envs in re.findall(r"\[PhysX\] Level02 env_step=(\d+) failed=\d+ env=(\[.*?\])", log):
        # The simulator checks velocities before post_physics_step increments the counter.
        failures.update(i for i in json.loads(envs) if int(step) - ck < end[i])
    assert failures == set(df.loc[df.outcome == "physics_failed", "env_id"])
    print(tag, "excluded unstable episodes", sorted(failures))
    z = np.load(f / "traces.npz")
    table = np.load(f / "table.npz")
    x = np.memmap(f / "wheel.bin", dtype="f4", mode="r").reshape(-1, n, 63)
    h = z["h"]
    ticks = z["ticks"] * 4
    t = ticks * 0.005
    assert len(x) == ticks[-1]
    np.testing.assert_allclose(x[ticks[1:] - 1, :, 46:52], h[1:, :, 44:50], atol=1.0e-5)
    np.testing.assert_allclose(x[ticks[1:] - 1, :, 53:56], h[1:, :, :3], atol=1.0e-5)
    assert np.array_equal(df.object, z["names"][E % 26])
    version = "v2" if tag in ("wide", "aligned") else "v1"
    with np.load(f"DQ_high-level/data/asset/d1_shapes/inputs_{version}.npz") as bank:
        np.testing.assert_array_equal(z["g"], np.stack([bank["grasp/" + name] for name in z["names"]]))
    assert ck == (15000 if tag in ("wide", "aligned", "v1", "i45") else 30000)
    np.testing.assert_allclose(
        table["walls"][:, 0, 2] + table["half"][0, 2], z["height"] - 0.05, atol=2e-5
    )
    np.testing.assert_allclose(table["lower"], spec.lower[16:22], atol=2e-5)
    np.testing.assert_allclose(table["upper"], spec.upper[16:22], atol=2e-5)
    assert table["names"].tolist() == list(spec.arm_joint_names)
    start = np.column_stack([h[0, :, :29], z["q"], z["height"], z["belt"], table["walls"].reshape(n, -1)])
    df["init"] = [hashlib.sha256(row.tobytes()).hexdigest()[:24] for row in start]
    df["case"] = tag
    df["bank"] = version
    df["height"] = z["height"]
    df["ck"] = ck
    had = df.closure_found.to_numpy()
    pre = np.array([abs(t - v).argmin() - 1 if np.isfinite(v) else 0 for v in df.closure_s])
    np.testing.assert_allclose(t[pre[had] + 1], df.closure_s[had], atol=1e-5)
    done = ticks[end]
    close = ticks[pre]
    active = np.arange(len(x))[:, None] < done
    assert np.array_equal((active & (x[:, :, 52] > 0)).any(0), df.chassis_collision.to_numpy())
    v = h[pre, E]
    R = Rotation.from_quat(v[:, 40:44]).as_matrix()
    root = Rotation.from_quat(v[:, 19:23])
    delta = v[:, :3] - v[:, 16:19] - root.apply(np.array(spec.arm_base_position))
    dist = np.linalg.norm(delta[:, :2], axis=1)
    for k, data in dict(
        close_time=t[pre],
        down=np.degrees(np.arccos(-R[:, 2, 2])),
        base_x=-v[:, 16],
        reach_xy=dist,
        radial=(delta[:, :2] * R[:, :2, 2]).sum(1) / dist,
    ).items():
        df[k] = np.where(had, data, np.nan)
    # World X is the direction from the robot to the near edge.
    shoulder = v[:, 16:19] + root.apply([0.20, 0.0, 0.213])
    wrist = v[:, :3] - 0.191 * R[:, :, 2]
    df["wrist_forward_m"] = np.where(had, 0.191 * R[:, 0, 2], np.nan)
    df["arm_span_m"] = np.where(had, np.linalg.norm(wrist - shoulder, axis=1), np.nan)
    # Exact world X support of each wheel's ideal MJCF cylinder. Use the left
    # side wall for a robot starting on the -X side of the conveyor.
    wall = table["walls"][:, 0]
    half = table["half"][0]
    hit = np.zeros_like(active)
    peak = np.zeros(active.shape, "f4")
    gap = np.empty(active.shape, "f4")
    min_margin = np.full((n, 6), np.inf)
    j5near = np.zeros_like(active)
    count = np.zeros((n, 4), "i4")
    sensitivity = np.zeros((n, 6), bool)
    jclose = np.degrees(np.minimum(v[:, 44:50] - table["lower"], table["upper"] - v[:, 44:50]))
    diagnostics = []
    for i in range(0, len(x), 64):
        sl = slice(i, i + 64)
        a = x[sl]
        valid = active[sl]
        u = a[:, :, :40].reshape(len(a), n, 4, 10)
        X, Y, Z, W = u[..., 3:7].transpose(3, 0, 1, 2)
        ry = 2 * (X * Y - Z * W)
        rz = 2 * (X * Z + Y * W)
        axis = rz * (1 - 2 * 0.699716075347**2) - ry * (2 * 0.714421034056 * 0.699716075347)
        cx = u[..., 0] + ry * np.array([0.025, -0.025, 0.025, -0.025], dtype="f4")
        xmax = cx + 0.087 * np.sqrt(np.maximum(1 - axis**2, 0)) + 0.02 * abs(axis)
        gap4 = wall[None, :, None, 0] - half[0] - xmax
        in_box = (abs(u[..., 1] - wall[None, :, None, 1]) < half[1] - 0.12) & (
            abs(u[..., 2] - wall[None, :, None, 2]) < half[2] - 0.12
        )
        gap4 = np.where(in_box, gap4, 10.0)
        gap[sl] = gap4.min(2)
        force = -u[..., 7]
        reaction = a[:, :, 40]

        def detect(space, th, atol=0.05):
            near = (gap4 <= space) & (force > 0)
            summed = np.where(near, force, 0.0).sum(2)
            return (
                valid
                & (reaction > th)
                & (summed > th)
                & (abs(reaction - summed) < np.maximum(0.1, atol * reaction))
            )

        hit[sl] = ok = detect(0.003, 1.0)
        count += ((gap4 <= 0.003) & (force > 1) & ok[:, :, None]).sum(0)
        peak[sl] = np.where(ok, reaction, 0)
        for col, signal in enumerate(
            [
                detect(0.001, 1),
                detect(0.005, 1),
                detect(0.003, 10),
                detect(0.003, 1, 0.001),
                ((force > 1) & (gap4 <= 0.005)).any(2) & (reaction > 1),
                (force > 1).any(2) & (reaction > 1),
            ]
        ):
            sensitivity[:, col] |= (valid & signal).any(0)
        margin = np.degrees(np.minimum(a[:, :, 46:52] - table["lower"], table["upper"] - a[:, :, 46:52]))
        min_margin = np.minimum(min_margin, np.where(valid[:, :, None], margin, 999).min(0))
        j5near[sl] = (margin[:, :, 4] < 5) & valid
        diagnostics.append(
            [
                np.sum(valid[:, :, None] & ~in_box & (force > 1)),
                np.sum(valid & (reaction > 1)),
                np.sum(ok),
            ]
        )
    print(
        tag,
        "force detected sensitivity checks",
        sensitivity.sum(0),
        "frames outside, total side, paired",
        np.sum(diagnostics, axis=0),
    )
    hit_any = hit.any(0)
    when = hit.argmax(0) + 1
    df["wheel"] = hit_any
    df["wheel_ms"] = hit.sum(0) * 5
    df["wheel_s"] = np.where(hit_any, when * 0.005, np.nan)
    df["press_at_close"] = hit[close - 1, E] & had
    df["touch_before"] = hit_any & had & (when <= close)
    df["before_ms"] = np.where(had, (hit & (np.arange(len(hit))[:, None] < close)).sum(0) * 5, np.nan)
    df["wheel_10N_ms"] = (peak > 10).sum(0) * 5
    df["front"] = count[:, :2].sum(1) > 0
    df["impulse_Ns"] = peak.sum(0) * 0.005
    df["peak_N"] = peak.max(0)
    df["gap_min_mm"] = np.where(active, gap, np.inf).min(0) * 1000
    df["gap_close_mm"] = np.where(had, gap[close - 1, E] * 1000, np.nan)
    df["j5_ms"] = j5near.sum(0) * 5
    df["j5_s"] = np.where(j5near.any(0), (j5near.argmax(0) + 1) * 0.005, np.nan)
    df["j5_and_wheel_ms"] = (hit & j5near).sum(0) * 5
    for col, name in enumerate(["1mm", "5mm", "10N", "tight", "broad", "force"]):
        df["test_" + name] = sensitivity[:, col]
    for col, name in enumerate(["FL", "FR", "RL", "RR"]):
        df[name] = count[:, col] * 5
    for j in range(6):
        df["joint%d_close" % (j + 1)] = np.where(had, jclose[:, j], np.nan)
        df["joint%d_min" % (j + 1)] = min_margin[:, j]
    df["q5"] = np.where(had, np.degrees(v[:, 48]), np.nan)
    print(
        "success, chassis, wheel, before, at close, J5 close, ever, arms close",
        df.success.sum(),
        df.chassis_collision.sum(),
        hit_any.sum(),
        df.touch_before.sum(),
        df.press_at_close.sum(),
        (df.joint5_close < 5).sum(),
        (df.joint5_min < 5).sum(),
        (jclose[had].min(1) < 5).sum(),
    )
    print(
        "wheel medians during contact episodes",
        df[hit_any][["peak_N", "wheel_ms", "gap_min_mm", "gap_close_mm"]].median().round(2).to_dict(),
    )

    df.to_csv(f.parent / (tag + ".csv.gz"), index=False, float_format="%.8g")


if __name__ == "__main__":
    for k in sys.argv[1:]:
        process(Path(k))
