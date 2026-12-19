"""CPU diagnostic. Run python -B coverage.py [--traces ROOT_OF_OLD_T_SWEEPS].

Each row counts the old T30k successful, stable TCP contacts matched by at
least one of the same 30 candidate poses in the object's frame. The TCP
orientation may differ by a local jaw exchange. A match is geometric and
optimistic, not joint reachability or a bound on policy success.

With --traces, verify the archive against the raw rollouts. No Isaac Gym.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = Path(__file__).resolve().parent
HIGH = HERE.parents[2] / "DQ_high-level"
PREV = HERE.parent / "shapes26_joint_20261219"
sys.path[:0] = [str(HIGH), str(PREV)]
import contact
from utils.d1_piper_robot import load_d1_piper_spec


def training_rates(prefix):
    p = HIGH / "DQ_teacher/d1-piper-pick-shapes26-ekf" / (prefix + "_current_time_level02_shapes26_s44")
    tb = EventAccumulator(str(next(p.glob("events.out*"))), size_guidance={"scalars": 0}).Reload()
    result = {}
    for k in tb.Tags()["scalars"]:
        if k.startswith("SuccessRate / ") and k != "SuccessRate / total":
            vals = [v for v in tb.Scalars(k) if 16800 <= v.step <= 18960]
            np.testing.assert_array_equal([v.step for v in vals], np.arange(16800, 18961, 240))
            result[k.split(" / ")[-1]] = np.mean([v.value for v in vals])*100
    assert len(result) == 26
    return result


def check_tcp(bank, C):
    # envs/d1_piper_pickmulti.py: Rx=I, Rz=C. Verify the actual world transform.
    import torch
    from scipy.spatial.transform import Rotation
    from PredictPiontTransform.predictpoint_mul import PredictPoint
    poses = torch.tensor(bank)
    predictor = PredictPoint(None, None, None, object_grasps=poses)
    predictor.Rx_rot = torch.eye(3)
    predictor.Rz_rot = torch.tensor(C, dtype=poses.dtype)
    world = torch.tensor([.7, -.2, .4, .17, -.29, .53]).expand(len(poses), -1)
    xyz, rpy = predictor.get_grasp_world(world, torch.arange(len(poses)))
    R = Rotation.from_euler("xyz", world[0, 3:].numpy()).as_matrix()
    actual = Rotation.from_euler("xyz", rpy.reshape(-1, 3).numpy()).as_matrix()
    expected = R @ bank[:, :, :3, :3] @ C
    np.testing.assert_allclose(actual.reshape(expected.shape), expected, atol=1.e-4)
    np.testing.assert_allclose(xyz.numpy(), bank[:, :, :3, 3] @ R.T + world[0, :3].numpy(), atol=1.e-5)


def measure(name, p, r, g, C, demos):
    q, s = g[:, :3, 3], g[:, :3, :3] @ C
    dp, dr = contact.difference(p, r, q, s)
    # decode_grasp: waypoint = center - d * target_R[:, 2], 0 <= d <= .08 m.
    # Fix the desired orientation to the demonstrated one, project (q - p)
    # onto that axis and choose the best allowed d. Ignore wrist and arm limits.
    diff = q - p[:, None]
    axis = r[:, None, :, 2]
    d = np.clip((axis * diff).sum(-1, keepdims=True), 0., .08)
    waypoint = 100*np.linalg.norm(diff - d*axis, axis=-1)
    assert (waypoint <= dp + 1e-6).all()
    def count(mask):
        return int(mask.any(1).sum())
    row = dict(object=name, n=len(p), pos6=count(dp < 6), rot60=count(dr < 60))
    for cm, deg in ((6, 60), (8, 60), (6, 90), (8, 90)):
        row[f"joint{cm}_{deg}"] = count((dp < cm) & (dr < deg))
        row[f"retreat{cm}_{deg}"] = count((waypoint < cm) & (dr < deg))
    local = np.where(dp < 6, dr, np.inf).min(1)
    row.update(median_nearest_cm=round(np.median(dp.min(1)), 3),
               median_nearest_deg=round(np.median(dr.min(1)), 3),
               median_best_deg_within6=round(np.median(local[np.isfinite(local)]), 3)
               if np.isfinite(local).any() else "",
               unique_candidates=len(np.unique(g, axis=0)))
    # Offline alternative only. No retraining, no changes to the asset bank.
    # For nine objects replace the LAST eight entries with eight TCP contacts
    # derived only from front/left/right, then test on random and offset.
    row.update(joint3_30=count((dp < 3) & (dr < 30)),
               demo8_joint6_60="", demo8_joint3_30="")
    if name in demos:
        h = demos[name]
        assert h.shape == (8, 4, 4)
        dq = np.concatenate([q[:22], h[:, :3, 3]])
        ds = np.concatenate([s[:22], h[:, :3, :3]])  # demo is already in TCP axes
        dx, da = contact.difference(p, r, dq, ds)
        row.update(demo8_joint6_60=count((dx < 6) & (da < 60)),
                   demo8_joint3_30=count((dx < 3) & (da < 30)))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    W, T = training_rates("hybrid_wide"), training_rates("esra")
    C = np.array(load_d1_piper_spec().grasp_rotation_correction)
    np.testing.assert_equal(C, contact.C)
    with np.load(HIGH / "data/asset/d1_shapes/inputs_v1.npz") as bank, np.load(PREV / "contacts.npz") as arc:
        candidates = {name: bank["grasp/" + name] for name in W}
        check_tcp(np.stack(list(candidates.values())), C)
        demos = {}
        dn, dp, dr = [np.concatenate([arc[m + "_" + k] for m in contact.TRAIN])
                      for k in ("name", "pos", "rot")]
        with np.load(PREV / "poses_tcp.npz") as ref:
            for name in sorted(set(dn)):
                mask = dn == name
                idx = contact.representatives(dp[mask], dr[mask])
                demos[name] = ref[name]
                np.testing.assert_array_equal(demos[name][:, :3, 3], dp[mask][idx])
                np.testing.assert_array_equal(demos[name][:, :3, :3], dr[mask][idx])
        for group in ("random", "offset"):
            if args.traces:
                raw = contact.read(args.traces / group, bank)
                for key, a in zip(("name", "pos", "rot", "env", "lo"), raw):
                    np.testing.assert_array_equal(arc[group + "_" + key], a)
            names, p, r = [arc[group + "_" + k] for k in ("name", "pos", "rot")]
            rows = []
            for name in sorted(set(names), key=lambda n: W[n]-T[n]):
                mask = names == name
                row = measure(name, p[mask], r[mask], candidates[name], C, demos)
                row.update(wide_last10_pct=round(W[name], 4), t_last10_pct=round(T[name], 4),
                           gain_pp=round(W[name]-T[name], 4))
                rows.append(row)
            path = HERE / ("coverage.csv" if group == "random" else "coverage_offset.csv")
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            for key in list(rows[0])[2:12]:
                rho = spearmanr([z[key]/z["n"] for z in rows], [z["gain_pp"] for z in rows])[0]
                print(group, key, sum(z[key] for z in rows), "/", len(names), "rho", round(rho, 4))
            subset = [z for z in rows if z["object"] in demos]
            for k in ["n", "joint6_60", "demo8_joint6_60", "joint3_30", "demo8_joint3_30"]:
                print(group, "9 objects", k, sum(z[k] for z in subset))


if __name__ == "__main__":
    main()
