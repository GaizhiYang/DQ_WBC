"""Offline FK/IK at first near-close. Read frozen replay, no control changes."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path.cwd() / "DQ_high-level"))
from utils.d1_piper_ik import PiperIK
from utils.d1_piper_robot import load_d1_piper_spec


def audit(root):
    ik = PiperIK(device="cpu", dtype=torch.float64)
    spec = load_d1_piper_spec()
    with np.load(root / "traces.npz") as z:
        h = z["h"]
        t = z["ticks"] * z["dt"]
    df = pd.read_csv(root / "episodes.csv").sort_values("env_id")
    assert np.array_equal(df.env_id, np.arange(len(df)))
    df = df.loc[df.closure_found, ["env_id", "object", "closure_s", "success"]].copy()
    pre = np.array([np.abs(t - v).argmin() - 1 for v in df.closure_s])
    np.testing.assert_allclose(t[pre + 1], df.closure_s, atol=1e-5)
    v = h[pre, df.env_id.to_numpy()]
    robot = Rotation.from_quat(v[:, 19:23]).as_matrix()
    measured = torch.tensor(v[:, 44:50], dtype=torch.float64)
    # Remove tiny simulator overshoots before FK and IK, keep measured J5 for screening.
    q = measured.clamp(ik.lower, ik.upper)
    p, r = ik.forward(q)
    xyz = (robot @ (p.numpy() + spec.arm_base_position)[:, :, None]).squeeze(-1) + v[:, 16:19]
    rot = robot @ r.numpy()
    df["fk_mm"] = np.linalg.norm(xyz - v[:, :3], axis=1) * 1e3
    df["fk_deg"] = np.degrees(
        (Rotation.from_matrix(rot) * Rotation.from_quat(v[:, 40:44]).inv()).magnitude()
    )
    df["j5_deg"] = measured[:, 4].rad2deg().numpy()
    df["hand_deg"] = np.degrees(np.arccos(-Rotation.from_quat(v[:, 40:44]).as_matrix()[:, 2, 2]))
    df["subset"] = (df.hand_deg <= 30) & (df.j5_deg >= ik.upper[4].rad2deg().item() - 5)
    # Arm-base -> TCP direction projected onto the horizontal world plane.
    radial = (robot @ p.numpy()[:, :, None]).squeeze(-1)
    radial[:, 2] = 0.0
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    # Local +Y rotations direct TCP +Z toward TCP +X.
    sign = np.where((radial * rot[:, :, 0]).sum(axis=1) > 0, 1, -1)
    for label, deg, shift in [
        ("raw", 0, 0),
        ("out", 10, 0),
        ("in", -10, 0),
        ("back3", 0, 0.03),
        ("back3out10", 10, 0.03),
        ("back3out20", 20, 0.03),
        ("back5", 0, 0.05),
        ("back5out10", 10, 0.05),
        ("back5out20", 20, 0.05),
    ]:
        # Shift chassis by -shift along world X, perpendicular away from belt.
        # A fixed world TCP now lies farther forward in arm-base coordinates.
        goal = p + torch.tensor(robot[:, 0] * shift)
        target = rot @ Rotation.from_euler("y", sign * deg, degrees=True).as_matrix()
        np.testing.assert_allclose(target[:, :, 1], rot[:, :, 1], atol=1e-7)
        shifted = torch.tensor(robot.transpose(0, 2, 1) @ target)
        angles, valid = ik.branches(goal, shifted, q)
        gap = torch.minimum(angles - ik.lower, ik.upper - angles).rad2deg()
        safe = valid & (gap.min(2).values > 5)
        close = (angles - q[:, None]).abs().max(2).values.rad2deg() < 30
        dist = (angles - q[:, None]).square().sum(2)
        best = torch.where(safe, dist, torch.full_like(dist, float("inf"))).argmin(1)
        sol = angles[torch.arange(len(q)), best]
        xyz_check, rot_check = ik.forward(sol)
        df[f"{label}_theta_deg"] = np.degrees(np.arccos(np.clip(-target[:, 2, 2], -1, 1)))
        df[f"{label}_outward"] = (target[:, :, 2] * radial).sum(axis=1)
        df[f"{label}_valid"] = valid.any(1).numpy()
        df[f"{label}_all5"] = safe.any(1).numpy()
        df[f"{label}_all5_near30"] = (safe & close).any(1).numpy()
        df[f"{label}_fk_mm"] = np.where(safe.any(1), (xyz_check - goal).norm(dim=1).numpy() * 1e3, np.nan)
        df[f"{label}_fk_deg"] = np.where(
            safe.any(1),
            np.degrees(
                (
                    Rotation.from_matrix(rot_check.numpy()) * Rotation.from_matrix(shifted.numpy()).inv()
                ).magnitude()
            ),
            np.nan,
        )
        df[f"{label}_max_joint_change_deg"] = np.where(
            safe.any(1), (sol - q).abs().max(1).values.rad2deg().numpy(), np.nan
        )
    assert (df.out_outward >= df.in_outward).all()
    return df


if __name__ == "__main__":
    data = audit(Path(sys.argv[1]))
    sample = data[data.subset]
    print(len(data), len(sample))
    print(data.select_dtypes("bool").sum())
    print(sample.median(numeric_only=True))
    print(sample.filter(regex="fk_").max())
    print(sample.select_dtypes("bool").sum())
    print("outward component increased", (sample.out_outward > sample.raw_outward).sum())
    if len(sys.argv) > 2:
        data.to_csv(sys.argv[2], index=False, float_format="%.9g")
