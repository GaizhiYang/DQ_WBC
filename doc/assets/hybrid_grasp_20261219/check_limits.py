"""Recompute old T contact coverage and the D1 command sensitivity on CPU."""
from pathlib import Path
import sys

import numpy as np
import torch

folder = Path(__file__).resolve().parent
root = folder.parents[2] / "DQ_high-level"
source = folder.parent / "shapes26_joint_20261219"
sys.path[:0] = [str(root), str(source)]
from contact import C, difference
from modules.esra import rotation6d_to_matrix, rpy_to_matrix
from modules.hybrid_grasp import align_jaws, decode_grasp
from modules.reachability import quat_to_matrix
from utils.d1_piper_ik import rotation_vector
from utils.d1_piper_orientation import integrate_rotation_vector
from utils.config import HYBRID_GRASP_DEFAULTS, HYBRID_GRASP_WIDE


def coverage():
    with np.load(source / "contacts.npz") as archive, np.load(root / "data/asset/d1_shapes/inputs_v1.npz") as library:
        for group in ("random", "offset"):
            names, p, r = [archive[group + "_" + key] for key in ("name", "pos", "rot")]
            by_name = {n: library["grasp/" + n] for n in set(names)}
            bank = np.stack([by_name[n] for n in names])
            dp, dr = difference(p, r, bank[:, :, :3, 3], bank[:, :, :3, :3] @ C)
            for cm, deg in ((1, 10), (4, 40), (5, 45), (6, 60), (8, 60)):
                hit = ((dp < cm) & (dr < deg)).any(axis=1)
                print(group, cm, deg, int(hit.sum()), "/", len(hit), round(hit.mean() * 100, 2), "%")
                if cm == 6:
                    for name in ("sugar_box", "lipton_tea", "power_drill", "pitcher"):
                        print("  ", name, int(hit[names == name].sum()), "/", int((names == name).sum()))


def controls():
    # One frame before the first action with TCP-object distance <20cm and a6<0.
    # Old T 30k, Level02, 260 envs, seed 32001, first episode per environment.
    with np.load(folder / "close_frames.npz") as frames:
        cmd = torch.from_numpy(frames["goal"]).repeat_interleave(30, 0)
        grasps = torch.from_numpy(frames["grasps"])
        print("Median steps before close 20/30 cm", np.median(frames["steps20"]), np.median(frames["steps30"]))
    p = grasps[:, :90].reshape(-1, 3)
    cmd_r = rotation6d_to_matrix(cmd[:, 3:])
    r = align_jaws(rpy_to_matrix(grasps[:, 90:].reshape(-1, 3)), cmd_r)
    noise = torch.randn(len(p), 10, generator=torch.Generator().manual_seed(44))
    noise[:, 6:] = 0.  # fixed 4cm standoff, current horizon, no grip/base difference
    limits = dict(eeDeltaPositionLimit=.02, eeDeltaRotationLimit=.06)

    def decode(settings):
        return decode_grasp(noise * settings["correctionStd"], p, r, cmd[:, :3], cmd_r,
                            torch.zeros(len(p), dtype=torch.bool), settings, limits)[0]

    def turn(a):
        q = torch.tensor([0., 0., 0., 1.]).expand(len(a), 4)
        return quat_to_matrix(integrate_rotation_vector(q, a[:, 3:6] * limits["eeDeltaRotationLimit"]))

    base = decode(dict(HYBRID_GRASP_DEFAULTS, correctionStd=0.))
    for settings in (HYBRID_GRASP_DEFAULTS, dict(HYBRID_GRASP_WIDE, correctionStd=.5), HYBRID_GRASP_WIDE):
        a = decode(settings)
        mm = (a[:, :3] - base[:, :3]).norm(dim=1) * limits["eeDeltaPositionLimit"] * 1000
        deg = rotation_vector(turn(a) @ turn(base).transpose(-1, -2)).norm(dim=1).rad2deg()
        print("limits", settings["positionLimit"], settings["rotationLimitDeg"], settings["correctionStd"],
              "median change mm/deg", round(float(mm.quantile(.5)), 3), round(float(deg.quantile(.5)), 3))


if __name__ == "__main__":
    torch.set_num_threads(1)
    coverage()
    controls()
