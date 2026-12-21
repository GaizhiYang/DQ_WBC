"""Evaluation only. Offset wrist roll around the chosen closing line on first approach."""
import csv
import math
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path.cwd() / "DQ_high-level"))
import train_multistate_DQ_teacher  # Isaac Gym before torch
import numpy as np
import torch
from modules import hybrid_grasp as hg

output = Path(sys.argv[sys.argv.index("--output_dir") + 1])
variant = os.environ["SHIFT_DEG"]
offset = 0. if variant in ("median", "shuffle", "hold", "direct", "single") else float(variant)


def reference_twists(folder):
    """Other starts of the same object. This offline instrument never uses success."""
    with (folder / "episodes.csv").open() as stream:
        rows = sorted(csv.DictReader(stream), key=lambda x: int(x["env_id"]))
    with np.load(folder / "turn.npz") as data:
        first_lock = data["start"].argmax(0)
        twist = data["twist"][first_lock, np.arange(len(rows))]
    groups = {}
    for i, row in enumerate(rows):
        if first_lock[i] < int(row["steps"]):
            groups.setdefault(row["object"], []).append(i)
    reference = twist.copy()
    rng = np.random.default_rng(44)
    for group in groups.values():
        if len(group) <= 1:
            continue
        if variant == "median":
            for i in group:
                reference[i] = np.median(twist[[j for j in group if j != i]])
        else:
            order = rng.permutation(group)
            reference[order] = twist[np.roll(order, 1)]
    return reference


reference = reference_twists(output.parent / "0") if variant in ("median", "shuffle") else None
encode0, act0, decode0 = hg.HybridGraspMixin._encode_hybrid, hg.HybridGraspMixin.act, hg.decode_grasp
cache = {}
log = []
first = {}


def encode(self, states):
    result = encode0(self, states)
    cache["distance"] = result[-1]
    return result


def decode(sample, p, r, cmd, cmd_r, post, cfg, limits):
    a, center, target, wp = decode0(sample, p, r, cmd, cmd_r, post, cfg, limits)
    mode, distance = cache["mode"], cache["distance"]
    lock = (mode == hg.FREE) & (distance < cfg["lockDistance"])
    lift = (sample[:, 7] < 0) & (distance < cfg["closeDistance"])
    start = lock & ~lift & ~cache["used"]
    active = start | (cache["active"] & (mode != hg.FREE) & ~post)
    cache.update(start=start, active=active, used=cache["used"] | start)
    assert cfg.get("swingLimitDeg", 0.) == 0. and cfg["rotationLimitDeg"] == 60.
    delta = hg.bounded_vector(sample[:, 3:6], math.radians(cfg["rotationLimitDeg"]))
    ident = sample.new_tensor([0., 0., 0., 1.]).expand(len(sample), 4)
    residual = hg.integrate_rotation_vector(ident, delta)
    # q = q_swing * q_twist_y. cos(swing/2)*cos(twist/2) >= cos(60 deg/2).
    y, w = residual[:, 1], residual[:, 3]
    twist = 2 * torch.atan2(y, w)
    cos_s = torch.sqrt(y*y+w*w)
    max_twist = 2 * (math.cos(math.pi / 6) / cos_s).clamp(max=1.).acos()
    if variant in ("direct", "single"):
        # Offline fold prediction from the identical lock state; zero-shot substitution test.
        if "intent" not in cache:
            with (output.parent / "predictions.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert [int(v["env_id"]) for v in rows] == list(range(len(sample)))
            field = "single_" if variant == "single" else "state_"
            cols = ["x_m","y_m","z_m","rx_rad","ry_rad","rz_rad"]
            cache["intent"] = sample.new_tensor([[float(v[field+k]) for k in cols] for v in rows])
        pose = cache["intent"]
        next_q = hg.integrate_rotation_vector(ident, pose[:,3:])
        center = torch.where(active[:,None],p+(r@pose[:,:3,None]).squeeze(-1),center)
        desired = 2*torch.atan2(next_q[:,1],next_q[:,3])
    elif reference is not None or variant == "hold":
        if "anchor" not in cache:
            cache["anchor"] = torch.zeros_like(twist)
            if reference is not None:
                cache["reference"] = torch.as_tensor(reference, device=y.device)
        cache["anchor"] = torch.where(start, twist, cache["anchor"])
        desired = (cache["anchor"] if variant == "hold"
                   else twist + (cache["reference"] - cache["anchor"]))
    else:
        desired = twist + math.radians(offset)
    change = desired - twist if variant in ("direct", "single") else desired.clamp(-max_twist, max_twist) - twist
    change = torch.where(active, change, 0.)
    if variant == "0":
        change.zero_()
    cache.update(nominal=r, original=target, change=change, twist=twist, center=center, cmd=cmd, cmd_r=cmd_r)
    if variant == "0":
        return a, center, target, wp
    q = torch.zeros_like(residual)
    q[:, 1], q[:, 3] = torch.sin(change / 2), torch.cos(change / 2)
    adjusted = r @ hg.quat_to_matrix(next_q) if variant in ("direct", "single") else target @ hg.quat_to_matrix(q)
    retreat = cfg["approachLimit"] * sample[:, 6:7].sigmoid()
    waypoint = center - retreat * adjusted[:, :, 2]
    move = hg._toward(waypoint - cmd, limits["eeDeltaPositionLimit"])
    turn = hg._toward(hg.rotation_vector(adjusted @ cmd_r.transpose(-1, -2)), limits["eeDeltaRotationLimit"])
    control = torch.cat([move, turn, a[:, 6:]], dim=1)
    return (torch.where(active[:, None], control, a), center,
            torch.where(active[:, None, None], adjusted, target), torch.where(active[:, None], waypoint, wp))


@torch.no_grad()
def act(self, inputs, role="policy"):
    s = inputs["states"]
    assert self.deterministic and self.tcp_x_down and "taken_actions" not in inputs
    if not cache:
        empty = torch.zeros(len(s), dtype=torch.bool, device=s.device)
        cache.update(used=empty, active=empty)
        def store_hidden(layer, args):
            cache["hidden"] = args[0]
        self.correction.register_forward_pre_hook(store_hidden)
    cache["mode"] = self.mode if self.mode is not None else torch.zeros_like(cache["used"], dtype=torch.long)
    a, b, info = act0(self, inputs, role)
    for key, val in dict(states=s, hidden=cache["hidden"], sample=info["packed"],
                         center=cache["center"], cmd=cache["cmd"], cmd_r=cache["cmd_r"]).items():
        if key not in first:
            first[key] = torch.zeros_like(val)
        first[key] = torch.where(cache["start"].view(-1, *([1] * (val.ndim - 1))), val, first[key])
    fields = {k: cache[k] for k in ("start", "active", "nominal", "original", "change", "twist")}
    fields.update(a=a, mode=info["mode"], choice=info["choice"], target=info["target_rotation"])
    log.append({k: v.detach().cpu().numpy().copy() for k, v in fields.items()})
    return a, b, info


hg.HybridGraspMixin.act = act
hg.HybridGraspMixin._encode_hybrid = encode
hg.decode_grasp = decode
runpy.run_path(str(Path(__file__).resolve().parents[1] / "shapes26_hard_20261219" / "sweep.py"), run_name="__main__")
np.savez(output / "turn.npz", **{k: np.stack([row[k] for row in log]) for k in log[0]},
         **{k: v.cpu().numpy() for k, v in first.items()})
