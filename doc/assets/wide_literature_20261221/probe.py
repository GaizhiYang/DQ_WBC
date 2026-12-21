"""Evaluation only. Intervene on all three rotation outputs during the first locked approach only."""
import math
import csv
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
assert variant in ("0", "post_only", "zero", "fixed", "self", "swap", "swap2", "swap3", "swap_y", "swap_swing")


def trajectories(folder):
    # Lock to first close only. No outcomes are used to select donors.
    with (folder / "episodes.csv").open() as stream:
        rows = sorted(csv.DictReader(stream), key=lambda x: int(x["env_id"]))
    with np.load(folder / "turn.npz") as tr:
        steps = np.array([int(r["steps"]) for r in rows])
        active = tr["active"] & (np.arange(len(tr["active"]))[:, None] < steps)
        lock = tr["start"].argmax(0)
        j = np.arange(len(lock))
        choice = tr["choice"][lock,j]
        raw = tr["rotation"]
    counts = active.sum(0)
    assert np.array_equal(active, ((np.arange(len(raw))[:,None] - lock) >= 0) &
                          ((np.arange(len(raw))[:,None] - lock) < counts))
    groups = {}
    for i,row in enumerate(rows):
        if counts[i]:
            groups.setdefault((row["object"],int(choice[i])),[]).append(i)
    donor = j.copy()
    rng = np.random.default_rng({"swap":44,"swap2":45,"swap3":46}.get(variant,44))
    for g in groups.values():
        if variant != "self" and len(g)>1:
            order = rng.permutation(g)
            donor[order] = np.roll(order,1)
    np.save(output.parent / (variant+"_donor.npy"),donor)
    # Keep the donor's last pre-close value if the new approach lasts longer.
    return raw,lock[donor],counts[donor],donor


donation = trajectories(output.parent/"0") if variant.startswith("swap") or variant=="self" else None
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
    raw = sample[:,3:6]
    if "anchor" not in cache:
        cache["anchor"] = torch.zeros_like(raw)
        cache["step"] = torch.zeros_like(mode)
        if donation is not None:
            cache["donor"] = [torch.as_tensor(v,device=raw.device) for v in donation]
    cache["anchor"] = torch.where(start[:,None],raw,cache["anchor"])
    if variant == "zero":
        substitute = torch.zeros_like(raw)
    elif variant == "fixed":
        substitute = cache["anchor"]
    elif donation is not None:
        bank,begin,count,who = cache["donor"]
        at = begin + torch.minimum(cache["step"], (count-1).clamp_min(0))
        substitute = bank[at,who]
        if variant != "self":
            active = active & (who != torch.arange(len(who), device=raw.device))
    else:
        substitute = raw
    cache["step"] += cache["active"].long()
    cache.update(nominal=r, original=target, rotation=raw, center=center, cmd=cmd, cmd_r=cmd_r)
    if variant == "0":
        return a,center,target,wp
    if variant == "post_only":
        # Diagnostic only. From the first locked approach onward, silence
        # angular increments while the independent post-close head is in use.
        mute = post & cache["used"]
        a = a.clone()
        a[:,3:6] = torch.where(mute[:,None],torch.zeros_like(a[:,3:6]),a[:,3:6])
        return a,center,target,wp
    if variant in ("swap_y","swap_swing"):
        # Q = swing * twist_y. Use the other scene for only one factor.
        q0,q1 = raw,substitute
        if variant == "swap_swing":
            q0,q1 = q1,q0
        ident = sample.new_tensor([0.,0.,0.,1.]).expand(len(sample),4)
        q0,q1 = [hg.integrate_rotation_vector(ident, hg.bounded_vector(x, math.pi/3)) for x in (q0,q1)]
        t0,t1 = [2*torch.atan2(x[:,1],x[:,3]) for x in (q0,q1)]
        c = torch.sqrt(q0[:,1].square()+q0[:,3].square())
        limit = 2*torch.acos((math.cos(math.pi/6)/c).clamp(max=1.))
        shift = t1.clamp(-limit,limit)-t0
        q = torch.zeros_like(q0)
        q[:,1],q[:,3] = torch.sin(shift/2),torch.cos(shift/2)
        ref = target if variant == "swap_y" else r @ hg.quat_to_matrix(q0)
        adjusted = ref @ hg.quat_to_matrix(q)
        waypoint = center - cfg["approachLimit"]*sample[:,6:7].sigmoid()*adjusted[:,:,2]
        move = hg._toward(waypoint - cmd, limits["eeDeltaPositionLimit"])
        turn = hg._toward(hg.rotation_vector(adjusted @ cmd_r.transpose(-1,-2)), limits["eeDeltaRotationLimit"])
        control = torch.cat([move,turn,a[:,6:]],dim=1)
        return (torch.where(active[:,None],control,a),center,
                torch.where(active[:,None,None],adjusted,target),torch.where(active[:,None],waypoint,wp))
    edited = sample.clone()
    edited[:,3:6] = torch.where(active[:,None],substitute,raw)
    return decode0(edited,p,r,cmd,cmd_r,post,cfg,limits)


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
    fields = {k: cache[k] for k in ("start", "active", "nominal", "original", "rotation")}
    fields.update(a=a, mode=info["mode"], choice=info["choice"], target=info["target_rotation"])
    log.append({k: v.detach().cpu().numpy().copy() for k, v in fields.items()})
    return a, b, info


hg.HybridGraspMixin.act = act
hg.HybridGraspMixin._encode_hybrid = encode
hg.decode_grasp = decode
runpy.run_path(str(Path(__file__).resolve().parents[1] / "shapes26_hard_20261219" / "sweep.py"), run_name="__main__")
np.savez(output / "turn.npz", **{k: np.stack([row[k] for row in log]) for k in log[0]},
         **{k: v.cpu().numpy() for k, v in first.items()})
