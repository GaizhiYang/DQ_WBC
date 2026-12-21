"""Compare interventions starting on the first lock decision of each first episode.

Uses the same checkpoint and wrist guard as the previous 'cap' replay. The wrappers
exist only in this process. Never use this script as a training policy.
"""
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path.cwd() / "DQ_high-level"))
import train_multistate_DQ_teacher  # Isaac Gym before torch
from modules import hybrid_grasp as hg
import numpy as np
import torch

variant = os.environ["PROBE"]
assert variant in ("full", "local", "no_rot", "no_pose", "no_pos")
os.environ["PROBE"] = "cap"
output = Path(sys.argv[sys.argv.index("--output_dir") + 1])
encode0, act0, decode0 = hg.HybridGraspMixin._encode_hybrid, hg.HybridGraspMixin.act, hg.decode_grasp
cache = {}
records = {}
actions = []


def encode(self, states):
    result = encode0(self, states)
    cache["distance"] = result[-1]
    return result


def remember(name, x):
    if name not in records:
        records[name] = torch.zeros_like(x)
    mask = cache["start"].view(-1, *([1] * (x.ndim - 1)))
    records[name] = torch.where(mask, x, records[name])


def decode(sample, p, r, cmd, cmd_r, post, settings, limits):
    mode, distance = cache["mode"], cache["distance"]
    lock = (mode == hg.FREE) & (distance < settings["lockDistance"])
    lift = (sample[:, 7] < 0) & (distance < settings["closeDistance"])
    start = lock & ~lift & ~cache["used"]
    active = start | (cache["active"] & (mode != hg.FREE) & ~post)
    cache.update(start=start, active=active, used=cache["used"] | start)
    for name, x in dict(
        sample=sample,
        candidate=p,
        rotation=r,
        command=cmd,
        cmd_r=cmd_r,
        distance=distance,
        index=torch.full_like(mode, len(actions)),
    ).items():
        remember(name, x)
    full = decode0(sample, p, r, cmd, cmd_r, post, settings, limits)
    if variant == "full":
        return full
    adjust = dict(settings)
    if variant == "local":
        adjust["swingLimitDeg"] = 15.0
    if variant in ("no_rot", "no_pose"):
        adjust["rotationLimitDeg"] = 0.0
    if variant in ("no_pos", "no_pose"):
        adjust["positionLimit"] = 0.0
    other = decode0(sample, p, r, cmd, cmd_r, post, adjust, limits)
    return tuple(torch.where(active.view(-1, *([1] * (x.ndim - 1))), y, x) for x, y in zip(full, other))


@torch.no_grad()
def act(self, inputs, role="policy"):
    s = inputs["states"]
    assert self.deterministic and self.tcp_x_down and "taken_actions" not in inputs
    if not cache:
        empty = torch.zeros(len(s), dtype=torch.bool, device=s.device)
        cache.update(used=empty, active=empty)
        if variant == "no_pose":
            # Only need one copy of pre-decision actor features. Pairing checks
            # require identical input and proposal for all branches.
            def save_hidden(layer, args):
                cache["hidden"] = args[0]

            self.correction.register_forward_pre_hook(save_hidden)
    cache["mode"] = (
        self.mode if self.mode is not None else torch.zeros_like(cache["used"], dtype=torch.long)
    )
    a, b, info = act0(self, inputs, role)
    assert torch.all(~cache["start"] | (self.mode == info["choice"] % self.grasp_count + 1))
    remember("choice", info["choice"])
    remember("states", s)
    if variant == "no_pose":
        remember("hidden", cache["hidden"])
    actions.append(a.detach().cpu().numpy().copy())
    return a, b, info


hg.HybridGraspMixin._encode_hybrid = encode
hg.HybridGraspMixin.act = act
hg.decode_grasp = decode
runpy.run_path(str(Path(__file__).resolve().parents[1] / "wrist_20261221" / "probe.py"))
np.savez(
    output / "locked.npz",
    **{k: x.cpu().numpy() for k, x in records.items()},
    used=cache["used"].cpu().numpy(),
    controls=np.stack(actions)
)
