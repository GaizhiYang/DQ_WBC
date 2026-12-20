"""Compare frozen Wide with and without the nearly vertical grasp candidates."""
import sys, runpy
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path.cwd() / "DQ_high-level"))
import train_multistate_DQ_teacher
import torch
from modules import hybrid_grasp as hg
from modules.esra import ESRASelector

objects = sys.argv[sys.argv.index("--objects") + 1].split(",")
out = Path(sys.argv[sys.argv.index("--output_dir") + 1]).resolve()
sweep = Path("doc/assets/shapes26_hard_20261219/sweep.py").resolve()
case = out.name
with np.load("DQ_high-level/data/asset/d1_shapes/inputs_v2.npz") as b:
    tilt = np.stack([b["screen/tilt_deg/" + o] for o in objects])
allowed = {"full": tilt >= 0, "exclude_top": tilt > 30, "top": tilt <= 30, "side": tilt >= 75}[case]
# Keep the tube unchanged if the requested group does not exist.
allowed[~allowed.any(axis=1)] = True
print(objects, case, allowed.sum(axis=1))
select0 = hg.HybridGraspMixin._select
score0 = ESRASelector.score_tokens
decode0 = hg.decode_grasp
decision = []


def score(self, features, q):
    keys, s = score0(self, features, q)
    return keys, s.masked_fill(~self.test_allowed[:, None, :], -torch.inf)


def select(self, tokens, query, valid, mode, saved_choice):
    assert saved_choice is None and self.deterministic
    base = torch.as_tensor(allowed, device=tokens.device).repeat(len(mode) // len(allowed), 1)
    self.esra_selector.test_allowed = base | (mode[:, None] != hg.FREE)
    result = select0(self, tokens, query, valid, mode, saved_choice)
    choice = result[0]
    ix = choice % self.grasp_count
    decision.append(dict(mode=mode, ix=ix, horizon=choice // self.grasp_count))
    return result


def decode(x, p, R, cmd, rc, post, settings, lim):
    a, c, r, w = decode0(x, p, R, cmd, rc, post, settings, lim)
    decision[-1].update(p=p, R=R, cmd=cmd, rc=rc, r=r, c=c, w=w)
    return a, c, r, w


hg.HybridGraspMixin._select = select
ESRASelector.score_tokens = score
hg.decode_grasp = decode
runpy.run_path(str(sweep), run_name="__main__")
np.savez(
    out / "choices.npz",
    tilt=tilt,
    allowed=allowed,
    **{k: torch.stack([f[k] for f in decision]).cpu().numpy() for k in decision[0]}
)
