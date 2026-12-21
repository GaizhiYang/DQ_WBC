"""Match first approaches before intervention. Run from repository root with OUT set."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path.cwd() / "DQ_high-level/utils"))
from d1_piper_robot import load_d1_piper_spec

root = Path(os.environ["OUT"])
robot = load_d1_piper_spec()
lo, hi = np.array(robot.lower[16:22]), np.array(robot.upper[16:22])
variants = ["0"] + [v for v in ("self", "zero", "fixed", "swap", "swap2", "swap3","swap_y","swap_swing","post_only") if (root / v / "turn.npz").exists()]


def tilt(matrix):
    return np.rad2deg(np.arccos(np.clip(-matrix[..., 2, 2], -1., 1.)))


def matrix(q):
    return R.from_quat(q).as_matrix()


def read(tag):
    folder = root / tag
    d = pd.read_csv(folder / "episodes.csv").sort_values("env_id").reset_index(drop=True)
    with np.load(folder / "turn.npz") as f:
        x = dict(f)
    with np.load(folder / "traces.npz") as tr:
        h, t = tr["h"], tr["ticks"] * float(tr["dt"])
        x["init"] = np.column_stack((h[0], tr["height"], tr["belt"], tr["q"]))
    assert np.array_equal(d.env_id, np.arange(len(d))) and d.wave.nunique() == 1
    np.testing.assert_allclose(t[d.steps], d.seconds, atol=1.e-5)
    x["i"] = x["start"].argmax(0)
    x["valid"] = (x["i"] < d.steps.to_numpy()) & x["start"].any(0)
    j = np.arange(len(d))
    at = x["i"], j
    x["pre"] = h[at]
    x["nom"] = x["nominal"][at]
    x["orig"] = x["original"][at]
    x["t"] = t
    frame = matrix(h[at][:, 19:23])
    live = np.arange(len(h) - 1)[:, None] < d.steps.to_numpy()
    active = live & x["active"]
    if tag=="zero":
        assert np.array_equal(x["target"][active],x["nominal"][active])
    if tag=="fixed":
        ref = x["nominal"][at].transpose(0,2,1) @ x["target"][at]
        expected = x["nominal"] @ ref[None]
        np.testing.assert_allclose(x["target"][active],expected[active],atol=3.e-6)
    residual = x["nominal"][active].transpose(0, 2, 1) @ x["target"][active]
    assert np.rad2deg(R.from_matrix(residual).magnitude()).max() < 60.001
    q = h[1:, :, 44:50]
    gap = np.rad2deg(np.minimum(q - lo, hi - q))
    cost = (.1 * np.clip(1. - gap / 10., 0., 1.)**2).sum(2) * live
    yaw = R.from_quat(h[0, :, 6:10]).as_matrix() @ matrix(tr_base).transpose(0, 2, 1)
    row = d[["env_id", "object", "slot", "success", "closure_found", "chassis_collision", "steps"]].copy()
    row["belt"] = x["init"][:, h.shape[2] + 1]
    row["height"] = x["init"][:, h.shape[2]]
    row["yaw_deg"] = np.rad2deg(np.arctan2(yaw[:, 1, 0], yaw[:, 0, 0]))
    row["lock"] = x["valid"]
    row["lock_step"] = x["i"]
    row["grasp"] = x["choice"][at] % 30
    row["horizon"] = .3 * (x["choice"][at] // 30)
    row["candidate"] = tilt(frame @ x["nom"])
    row["target"] = tilt(frame @ x["target"][at])
    row["cost"] = cost.sum(0)
    row["near_steps"] = ((gap.min(2) < 5.) & live).sum(0)
    row["pre_cost"] = (cost * (x["mode"] != 31)).sum(0)
    row.loc[~row.lock, "lock_step":"target"] = np.nan
    closed = np.flatnonzero(d.closure_found)
    step = np.abs(t[:, None] - d.closure_s.to_numpy()[closed][None, :]).argmin(0) - 1
    np.testing.assert_allclose(t[step + 1], d.closure_s.iloc[closed], atol=1.e-5)
    row.loc[closed, "tcp"] = tilt(matrix(h[step, closed, 40:44]))
    row["n_turns"] = active.sum(0)
    return x, row


with np.load(root / "0" / "traces.npz") as f:
    tr_base = f["baseq"]
base, data = read("0")
idx = np.arange(len(data))
out = data[["env_id", "object", "slot", "height", "belt", "yaw_deg", "lock", "lock_step",
            "grasp", "horizon", "candidate"]].copy()
cols = ["success", "target", "tcp", "cost", "pre_cost", "near_steps",
        "chassis_collision", "n_turns"]
for tag in variants:
    alt, d = (base, data) if tag == "0" else read(tag)
    pd.testing.assert_frame_equal(data[["env_id", "object", "slot"]], d[["env_id", "object", "slot"]])
    ok = base["valid"] & alt["valid"]
    for k in ["init", "i", "pre", "states", "hidden", "sample", "orig", "nom"]:
        ok &= (base[k] == alt[k]).reshape(len(idx), -1).all(1)
    n = min(len(base["a"]), len(alt["a"]))
    ok &= ((base["a"][:n] == alt["a"][:n]).all(2) |
           (np.arange(n)[:, None] >= base["i"][None])).all(0)
    assert np.array_equal(base["t"][:n], alt["t"][:n])
    if tag=="post_only":
        first_post = ((base["mode"]==31) & (np.arange(len(base["mode"]))[:,None]>=base["i"]) &
                      (np.arange(len(base["mode"]))[:,None]<data.steps.to_numpy()))
        before = (np.cumsum(first_post,axis=0)[:n]==0) & (np.arange(n)[:,None]<data.steps.to_numpy())
        ok &= ((base["a"][:n]==alt["a"][:n]).all(2) | ~before).all(0)
        used = np.cumsum(alt["start"],axis=0)>0
        silent = (alt["mode"]==31) & used & (np.arange(len(alt["mode"]))[:,None]<d.steps.to_numpy())
        assert (alt["a"][:,:,3:6][silent]==0).all()
    out[tag + "_paired"] = ok
    out = pd.concat([out, d[cols].add_prefix(tag + "_")], axis=1)
    if tag in ('0','self'):
        assert np.array_equal(ok,base['valid'])
    if tag=="self":
        for k in ["a", "target", "rotation"]:
            live = np.arange(len(base[k]))[:,None] < data.steps.to_numpy()
            assert np.array_equal(base[k][live],alt[k][live])
        pd.testing.assert_frame_equal(data,d)
    if tag.startswith('swap'):
        p = np.load(root/(tag+"_donor.npy"))
        assert np.array_equal(np.sort(p),idx)
        for k in ["grasp","horizon","object"]:
            assert data[k].fillna(-1).iloc[p].reset_index(drop=True).equals(data[k].fillna(-1))
        out[tag+'_donor'] = p
        if tag!='swap':
            assert np.array_equal(p!=idx, out['swap_donor'].to_numpy()!=idx)
        # For an intervention, check against the original donor's local rotation,
        # including when the donor closed earlier.
        steps = np.arange(len(alt['a']))[:,None]
        swapped = (p!=idx)[None] & alt['active'] & (steps<d.steps.to_numpy())
        local = alt['nominal'].transpose(0,1,3,2) @ alt['target']
        ref = base['nominal'].transpose(0,1,3,2) @ base['target']
        donor_t = np.minimum(steps-alt['i'],data.n_turns.to_numpy()[p]-1) + base['i'][p]
        i,j = np.where(swapped)
        donor = ref[donor_t[i,j],p[j]]
        if tag in ("swap_y","swap_swing"):
            assert np.array_equal(p, out.swap_donor)
            current = alt["nominal"][i,j].transpose(0,2,1) @ alt["original"][i,j]
            own,other = (current,donor) if tag=="swap_y" else (donor,current)
            def twist_q(rot):
                q = R.from_matrix(rot).as_quat()
                return q * np.where(q[:,3:4]<0,-1.,1.)
            q0,q1 = twist_q(own),twist_q(other)
            t0,t1 = [2*np.arctan2(q[:,1],q[:,3]) for q in (q0,q1)]
            limit = 2*np.arccos(np.minimum(1.,np.cos(np.pi/6)/np.linalg.norm(q0[:,[1,3]],axis=1)))
            delta = np.clip(t1,-limit,limit)-t0
            expect = own @ R.from_euler("y",delta).as_matrix()
            np.testing.assert_allclose(local[i,j],expect,atol=.0002)
            print(tag,"fraction clipped",round((np.abs(t1)>limit+1e-5).mean(),4))
        else:
            np.testing.assert_allclose(local[i,j],donor,atol=4.e-6)
    print(tag, "success", d.success.sum(), "target top", (d.target <= 30).sum(), "actual top",
          (d.tcp <= 30).sum(), "/", d.tcp.count(), "cost", round(d.cost.mean(), 3), "paired", ok.sum(),
          "gained/lost", (ok & d.success & ~data.success).sum(), (ok & ~d.success & data.success).sum())
output = Path(__file__).resolve().parent
# Pair within an object and resample whole objects to preserve scene dependence.
def summary(tag,eligible,methods):
    eligible = eligible & out[[m+"_paired" for m in methods]].all(axis=1)
    d = out[eligible]
    y = d["0_success"].astype(float)
    z = d[[m+"_success" for m in methods]].mean(1)
    by_object = (z-y).groupby(d.object).agg(["sum","count"])
    b = np.random.default_rng(44).integers(len(by_object),size=(20000,len(by_object)))
    ci = np.quantile(by_object["sum"].to_numpy()[b].sum(1)/by_object["count"].to_numpy()[b].sum(1),[.025,.975])
    print(tag, "eligible",len(d),"objects",len(by_object),"wins before and after",y.sum(),round(z.sum(),2),
          "delta pp, 95% object bootstrap",np.round(100*np.r_[(z-y).mean(),ci],2),
          "recover / lose",round(((1-y)*z).sum(),2),round((y*(1-z)).sum(),2))
    for q in ["cost","near_steps","chassis_collision"]:
        print(" ", q,np.round([d["0_"+q].mean(),d[[m+"_"+q for m in methods]].to_numpy().mean()],3))
    for m in ["0"]+methods:
        print(" ",m,"top, closed",int((d[m+"_tcp"]<=30).sum()),int(d[m+"_tcp"].count()))
    if tag=="all swaps":
        df=d.assign(original=y,swapped=z).groupby("object").agg({"env_id":"size","original":"sum","swapped":"sum"})
        df["change"] = df.swapped-df.original
        df.sort_values("change").to_csv(output/"swap_objects.csv",float_format="%.3f")
        for m in methods:
            pair = d[m+"_donor"].to_numpy()
            a = base["nom"].transpose(0,2,1) @ base["orig"]
            angle = np.degrees(R.from_matrix(a[d.index].transpose(0,2,1) @ a[pair]).magnitude())
            print(m,"angle median",round(np.median(angle),2),"under 5",int((angle<5).sum()),"above 15",int((angle>15).sum()))
for tag in variants[2:]:
    summary(tag,out["lock"] if not tag.startswith("swap") else out[tag+"_donor"]!=idx,[tag])
if "swap3" in variants:
    eligible = (out["swap_donor"]!=idx) & out[[m+"_paired" for m in ["swap","swap2","swap3"]]].all(axis=1)
    summary("all swaps",eligible,["swap","swap2","swap3"])
    summary("fixed same subset",eligible,["fixed"])
    summary("zero same subset",eligible,["zero"])

if "fixed" in variants:
    cohort=out[["zero_paired","fixed_paired"]].all(axis=1)
    for m in ["zero","fixed"]:
        summary("full common "+m,cohort,[m])

if "swap_swing" in variants:
    common = (out["swap_donor"]!=idx) & out[[m+"_paired" for m in ["swap","swap_y","swap_swing"]]].all(axis=1)
    for m in ["swap","swap_y","swap_swing"]:
        summary("parts "+m,common,[m])
if "swap_swing" in variants:
    print("sensitivity: match original durations before swapping")
    for m in ["swap","swap_y","swap_swing"]:
        same = out['0_n_turns'].to_numpy()-out['0_n_turns'].to_numpy()[out[m+"_donor"]]
        for tolerance in (0,1):
            d = out[common & (np.abs(same)<=tolerance)]
            print(m,"within",tolerance,"steps",len(d),d["0_success"].sum(),d[m+"_success"].sum())
    for m in ("0","zero","fixed"):
        durations = pd.read_csv(root/m/"episodes.csv").sort_values("env_id").steps.to_numpy()
        print(m,"pooled near J1-J6 time fraction in full common",round(
            out.loc[cohort,m+"_near_steps"].sum()/durations[cohort].sum(),5))
    for m in ["swap","swap2","swap3","swap_y","swap_swing"]:
        d = out[out[m+"_donor"]!=idx]
        print(m, "different donors", (d[m+"_donor"]!=d.swap_donor).sum())

if "fixed" in variants:
    print("post is the separate lift control head, J1-J6 gap < 5 deg sampled at end of each action")
    if "post_only" in variants:
        common_post = cohort & out.post_only_paired
        summary("post only common",common_post,["post_only"])
    for m in ["0","zero","fixed"]+(["post_only"] if "post_only" in variants else []):
        x,d = read(m)
        with np.load(root/m/'traces.npz') as f:
            q = f['h'][1:,:,44:50]
        length = np.diff(x['t'])[:, None]
        live = np.arange(len(q))[:,None] < d.steps.to_numpy()
        near = (np.rad2deg(np.minimum(q-lo,hi-q)).min(2)<5.) & live
        assert np.array_equal(near.sum(0),d.near_steps)
        seconds = np.round((near*length).sum(0),6)
        seconds_post = np.round((near*length*(x["mode"]==31)).sum(0),6)
        groups=[("matched",cohort),("all three succeeded",cohort & out[["0_success","zero_success","fixed_success"]].all(axis=1))] if m!="post_only" else []
        if "post_only" in variants and m in ("0","post_only"):
            groups += [("post common",common_post),("post both succeeded",common_post&out["0_success"]&out.post_only_success)]
        out[m+"_near_s"]=seconds
        out[m+"_post_near_s"]=seconds_post
        for group,mask in groups:
            print(m,group,mask.sum(),"total near seconds, post seconds, pct",np.round([seconds[mask].sum(),
                  seconds_post[mask].sum(),100*seconds_post[mask].sum()/seconds[mask].sum()],2),
                  "success w/near <1 s",int((d.success & mask & (seconds<1.)).sum()))

out.to_csv(output/"paired_rotation.csv",index=False,float_format="%.6f")
if "post_only" in variants:
    u=out[common_post].copy()
    for m in ['0','post_only']:
        print(m, len(u), u[m+'_success'].sum(),u[m+'_near_s'].mean(),(u[m+'_near_s']>=1).sum(),
              u[m+'_cost'].mean(), u[m+'_chassis_collision'].sum(),u[m+'_near_s'].quantile(.9))
        u[m+'_good']=u[m+'_success']&(u[m+'_near_s']<1)
    delta=u['post_only_good'].astype(int)-u['0_good'].astype(int)
    print("Good changes",delta.value_counts())
    obj=delta.groupby(u.object).agg(['sum','count'])
    index=np.random.default_rng(44).integers(len(obj),size=(20000,len(obj)))
    print("Good range",np.quantile(obj['sum'].to_numpy()[index].sum(1)/obj['count'].to_numpy()[index].sum(1),[.025,.975]))
    u.groupby('object').agg({'env_id':'size','0_success':'sum','post_only_success':'sum',
                            '0_good':'sum','post_only_good':'sum'}).to_csv(output/"post_objects.csv")
