"""Reduce one Wave (40 slots x 45 shapes) of Level02 simulation probes."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

root = Path(sys.argv[1]).resolve()
out = Path(__file__).resolve().parent
labels = pd.read_csv(out.parent/"Level02_WideV4_feedback_20261222/objects.csv").set_index("object").label
large = ["repellent", "conditioner", "power_drill"]
longbox = ["pudding_box", "toothpaste_1", "sugar_box", "lipton_tea"]


def matrix(q):
    return Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3)


def summarize(k):
    d = root/k
    e = pd.read_csv(d/"episodes.csv").sort_values("env_id").reset_index(drop=True)
    z = dict(np.load(d/"trace.npz"))
    T = len(z["dt"])
    t = np.arange(T)[:,None]
    n = len(e)
    assert n == 1800 and e.object.nunique() == 45 and e.object.value_counts().eq(40).all()
    assert np.array_equal(e.env_id,np.arange(n)) and (e.steps<=T).all()
    live = t < e.steps.to_numpy()
    ok = e.success.to_numpy()
    row = np.arange(n)
    eligible = z["eligible"] & live
    lock = eligible.argmax(0)
    enter = (z["mode"]!=31) & (z["next"]==31) & live
    at = enter.argmax(0)
    fired = enter.any(0)
    # Same proxy as the earlier grip check. Net forces can have other sources.
    f = z["proj"]
    opposite = (f.prod(-1)<0) & (np.abs(f).min(-1)>.5)
    touch = opposite & (z["width"]-z["requested"]>.002) & live
    tcp, cube = z["endtcp"], z["endobj"]
    R = matrix(tcp[...,3:7]).swapaxes(-2,-1)
    rel = (R @ (cube[...,:3]-tcp[...,:3])[...,None])[...,0]
    orient = R @ matrix(cube[...,3:7])
    windows = np.arange(T-4)[:,None]+np.arange(5)
    sustained = (touch[windows].sum(1)>=4) & touch[4:]
    drift = np.linalg.norm(rel[windows]-rel[:-4,None],axis=-1).max(1)
    cosine = ((orient[windows]*orient[:-4,None]).sum((-2,-1))-1)/2
    stable = (sustained & (drift<.01) & (cosine.min(1)>np.cos(np.deg2rad(10)))).any(0)
    near = (z["gap"].min(-1)<5) & live
    tilt = lambda a: np.degrees(np.arccos(np.clip(-a[at,row,2,2],-1,1)))
    actual = matrix(z["tcp"][...,3:7])
    data = pd.DataFrame(dict(env_id=row, name=e.object, label=e.object.map(labels), success=ok,
                             any_contact=touch.any(0), sustained=sustained.any(0), stable=stable,
                             lift=e.ever_lifted, chassis=e.chassis_collision, outcome=e.outcome,
                             near_s=(near*z["dt"][:,None]).sum(0), closed=fired, lock_frame=lock,
                             candidate=z["mode"][lock,row]-1, close_frame=np.where(fired,at,-1),
                             candidate_deg=np.where(fired,tilt(z["candidate"]),np.nan),
                             target_deg=np.where(fired,tilt(z["target"]),np.nan),
                             actual_deg=np.where(fired,tilt(actual),np.nan),
                             end_deg=np.where(fired,tilt(matrix(tcp[...,3:7])),np.nan),
                             contact_on_command=opposite[at,row]&fired))
    if "mass" in z:
        data["mass_kg"] = z["mass"]
    data["stage"] = np.select([ok, ~touch.any(0), ~sustained.any(0), ~stable],
                              ["success","no_pair","brief","slip"], default="after_hold")
    # Validate the first-locked bout, leaving post-close behavior to the original model.
    if k in ("position","rotation"):
        s = slice(0,3) if k=="position" else slice(3,6)
        fixed = z["applied"][lock-1,row,s]
        assert np.all((z["applied"][...,s] == fixed[None]).all(-1)[eligible])
    if k=="horizon":
        assert not z["horizon"][eligible].any()
    print(k, "eligible",eligible.any(0).sum(),"times",np.unique(z["horizon"][eligible],return_counts=True))
    if k=="normal":
        print("first close", fired.sum(),"top",[(data[m]<=30).sum() for m in ("candidate_deg","target_deg","actual_deg","end_deg")])
        for s in (slice(0,3),slice(3,6)):
            print("saturated", (abs(z["u"][at,row,s]).max(1)[fired]>.9999).sum())
        print("success, short check",pd.crosstab(data.success,data.stable))
        print("failures",data.stage.value_counts())
        for name in large+["book_holder_3","pitcher","grey_plate","square_plate_1"]:
            m = (e.object==name).to_numpy()
            use = touch & ((z['mode']==31)|(z['next']==31))
            i = use.argmax(0)
            g = m & use.any(0) & (i+2<e.steps.to_numpy()) & ~ok
            at0, at2 = (i[g],row[g]),(i[g]+2,row[g])
            if not g.any(): continue
            samples = [z["width"][at0],z["width"][at2],tcp[at2][:,2]-tcp[at0][:,2],cube[at2][:,2]-cube[at0][:,2]]
            print(name,"lost following",g.sum(),np.round(np.median(np.array(samples)*1000,axis=1),1))
    return data,z


def matching(b,z,c,r,key):
    assert b.name.equals(c.name) and np.array_equal(z["dt"][:min(len(z['dt']),len(r['dt']))],r["dt"][:min(len(z['dt']),len(r['dt']))])
    stop = b.lock_frame.to_numpy() if key in ("rotation","position","horizon","lead") else np.zeros(len(b),int)
    rows = np.arange(len(b))
    n = min(len(z["dt"]),len(r["dt"]))
    t = np.arange(n)[:,None]
    keep = np.ones(len(b),bool)
    for feature in ("tcp","base","cube","u","mode","choice","gap"):
        pre = (t < stop) if feature in ("u","choice") else (t<=stop)
        dif = (z[feature][:n]!=r[feature][:n]).reshape(n,len(b),-1).any(-1)
        keep &= ~(pre & dif).any(0)
    if key in ("rotation","position","horizon","lead"):
        keep &= (stop==c.lock_frame.to_numpy()) & (b.candidate.to_numpy()==c.candidate.to_numpy())
    return keep


keys = ["normal"] + sys.argv[2:]
base,z = summarize("normal")
by_model,counts,pairs = [],[],[]
for k in keys:
    df,r = (base,z) if k=="normal" else summarize(k)
    keep = matching(base,z,df,r,k)
    df["matched"] = keep
    by_model.append(df.assign(probe=k))
    for name,mask in [("all",np.ones(len(df),bool)),("heavy",df.name.isin(large)),("other",~df.name.isin(large)),
                      ("longbox",df.name.isin(longbox))]+[(obj,df.name==obj) for obj in sorted(df.name.unique())]:
        a,b = base[mask],df[mask]
        counts.append(dict(probe=k,group=name,n=len(b),success=b.success.sum(),any_contact=b.any_contact.sum(),
                           sustained=b.sustained.sum(),stable=b.stable.sum(),lift=b.lift.sum(),near_s=b.near_s.mean(),
                           chassis=b.chassis.sum(),closed=b.closed.sum(),top=(b.actual_deg<=30).sum(),
                           gained=(b.success & ~a.success).sum(),lost=(a.success & ~b.success).sum()))
        m = mask & keep
        a,b = base[m],df[m]
        pairs.append(dict(probe=k,group=name,matched=len(a),base=a.success.sum(),alt=b.success.sum(),
                          gained=(b.success & ~a.success).sum(),lost=(a.success & ~b.success).sum(),
                          stable_base=a.stable.sum(),stable_alt=b.stable.sum()))
    if k!="normal": del r
pd.concat(by_model).to_csv(out/"episodes.csv.gz",index=False,float_format="%.6g")
counts = pd.DataFrame(counts)
counts.to_csv(out/"results.csv",index=False,float_format="%.6g")
pairs = pd.DataFrame(pairs)
pairs.to_csv(out/"paired.csv",index=False)
print(counts[counts.group=="all"].round(3).to_string(index=False))
print(pairs[pairs.group=="all"].to_string(index=False))
