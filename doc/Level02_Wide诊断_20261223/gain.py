"""Pair the same 25k policy at two aperture gains, by seed and environment."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
p = Path(sys.argv[1]).resolve()
ref = Path(sys.argv[2]).resolve()
heavy = ["repellent", "conditioner", "power_drill"]
labels = pd.read_csv(out.parent/"Level02_WideV4_feedback_20261222/objects.csv").set_index("object").label
frames = []
for seed, base, alt in [(42201,p/"normal",p/"kp100"),(42202,ref,p/"42202/kp100")]:
    def read(d):
        df = pd.read_csv(d/"episodes.csv").sort_values("env_id").reset_index(drop=True)
        assert len(df)==1800 and df.object.value_counts().eq(40).all()
        return df,np.load(d/"trace.npz")
    a,z=read(base)
    b,r=read(alt)
    assert np.array_equal(a.env_id,b.env_id) and np.array_equal(a.object,b.object)
    assert np.array_equal(a.belt_vy_mps,b.belt_vy_mps)
    for field in ["cube","tcp","base","gap"]:
        np.testing.assert_array_equal(z[field][0],r[field][0])
    np.testing.assert_allclose(r["mass"],np.where(b.object.isin(heavy),.5,.1),rtol=1e-5)
    def near(e,v):
        live = np.arange(len(v["dt"]))[:,None]<e.steps.to_numpy()
        return (((v["gap"].min(-1)<5)&live)*v["dt"][:,None]).sum(0)
    f = pd.DataFrame(dict(seed=seed,env_id=a.env_id,object=a.object,label=a.object.map(labels),
                          kg=r["mass"],kp50=a.success,kp100=b.success,
                          near50_s=near(a,z),near100_s=near(b,r),
                          fell50=a.object_fell,fell100=b.object_fell,
                          chassis50=a.chassis_collision,chassis100=b.chassis_collision))
    frames.append(f)
df=pd.concat(frames,ignore_index=True)
df.to_csv(out/"gain_episodes.csv.gz",index=False,float_format="%.6g")
rows=[]
for k,g in [("all",df),*df.groupby("seed")]:
    for obj,u in [("all",g),("heavy",g[g.object.isin(heavy)]),("other",g[~g.object.isin(heavy)]),*g.groupby("object")]:
        gained = (~u.kp50 & u.kp100).sum()
        lost = (u.kp50 & ~u.kp100).sum()
        rows.append(dict(seed=k,group=obj,n=len(u),kp50=u.kp50.sum(),kp100=u.kp100.sum(),gained=gained,lost=lost,
                         diff=gained-lost,near50=u.near50_s.mean(),near100=u.near100_s.mean(),
                         chassis50=u.chassis50.sum(),chassis100=u.chassis100.sum()))
a=pd.DataFrame(rows)
a.to_csv(out/"gain.csv",index=False,float_format="%.6g")
print(a[a.group.isin(["all","heavy","other"]+heavy)].round(3).to_string(index=False))
print(a[(a.seed=="all") & (a.n==80)].sort_values("diff").head(5).to_string(index=False))
