"""Direct contribution at identical pre-close observations. Does not evolve a second trajectory."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
import torch

out=Path(__file__).resolve().parent
runs=Path("DQ_high-level/DQ_teacher/d1-piper-pick-shapes45-ekf")
for key,variant in (("W","limit"),("F","feedback_limit")):
    path = runs / f"hybrid_wide_{variant}_v4_current_time_level02_shapes45_s44/checkpoints"
    def weights(tag):
        return torch.load(path/(tag+".pt"),map_location="cpu")["policy"]
    ck = weights("agent_25000")
    best = weights("best_agent")
    assert ck.keys()==best.keys() and all(torch.equal(ck[k],best[k]) for k in ck)
    assert ck['correction.weight'].shape==(10,128 if key=="W" else 133)
coeff = ck["correction.weight"][:,-5:].numpy()
def bounded(x,bound):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return bound*x*np.tanh(norm)/np.maximum(norm,1e-8)
def rot(x):
    return Rotation.from_rotvec(bounded(x[:,3:6],np.pi/3))
rows=[]
for arg in sys.argv[1:]:
    data=Path(arg)
    e=pd.read_csv(out/data.name/"F.csv.gz")
    z=dict(np.load(data/"F/trace.npz"))
    pre=(np.arange(len(z["dt"]))[:,None]<e.steps.values) & (z["mode"]!=31)
    raw=z["raw"][pre]
    a,fb=raw[:,:10],raw[:,10:]
    # Validate the exponential-map convention using recorded target and candidate rotations.
    correct=Rotation.from_matrix(z["candidate"][pre])*rot(a)
    assert (correct.inv()*Rotation.from_matrix(z["target"][pre])).magnitude().max()<1e-5
    np.testing.assert_allclose(np.clip(1.-z["gap"][:,:,4][pre]/10.,0.,1.),fb[:,3:].sum(1),atol=2e-6)
    for name,cols in (("all",slice(None)),("rotation",slice(0,3)),("J5",slice(3,5))):
        b=a-fb[:,cols]@coeff[:,cols].T
        deg=np.rad2deg((rot(a).inv()*rot(b)).magnitude())
        mm=np.linalg.norm(bounded(a[:,:3],60)-bounded(b[:,:3],60),axis=-1)
        for k,mask in (("pre",np.ones(len(a),bool)),("lock",z["mode"][pre]>0),
                       ("enter",z["next"][pre]==31),("J5<5",z["gap"][:,:,4][pre]<5)):
            rows.append(dict(seed=int(data.name),removed=name,phase=k,n=mask.sum(),
                pos_mm=mm[mask].mean(),pos_p90_mm=np.percentile(mm[mask],90),
                rotation_deg=deg[mask].mean(),rotation_p90_deg=np.percentile(deg[mask],90),
                close_flips=((a[mask,7]<0)!=(b[mask,7]<0)).sum()))
r=pd.DataFrame(rows)
r.to_csv(out/"same_state.csv",index=False,float_format="%.8g")
print(r.round(3).to_string(index=False))
