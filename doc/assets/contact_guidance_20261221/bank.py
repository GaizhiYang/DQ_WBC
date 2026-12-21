"""Pose origins and approach rays in the V4 bank versus current center-based guidance."""
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
bank = out.parents[2]/"DQ_high-level/data/asset/d1_shapes/inputs_v4_45.npz"
rows = []
with np.load(bank) as z:
    assert z["metadata/grasp_frame"].item()=="piper_tcp"
    for key in z.files:
        if not key.startswith("grasp/"):
            continue
        name = key.split('/')[1]
        g = z[key].astype(float)
        assert g.shape==(30,4,4)
        p,axis = g[:,:3,3],g[:,:3,2]
        norm = np.linalg.norm(p,axis=1)
        theta = np.rad2deg(np.arccos(np.clip((-p*axis).sum(1)/norm,-1,1)))
        perpendicular = np.linalg.norm(np.cross(p,axis),axis=1)
        rows.append([name,1000*np.median(norm),np.median(theta),1000*np.median(perpendicular),
                     (norm>.06).sum(),(theta>45).sum(),z['screen/success/'+name].all(1).sum()])
result = pd.DataFrame(rows,columns=['object','median_tcp_origin_mm','median_to_origin_angle_deg',
                                    'median_perp_mm','offset_gt6cm','angle_gt45','selection_pass_all'])
assert len(result)==45
result.to_csv(out/'bank.csv',index=False,float_format='%.3f')
print(result[['offset_gt6cm','angle_gt45','selection_pass_all']].sum())
