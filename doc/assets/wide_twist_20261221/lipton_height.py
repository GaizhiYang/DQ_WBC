"""CPU geometry check. Run from DQ_WBC with Python from dqwbc. No policy rollout or path execution."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R

root = Path.cwd() / 'DQ_high-level'
sys.path.insert(0, str(root))
from tools import piper_mesh as pm
from tools.piper_bank_ik import solve_paths
from utils.config import load_cfg
from utils.conveyor import conveyor_objects
from utils.d1_piper_robot import load_d1_piper_spec

# Frozen V3 XDown 30k s44, Level02 seed 32500, 20 lanes per object.
# env 462, first lock, step index 25. Candidate 19 at 0.3 s (choice=49), before correction.
p = np.array([.284498036, .542598724, .143886000])
r = np.array([[-.799097002, .179859400, .573667705],
              [ .141278669, .983658552,-.111606225],
              [-.584366560,-.008137197,-.811448932]])
spec = load_d1_piper_spec()
W = R.from_quat([-.006830629, .004393284,-.635921121,.771711230]).as_matrix()
arm_z = .445103198 + W[2] @ spec.arm_base_position
table_z = .57701087
angles = np.arange(-60, 61)
heights = np.arange(30, 61)
d = .025  # Estimate based on the collision mesh. TCP +Y spans the jaw opening.
bank = np.load(root / 'data/asset/d1_shapes/inputs_v3_45_xdown.npz')
g = bank['grasp/lipton_tea'][19]
width = bank['width/lipton_tea'][19]
cfg = load_cfg(root / 'data/cfg/DQ_teacher_d1_piper_shapes.yaml')
obj = conveyor_objects(cfg['env']['asset']['asset_multi'])['lipton_tea']
_, mesh = pm._mesh('lipton_tea', obj)
# Verify opposing mesh intersections for this box only.
from scipy.spatial import ConvexHull
planes = ConvexHull(mesh.reshape(-1, 3)).equations
dot = planes[:, :3] @ g[:3, 1]
off = planes[:, :3] @ (g[:3, 3] + d*g[:3, 2]) + planes[:, 3]
assert np.all(off < 0)
hi = np.min(-off[dot>0]/dot[dot>0])
lo = np.max(-off[dot<0]/dot[dot<0])
assert abs(hi-width/2) + abs(lo+width/2) < .001
rot = R.from_euler('y', angles, degrees=True).as_matrix()
def pivot(position, rotation):
    new_r = rotation @ rot
    return position + d*(rotation[:,2]-new_r[:,:,2]), new_r
po, ro = pivot(g[:3,3], g[:3,:3])
points,_ = pm._surface(mesh, 5400, np.random.default_rng(44))
back = np.array(spec.grasp_rotation_correction).T  # mesh sampler uses X for jaw
hits = pm._intersections(points, po, ro @ back, np.full(len(angles), width))
pa, ra = pivot(p, r)
clearance = pm._clearance(W @ ra @ back, pa @ W.T + [0., 0., arm_z-table_z])
geo = (clearance > .001) & (hits.sum(axis=1) == 0)
tilt = np.rad2deg(np.arccos(np.clip(-(W @ ra)[:,2,2], -1., 1.)))
targets = np.broadcast_to(np.eye(4), (len(heights), len(angles), 4,4)).copy()
targets[:,:,:3,:3] = ra
targets[:,:,:3,3] = pa + (heights[:,None,None]/100-table_z)*W[2]
# Same fixed branch across 6 cm pregrasp, grasp, and 12 cm lift in arm-base coordinates.
result = solve_paths(targets.reshape(-1,4,4), allow_flip=False)
q = result['q']
gaps = np.minimum(q - spec.lower[16:22],spec.upper[16:22] - q)
margin = np.rad2deg(gaps.min((1,2))).reshape(len(heights), len(angles))
valid = result['valid'].reshape(margin.shape) & geo[None]
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['height_cm','valid_count','best_turn_deg','tilt_deg','margin_deg','top_best_margin_deg','oblique_best_margin_deg'])
for height, m, ok in zip(heights,margin,valid):
    row = [height, ok.sum()]
    if ok.any():
        k = np.argmax(np.where(ok, m, -np.inf))
        row.extend([angles[k], round(tilt[k],2), round(m[k],2)])
        for zone in (tilt<=30, tilt>30):
            row.append(round(m[ok&zone].max(),2) if (ok&zone).any() else '')
    else:
        row += ['']*5
    writer.writerow(row)
