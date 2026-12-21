"""Build per-angle descriptors using only information at lock time and fixed asset geometry."""
from pathlib import Path
import os
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
import torch

high = Path.cwd() / 'DQ_high-level'
sys.path.insert(0, str(high))
from tools import piper_mesh as mesh
from tools.piper_bank_ik import solve_paths
from utils.config import load_cfg
from utils.conveyor import conveyor_objects
from utils.d1_piper_robot import load_d1_piper_spec

folder = Path(os.environ['OUT'])
spec = load_d1_piper_spec()
cfg = load_cfg(high/'data/cfg/DQ_teacher_d1_piper_shapes.yaml')
assets = conveyor_objects(cfg['env']['asset']['asset_multi'])
bank = np.load(high/'data/asset/d1_shapes/inputs_v3_45_xdown.npz')
with np.load(folder/'0'/'turn.npz') as f:
    d = dict(f)
with np.load(folder/'0'/'traces.npz') as f:
    g, names, rest_q, rest_z = f['g'], f['names'], f['baseq'], f['zrest']
    h = f['h']
i = d['start'].argmax(0)
j = np.arange(len(i))
n = len(j)
grasp = d['choice'][i, j] % 30
assert np.array_equal(d['sample'][:, 1], d['choice'][i,j])
nominal, orig = d['nominal'][i, j], d['original'][i, j]
rot = R.from_matrix(nominal.transpose(0,2,1) @ orig).as_quat()
lim = 2*np.arccos(np.clip(np.cos(np.pi/6)/np.linalg.norm(rot[:,[1,3]],axis=-1),0,1))
twist = d['twist'][i,j]
offset = np.clip(twist[:,None]+np.deg2rad([0.,-15.,15.]),-lim[:,None],lim[:,None])-twist[:,None]
offset[:,0] = 0.
target = orig[:,None] @ R.from_euler('y',offset.ravel()).as_matrix().reshape(n,3,3,3)
for col, tag in enumerate(['0','-15','15']):
    with np.load(folder/tag/'turn.npz') as data:
        # Cross-check predicted arm targets against the interventions. No execution results used.
        match = (data['sample'] == d['sample']).all(1) & (data['start'].argmax(0) == i)
        np.testing.assert_allclose(target[match,col],data['target'][i,j][match],atol=2.e-5)

# Position from the same XYZ sample for all three actions. Convert to object frame via the selected bank entry.
nom_obj = g[j % len(names),grasp]
u = d['sample'][:,2:5].astype(float)
length = np.linalg.norm(u,axis=1,keepdims=True)
local = u * (.06*np.tanh(length) / length.clip(min=1e-8))
p_obj = nom_obj[:,:3,3] + (nom_obj[:,:3,:3] @ local[:,:,None])[:,:,0]
r_obj = (nom_obj[:,:3,:3] @ nominal.transpose(0,2,1))[:,None] @ target
back = np.asarray(spec.grasp_rotation_correction).T
rest = R.from_quat(rest_q).as_matrix()
clearance = mesh._clearance((rest[:,None] @ r_obj @ back).reshape(-1,3,3),
                             np.repeat((rest @ p_obj[:,:,None])[:,:,0] + rest_z[:,None]*[0.,0.,1.],3,0))
hits = np.zeros((n,3,2))
for k, name in enumerate(names):
    mask = j % len(names) == k
    np.testing.assert_allclose(g[k],bank['grasp/'+name],atol=1e-5)
    width = bank['width/'+name][grasp[mask]]
    _, tri = mesh._mesh(name, assets[name])
    cloud, _ = mesh._surface(tri, 5400, np.random.default_rng(44))
    hits[mask] = mesh._intersections(cloud,np.repeat(p_obj[mask],3,0),
                                      (r_obj[mask] @ back).reshape(-1,3,3),np.repeat(width,3)).reshape(-1,3,2)

# Fixed-base reachability descriptors. Invalid does not imply task failure.
pose = np.tile(np.eye(4), (n,3,1,1))
pose[:,:,:3,3],pose[:,:,:3,:3] = d['center'][:,None],target
path = solve_paths(pose.reshape(-1,4,4), allow_flip=False)
ok = path['valid'].reshape(n,3)
q = path['q'].reshape(n,3,3,6)
margin = np.minimum(q - np.asarray(spec.lower[16:22]), np.asarray(spec.upper[16:22]) - q)
travel = np.max(np.abs(q[:,:,0] - h[i,j,None,44:50]),axis=2)
# Command slew needed to reach today's waypoint, not a prediction of the actual contact time.
retreat = .08 / (1+np.exp(-d['sample'][:,8]))
move = d['center'][:,None] - retreat[:,None,None]*target[:,:,:,2] - d['cmd'][:,None]
turn = R.from_matrix((target @ d['cmd_r'][:,None].swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(n,3,3)
turn_steps = np.max(np.abs(turn), axis=2) / .06
move_steps = np.max(np.abs(move), axis=2) / .02
geo = np.dstack((offset, twist[:,None]+offset, clearance.reshape(n,3), np.log1p(hits), ok,
                 np.where(ok,margin.min((2,3)),0),np.where(ok,travel,0),turn_steps,move_steps,
                 move, turn))
assert np.isfinite(geo).all()
print('angle-conditioned descriptors', geo.shape)
np.savez_compressed(folder/'geometry.npz', x=geo.astype('float32'))
