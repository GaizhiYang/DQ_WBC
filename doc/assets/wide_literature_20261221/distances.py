"""Counterfactual diagnostic, no training. Match each first approach to the same two wrist offsets."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(sys.argv[1])
out = Path(__file__).resolve().parent
meta = pd.read_csv(out.parent/'wide_twist_20261221/pairs.csv')
contact = pd.read_csv(out.parent/'wide_twist_20261221/contacts.csv')
variants = ['0', '-15', '15']
keep = meta[[v+'_paired' for v in variants]].all(axis=1)
assert np.array_equal(meta.env_id, contact.env_id)
df = meta[['env_id','object','slot','lock_step']].copy()
df['matched'] = keep


def score(p, rot, g, idx):
    dp = np.linalg.norm(p[:, None] - g[:,:,:3,3],axis=-1)
    relative = g[:,:,:3,:3].transpose(0,1,3,2) @ rot[:,None]
    # |q1 . q2| = cos(theta/2) = sqrt(1 + trace(R1.T R2))/2.
    cosine = np.sqrt(np.clip((np.trace(relative,axis1=-2,axis2=-1)+1)/4,0,1))
    metric = dp + 1 - cosine
    return {'origin':np.linalg.norm(p,axis=1),'xyz':dp.min(1),'gap':metric.min(1),
            'chosen_gap':metric[np.arange(len(p)),idx]}


for v in variants:
    with np.load(ROOT/v/'traces.npz') as raw:
        h, bank, names = raw['h'], raw['g'], raw['names']
    with np.load(ROOT/v/'turn.npz') as z:
        lock = z['start'].argmax(0)
        j = np.arange(len(lock))
        idx = z['choice'][lock,j]%30
        candidate = z['nominal'][lock,j]
        target = z['target'][lock,j]
        raw_p = z['sample'][:,2:5]
    assert np.array_equal(names[j%len(names)], meta.object)
    d = pd.read_csv(ROOT/v/'episodes.csv').sort_values('env_id').reset_index(drop=True)
    assert np.array_equal(d.success,meta[v+'_success'])
    df[v+'_success'] = d.success
    g = bank[j%len(names)]
    assert np.array_equal(idx[keep],meta.grasp[keep])
    # Reconstruct the corrected target in the object frame before any motion.
    local = g[j,idx]
    norm = np.linalg.norm(raw_p,axis=1,keepdims=True)
    dp = .06 * raw_p * np.tanh(norm) / norm.clip(min=1e-8)
    goal_p = local[:,:3,3] + (local[:,:3,:3] @ dp[:,:,None])[:,:,0]
    goal_r = local[:,:3,:3] @ (candidate.transpose(0,2,1) @ target)
    for name,x in score(goal_p,goal_r,g,idx).items():
        df[v+'_target_'+name] = np.where(keep,x,np.nan)
    close = contact[v+'_trigger'].fillna(-1).to_numpy(dtype=int)
    for label,t in [('lock',lock),('after3',lock+3),('after6',lock+6),('close',close)]:
        valid = keep & (t>=lock) & (t<=close) & (t<d.steps.to_numpy())
        frames = h[t.clip(0,len(h)-1),j]
        obj_inv = Rot.from_quat(frames[:,6:10]).inv()
        p = obj_inv.apply(frames[:,:3]-frames[:,3:6])
        rot = (obj_inv*Rot.from_quat(frames[:,40:44])).as_matrix()
        for name,x in score(p,rot,g,idx).items():
            df[v+'_'+label+'_'+name] = np.where(valid,x,np.nan)

df.to_csv(out/'distances.csv',index=False,float_format='%.9g')
y = df[[v+'_success' for v in variants]].to_numpy().astype(int)
varied = (y.min(1)!=y.max(1)) & keep
print('matched',keep.sum(),'outcome differs',varied.sum())
for label in ('target','lock','after3','after6','close'):
    for m in ('origin','xyz','gap','chosen_gap'):
        x = df[[v+'_'+label+'_'+m for v in variants]].to_numpy()
        # Require all 3 branches, and only compare success vs failure within the same scene.
        mask = varied.to_numpy() & np.isfinite(x).all(axis=1)
        yd,xd = y[mask], x[mask]
        good = yd[:,:,None]>yd[:,None,:]
        delta = xd[:,None,:]-xd[:,:,None]
        correct = np.where(delta>1e-7,1.,np.where(delta< -1e-7,0.,.5))
        scene = (correct*good).sum((1,2))/good.sum((1,2))
        # Resample objects, not individual comparisons as if independent.
        table = pd.DataFrame({'name':df.object.to_numpy()[mask],'x':scene}).groupby('name').x.agg(['sum','count'])
        b = np.random.default_rng(44).integers(len(table),size=(10000,len(table)))
        interval = np.quantile(table['sum'].to_numpy()[b].sum(1)/table['count'].to_numpy()[b].sum(1),[.025,.975])
        print(label,m,len(scene), np.round(100*np.r_[scene.mean(),interval],1))


def lock_cmd(tag):
    with np.load(ROOT/tag/'turn.npz') as z:
        i = z['start'].argmax(0)
        a = z['a'][i,np.arange(len(i)),3:6][keep.to_numpy()]
    return Rot.from_rotvec(.06*a.astype(float))


base = lock_cmd('0')
for v in variants[1:]:
    diff = np.rad2deg((base.inv()*lock_cmd(v)).magnitude())
    print(v, 'first rotation command change, degrees median',round(np.median(diff),3),
          'under 2 degrees',int((diff<2).sum()),'out of',len(diff))
