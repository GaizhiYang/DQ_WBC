"""Does Wide already encode its future contact pose? Fixed-policy baseline successes only.
No PPO training, no inference-time changes, no labels from wrist interventions.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
import torch
from torch import nn

torch.set_num_threads(1)
root = Path(__file__).resolve().parent
src = root.parent/'wide_twist_20261221'
df = pd.read_csv(src/'contacts.csv')
with np.load(src/'features.npz') as f:
    assert np.array_equal(f['env_id'],df.env_id)
    features = f['x'].astype(np.float32)
use = df['0_usable'].eq(True).to_numpy()
d = df[use].reset_index(drop=True)
X = features[use]
scale = np.array([.06]*3 + [np.pi/3]*3)
labels = d[['0_'+k for k in ('x_m','y_m','z_m','rx_rad','ry_rad','rz_rad')]].to_numpy()/scale
assert np.isfinite(labels).all()
key = d.groupby(['object','grasp']).ngroup().to_numpy()
split = d.slot.to_numpy()%5
print('n',len(d),'objects',d.object.nunique(),'object/grasp pairs',len(np.unique(key)))

def fit_predict(feat, train, valid):
    mu = feat[train].mean(0)
    std = np.maximum(feat[train].std(0),.0001)
    x = torch.from_numpy((feat-mu)/std)
    y = torch.from_numpy(labels).float()
    layer = nn.Linear(feat.shape[1],6)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    opt = torch.optim.Adam(layer.parameters(),lr=.003)
    for _ in range(100):
        loss = nn.functional.smooth_l1_loss(layer(x[train]),y[train])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return layer(x[valid]).detach().numpy()


def project(x):
    return x / np.maximum(1.,np.linalg.norm(x,axis=1,keepdims=True))


def avg(label):
    x = labels[label]
    r = Rotation.from_rotvec(x[:,3:]*scale[3]).mean().as_rotvec()
    return np.r_[x[:,:3].mean(0),r/scale[3]]


def err(pred,true):
    p = np.linalg.norm(pred[:,:3]-true[:,:3],axis=1)*scale[0]*1000
    angle = (Rotation.from_rotvec(pred[:,3:]*scale[3]).inv()*
             Rotation.from_rotvec(true[:,3:]*scale[3])).magnitude()
    return p,np.degrees(angle)


preds = {name:np.zeros_like(labels) for name in ['candidate','mean_by_pair','from_10','from_128']}
available = np.zeros(len(d),bool)
for i in range(5):
    train, test = split!=i,split==i
    for k in np.unique(key[test]):
        seen = train & (key==k)
        if seen.any():
            available[test&(key==k)] = True
            preds['mean_by_pair'][test&(key==k)] = avg(seen)
    for name,x in [('from_128',X[:,:128]),('from_10',X[:,128:138])]:
        y = fit_predict(x,train,test)
        preds[name][test] = np.column_stack([project(y[:,:3]),project(y[:,3:])])
print('n, predictor, median mm/deg, mean mm/deg')
res = d[['env_id','object','grasp','slot']].copy()
res['seen_pair'] = available
for name, pred in preds.items():
    p,r = err(pred,labels)
    if name=='mean_by_pair':
        p[~available] = r[~available] = np.nan
    res[name+'_mm'],res[name+'_deg'] = p,r
    for sub in (np.ones(len(d),bool),available):
        if name=='mean_by_pair' and sub.all():
            continue
        print(sub.sum(),name,np.round([np.median(p[sub]),np.median(r[sub]),p[sub].mean(),r[sub].mean()],2))
res.to_csv(root/'linear_probe.csv',index=False,float_format='%.6f')
