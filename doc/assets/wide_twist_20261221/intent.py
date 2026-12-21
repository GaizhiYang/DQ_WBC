"""CPU pilot. Predict a physically observed successful contact pose from the first lock state.
This is cross-fitted pose prediction, not an evaluation of a new robot policy.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
folder = Path(os.getenv("OUT", Path(__file__).resolve().parent))
df = pd.read_csv(folder/'contacts.csv')
X = np.load(folder/'features.npz')['x']
tags = ["0","-15","15"]
usable = np.stack([df[t+'_usable'].eq(True).to_numpy() for t in tags],axis=1)
cols = ['x_m','y_m','z_m','rx_rad','ry_rad','rz_rad']
pose = np.stack([df[[t+'_'+k for k in cols]].to_numpy() for t in tags],axis=1)
pose[~usable] = 0.
n = len(X)
assert usable.sum() and np.isfinite(pose).all()
rows, ids = np.where(usable)
p = pose[rows,ids,:3]
rot = R.from_rotvec(pose[rows,ids,3:])
ty = R.from_quat(rot.as_quat() * [0.,1.,0.,1.])
swing = (rot * ty.inv()).as_rotvec()
assert np.abs(swing[:,1]).max()<1e-5
turn = np.rad2deg(ty.as_rotvec()[:,1])
bins = np.rint(turn / 10).astype(int) + 6
centers = np.arange(-60.,61.,10.)
target = np.column_stack((p/.06, swing[:,[0,2]]/(np.pi/3), (turn-centers[bins])/5.))
assert np.max(np.abs(target))<=1.00001
target = torch.from_numpy(target).float()
wt = torch.tensor(1./usable.sum(1)[rows],dtype=torch.float32)
bins = torch.from_numpy(bins).long()


class ContactGoal(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width,128),nn.ELU(),nn.Linear(128,64),nn.ELU())
        self.scores = nn.Linear(64,13)
        self.pose = nn.Sequential(nn.Linear(65,64),nn.ELU(),nn.Linear(64,6))

    def forward(self,x,labels=None):
        z = self.encoder(x)
        scores = self.scores(z)
        if labels is None:
            labels = scores.argmax(1)
        local = self.pose(torch.cat([z,(labels[:,None].float()-6)/6.],dim=1))
        return scores,local


def project(v):
    return v/np.maximum(1.,np.linalg.norm(v,axis=1,keepdims=True))


def decode(k, u):
    pos = .06 * project(u[:,:3])
    s = project(u[:,[3,4]]) * np.pi/3
    swing = R.from_rotvec(np.column_stack((s[:,0], np.zeros(len(k)), s[:,1])))
    limit = 2*np.arccos(np.minimum(1.,np.cos(np.pi/6)/np.cos(swing.magnitude()/2)))
    a = np.clip(np.deg2rad(centers[k]+5*np.clip(u[:,5],-1.,1.)),-limit,limit)
    result = np.column_stack((pos,(swing*R.from_euler('y',a)).as_rotvec()))
    assert np.linalg.norm(result[:,3:],axis=1).max() <= np.pi/3 + 1e-6
    return result


def fit_predict(x,groups,onehot=False):
    pred = np.zeros((len(x),6))
    for f in range(5):
        test = groups == f
        train = (~test) & usable.any(1)
        xn = torch.tensor((x-x[train].mean(0))/x[train].std(0).clip(min=1e-4),dtype=torch.float32)
        if onehot:
            xn = torch.tensor(x * (x[train].sum(0)>0),dtype=torch.float32)
        sel = train[rows]
        torch.manual_seed(44+f)
        model = ContactGoal(x.shape[1])
        opt = torch.optim.AdamW(model.parameters(),lr=.001)
        for _ in range(100):
            logits,u = model(xn[rows[sel]],bins[sel])
            label = F.cross_entropy(logits,bins[sel],reduction='none')
            error = F.smooth_l1_loss(u,target[sel],reduction='none').sum(1)
            loss = ((label+error)*wt[sel]).sum()/wt[sel].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            logits,u = model(xn[test])
            pred[test] = decode(logits.argmax(1).numpy(),u.numpy())
    return pred


def fit_single(x,groups):
    # Same hidden widths, split, use weights and optimizer. A single local pose in R^6.
    raw = torch.tensor(pose[rows,ids] / [.06,.06,.06,np.pi/3,np.pi/3,np.pi/3],dtype=torch.float32)
    pred = np.zeros((len(x),6))
    for f in range(5):
        test = groups == f
        train = (~test) & usable.any(1)
        xn = torch.tensor((x-x[train].mean(0))/x[train].std(0).clip(min=1e-4),dtype=torch.float32)
        sel = train[rows]
        torch.manual_seed(44+f)
        model = nn.Sequential(nn.Linear(x.shape[1],128),nn.ELU(),nn.Linear(128,64),nn.ELU(),nn.Linear(64,6))
        opt = torch.optim.AdamW(model.parameters(),lr=.001)
        for _ in range(100):
            u = model(xn[rows[sel]])
            err = F.smooth_l1_loss(u,raw[sel],reduction='none').sum(1)
            loss = (err*wt[sel]).sum()/wt[sel].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            u = model(xn[test]).numpy()
            pred[test] = np.column_stack((.06*project(u[:,:3]),np.pi/3*project(u[:,3:])))
    return pred


def squash(v,limit):
    mag = np.linalg.norm(v,axis=1,keepdims=True)
    return limit*np.tanh(mag)*v/np.maximum(mag,1e-8)


raw = X[:,128:138]
original = np.column_stack((squash(raw[:,:3],.06),squash(raw[:,3:6],np.pi/3)))
output = df[['env_id','slot','object','grasp','horizon']].copy()


def evaluate(name, pred):
    delta_mm = np.linalg.norm(pred[:,None,:3]-pose[:,:,:3],axis=2)*1000.
    diff = R.from_rotvec(np.repeat(pred[:,3:],3,axis=0)).inv()*R.from_rotvec(pose[:,:,3:].reshape(-1,3))
    delta_deg = np.rad2deg(diff.magnitude()).reshape(n,3)
    err = np.where(usable, delta_mm/60.+delta_deg/60., np.inf)
    closest = err.argmin(1)
    for key, data in [('mm',delta_mm),('deg',delta_deg)]:
        output[name+'_'+key] = np.where(usable.any(1),data[np.arange(n),closest],np.nan)
    within = (delta_mm<=10.) & (delta_deg<=15.) & usable
    for label,mask in [('all',usable.any(1)),('original',usable[:,0])]:
        cols = closest if label=='all' else np.zeros(n,dtype=int)
        a,b = (z[np.arange(n),cols][mask] for z in [delta_mm, delta_deg])
        count = (within.any(1)[mask] if label=='all' else within[mask,0]).sum()
        print(name,label,len(a),'median mm / deg',np.round([np.median(a),np.median(b)],2),
              'within both tolerances',count)
    output[name+'_within'] = np.where(usable.any(1),within.any(1).astype(float),np.nan)


evaluate('old_target',original)
# Object and candidate identity only. No state variation within the same object and grasp.
codes = pd.get_dummies(df.object + '_' + df.grasp.astype(str)).to_numpy(dtype=np.float32)
codes = np.column_stack([codes,pd.get_dummies(df.object).to_numpy(dtype=np.float32)])
scenario = df.slot.to_numpy()%5
evaluate('identity',fit_predict(codes,scenario,onehot=True))
single = fit_single(X,scenario)
evaluate('single',single)
for k,c in enumerate(cols):
    output['single_'+c] = single[:,k]
pred = fit_predict(X,scenario)
evaluate('state',pred)
evaluate('object_holdout',fit_predict(X,pd.factorize(df.object,sort=True)[0]%5))
for k,c in enumerate(cols):
    output['state_'+c]=pred[:,k]
output.to_csv(folder/'predictions.csv', index=False,float_format='%.7f')
