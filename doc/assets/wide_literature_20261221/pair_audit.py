"""Pair audit and fixed, offline 5-fold tests. Run from repository root with isaac python."""
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from torch import nn
torch.set_num_threads(1)
base=Path("doc/assets/wide_twist_20261221")
d=pd.read_csv(base/'pairs.csv').merge(pd.read_csv(base/'heldout.csv')).merge(pd.read_csv(base/'ranked.csv'))
a=[0,-15,15]
def mat(tag):
    return d[[str(k)+'_'+tag for k in a]].to_numpy().astype(np.float32)
y,c,n,pr=map(mat,['success','cost','near_steps','pre_cost'])
print('scene count',len(d),'baseline', y[:,0].sum(), c[:,0].mean(), n[:,0].mean())
print('number of successful offsets, 0/1/2/3',np.bincount(y.sum(1).astype(int)))
print('costs for matched triples that all succeed (0,-15,+15)',c[y.sum(1)==3].mean(0))
print('informative scenes in training folds',[int(((y.min(1)<y.max(1))&(d.slot%5!=i)).sum()) for i in range(5)])
B=np.random.default_rng(44).integers(0,45,(30000,45))
counts=d.groupby('object').size().to_numpy()
def ci(m):
    obj=pd.Series(m).groupby(d.object).sum().to_numpy()
    return np.round(np.quantile(obj[B].sum(1)/counts[B].sum(1)*100,[.025,.975]),3)
for col in ['scenario_outcome','scenario_pair','object_outcome','object_pair','geometry_scenario','geometry_object','angle_scenario']:
    pick=d.filter(regex='^'+col).to_numpy()
    pick=(pick[:,:,None]==np.array(a)).argmax(-1)
    def val(z):
        return z.astype(float)[np.arange(len(d))[:,None],pick].mean(1)
    m=val(y)
    v=m-y[:,0]
    print(col,'win',m.sum(),'paired diff pp',round(100*v.mean(),3),'object bootstrap range',ci(v),'cost',round(val(c).mean(),5))

x=np.load(base/"features.npz")["x"][d.env_id]
g=np.load(base/"geometry.npz")["x"][d.env_id]
x=np.concatenate([np.repeat(x[:,None],3,axis=1),g],axis=2)
groups=d.slot.to_numpy()%5
for kind in ['linear utility','contrastive ties','cost only']:
    vals=[]
    for seed in range(44,49):
        scores=np.zeros_like(y)
        for fold in range(5):
            test=groups==fold
            train=~test
            xn=(x-x[train].mean((0,1)))/x[train].std((0,1)).clip(min=1e-4)
            torch.manual_seed(seed+fold)
            net=nn.Sequential(nn.Linear(x.shape[-1],64),nn.ELU(),nn.Linear(64,32),nn.ELU(),nn.Linear(32,1))
            opt=torch.optim.AdamW(net.parameters(),lr=1e-3)
            obs=torch.from_numpy(xn[train])
            u=50*y-c if kind!='cost only' else -c
            u=torch.from_numpy(u[train])
            pairs=u[:,:,None]-u[:,None,:]
            for _ in range(60):
                s=net(obs).squeeze(-1)
                if kind=='contrastive ties':
                    weights=pairs.clamp(min=0,max=1)
                    L=(nn.functional.softplus(s[:,None,:]-s[:,:,None])*weights).sum()/weights.sum()
                else:
                    L=nn.functional.mse_loss(s-s.mean(1,keepdim=True),u-u.mean(1,keepdim=True))
                opt.zero_grad()
                L.backward()
                opt.step()
            with torch.no_grad():
                scores[test]=net(torch.from_numpy(xn[test])).squeeze(-1).numpy()
        sel=scores.argmax(1)
        vals.append([y[np.arange(len(d)),sel].sum(),c[np.arange(len(d)),sel].mean(),n[np.arange(len(d)),sel].mean(),*np.bincount(sel,minlength=3)])
    print(kind,'win, mean cost, mean near steps, picks [0,-15,15]',np.round(vals,3),np.round(np.mean(vals,axis=0),3))
