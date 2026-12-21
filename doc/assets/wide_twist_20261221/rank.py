"""Five-fold ranking pilot. Match the same split and training recipe as screen.py."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

torch.set_num_threads(1)
root = Path(os.environ.get("OUT", Path(__file__).resolve().parent))
data = pd.read_csv(root/"pairs.csv")
tags = ["0","-15","15"]
valid = data[[k + "_paired" for k in tags]].all(axis=1)
d = data[valid]
context = np.load(root/"features.npz")["x"][valid]
g = np.load(root/"geometry.npz")["x"][valid]
y = d[[k+"_success" for k in tags]].to_numpy(dtype=np.float32)
cost = d[[k+"_cost" for k in tags]].to_numpy()
out = d[["env_id","slot","object"]].copy()
print("matched",len(d),"baseline",y[:,0].sum(),"mean cost",cost[:,0].mean())
for fields in ["angle","geometry"]:
    local = g[:,:,:2] if fields=="angle" else g
    x = np.concatenate([np.repeat(context[:,None],3,axis=1),local],axis=-1)
    for split in ["scenario","object"]:
        groups = (d.slot.to_numpy() if split=="scenario" else pd.factorize(d.object, sort=True)[0])%5
        wins = []
        for seed in range(44,49):
            scores = np.zeros_like(y)
            for fold in range(5):
                test = groups == fold
                train = ~test
                xn = (x-x[train].mean((0,1)))/x[train].std((0,1)).clip(min=1e-4)
                torch.manual_seed(seed+fold)
                net = nn.Sequential(nn.Linear(x.shape[-1],64),nn.ELU(),nn.Linear(64,32),nn.ELU(),nn.Linear(32,1))
                opt = torch.optim.AdamW(net.parameters(),lr=1e-3)
                use = train & (y.min(1)<y.max(1))
                obs = torch.from_numpy(xn[use])
                label = torch.from_numpy(y[use])
                mask = label[:,:,None]>label[:,None,:]
                for _ in range(60):
                    score = net(obs).squeeze(-1)
                    L = nn.functional.softplus((score[:,None,:]-score[:,:,None])[mask]).mean()
                    opt.zero_grad()
                    L.backward()
                    opt.step()
                with torch.no_grad():
                    scores[test] = net(torch.from_numpy(xn[test])).squeeze(-1).numpy()
            pick = scores.argmax(1)
            rows = np.arange(len(y))
            win = y[rows,pick]
            wins.append(int(win.sum()))
            out[f"{fields}_{split}_s{seed}"] = np.array([0,-15,15])[pick]
            if seed==44:
                print(fields,split,seed,"picks",np.bincount(pick,minlength=3),"gained/lost",
                      (win>y[:,0]).sum(),(win<y[:,0]).sum(),"mean cost",cost[rows,pick].mean())
        print(fields,split,"success",wins,"mean",np.mean(wins))
out.to_csv(root/"ranked.csv",index=False)
