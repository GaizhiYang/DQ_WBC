"""Test offline scoring on two frozen-policy branches. Never use post-decision features."""
from pathlib import Path
import numpy as np, pandas as pd, sys
from scipy.spatial.transform import Rotation
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import warnings
from sklearn.exceptions import ConvergenceWarning
root=Path(sys.argv[1]);out=Path(__file__).resolve().parent
alternative=sys.argv[2] if len(sys.argv)>2 else 'D'
assert alternative in ('D','R')
w,d=[dict(np.load(root/k/'trace.npz')) for k in ['W',alternative]]
a,b=[pd.read_csv(out/(k+'.csv.gz')) for k in ['W',alternative]]
assert (a.object==b.object).all()
ticks=np.arange(min(len(d['dt']),len(w['dt'])))[:,None]
n=len(ticks);j=np.arange(len(a))
active=d['offset'][:n] & (ticks<b.steps.to_numpy())
first=active.argmax(0)
valid=active.any(0) & (first<a.steps.to_numpy())
first_w=((w['mode'][:n]>0)&(w['mode'][:n]<31)).argmax(0)
valid &= (first==first_w) & (w['mode'][first,j]==d['mode'][first,j]) & (w['choice'][first,j]==d['choice'][first,j])
print('active',active.any(0).sum(),'same decision step & index',valid.sum())
# Match rollout prefix through pre-intervention observations. Verify no changed past actions.
for k in ('u','cube','base','tcp','fingers','gap','raw'):
 diff=abs(w[k][:n]-d[k][:n]).max(2)
 v=np.where(ticks<(first if k=='u' else first+1),diff,0.).max(0)
 valid&=(v<1e-5)
 print(k, valid.sum())
idx=j[valid];at=first[idx]
def mat(q):return Rotation.from_quat(q).as_matrix()
def features(tr):
 tcp=tr['tcp'][at,idx];obj=tr['cube'][at,idx];base=tr['base'][at,idx];grip=tr['fingers'][at,idx]
 R=mat(base[:,3:7]);candidate=tr['candidate'][at,idx];target=tr['target'][at,idx]
 p=(R@(tr['center'][at,idx]+np.array([.2,0,.09]))[...,None]).squeeze(2)+base[:,:3]-obj[:,:3]
 state=np.column_stack([np.eye(45)[idx%45],tcp[:,:3]-obj[:,:3],mat(tcp[:,3:])[:,:,:2].reshape(len(idx),-1),
                        obj[:,2:10],base[:,:3]-obj[:,:3],base[:,3:10],tr['gap'][at,idx],grip,
                        candidate[:,:,:2].reshape(len(idx),-1),tr['choice'][at,idx]//30])
 act=np.column_stack([p,target[:,:,:2].reshape(len(idx),-1),tr['u'][at,idx],tr['raw'][at,idx,6]])
 return state,act
s,u=features(w);v,l=features(d)
assert np.allclose(s,v,atol=2e-5)
if alternative=='D':assert np.allclose(l[:,:3]-u[:,:3],[0,0,-.01],atol=2e-5)
else:assert np.allclose(l[:,:3],u[:,:3],atol=2e-5)
# 2 branch runs from the same scene must stay in the same fold. Label = episode stable hold.
x=np.r_[np.c_[s,u],np.c_[s,l]]
y=np.r_[a.success.values[valid],b.success.values[valid]].astype(int)
m=len(idx)
g=np.tile(a.slot.values[valid],2)
y0,y1=y[:m],y[m:]
print('input width',x.shape[1],'base alternative wins losses both good both bad',y0.sum(),y1.sum(),(y1>y0).sum(),(y0>y1).sum(),(y0*y1).sum(),((1-y0)*(1-y1)).sum())
rows=a.loc[valid,['object','env_id','slot','success','near_s']].copy()
rows['alt_success']=y1;rows['alt_near_s']=b.near_s.values[valid]
for seed in [44,45,46]:
 scores=np.zeros(len(y))
 for train,test in GroupKFold(5).split(x,y,g):
  assert not set(g[train])&set(g[test])
  scale=StandardScaler().fit(x[train])
  clf=MLPClassifier(hidden_layer_sizes=(64,),alpha=.001,learning_rate_init=.001,max_iter=80,n_iter_no_change=81,random_state=seed)
  with warnings.catch_warnings():
   warnings.simplefilter('ignore',ConvergenceWarning)
   clf.fit(scale.transform(x[train]),y[train])
  scores[test]=clf.predict_proba(scale.transform(x[test]))[:,1]
 choose=scores[m:]>scores[:m]
 print('seed',seed,'auc',round(roc_auc_score(y,scores),4),'chosen alternative',choose.sum(),'wins',sum(choose&(y1>y0)),'loss',sum(choose&(y0>y1)),'held',np.where(choose,y1,y0).sum())
 rows[f'W_{seed}']=scores[:m];rows[f'{alternative}_{seed}']=scores[m:]
rows.to_csv(out/('paired_score_'+alternative+'.csv'),index=False,float_format='%.8g')
print(rows.groupby('object')[['success','alt_success']].sum().assign(delta=lambda z:z.alt_success-z.success).sort_values('delta').loc[lambda a:a.delta!=0].to_string())
# Compare the evaluator to an object-only prior on identical folds, no action features.
prior=np.zeros(len(y));names=np.tile(rows.object.values,2)
for train,test in GroupKFold(5).split(x,y,g):
 rates=pd.Series(y[train]).groupby(names[train]).mean()
 prior[test]=rates.loc[names[test]].values
print('object prior held-out AUC',roc_auc_score(y,prior))
# Same input, one comparison per discordant pair, predict logit differences directly.
import torch
from torch import nn
torch.set_num_threads(1)
for seed in (44,45,46):
 margin=np.zeros(m)
 for fold,(train,test) in enumerate(GroupKFold(5).split(s,y0,g[:m])):
  assert not set(g[train])&set(g[test])
  scaler=StandardScaler().fit(np.r_[x[train],x[train+m]])
  f=torch.tensor(scaler.transform(x),dtype=torch.float32)
  train=train[y0[train]!=y1[train]]
  torch.manual_seed(seed+fold)
  net=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,1))
  opt=torch.optim.Adam(net.parameters(),lr=.001)
  for _ in range(80):
   diff=(net(f[train+m])-net(f[train])).squeeze(1)
   obj=nn.functional.binary_cross_entropy_with_logits(diff,torch.tensor(y1[train],dtype=torch.float32))
   opt.zero_grad(); obj.backward(); opt.step()
  with torch.no_grad():
   margin[test]=(net(f[test+m])-net(f[test])).squeeze(1).numpy()
 choose=margin>0
 print('pairwise',seed,'choose',choose.sum(),'wins',sum(choose&(y1>y0)),'loss',sum(choose&(y0>y1)),'held',np.where(choose,y1,y0).sum())
 rows[f'rank_margin_{seed}']=margin
rows.to_csv(out/('paired_score_'+alternative+'.csv'),index=False,float_format='%.9g')
