"""Run from any directory. Checks normalized NumPy and Torch results on held-out successes."""
from joint_pose import advance,best_pose
import torch
import numpy as np
import csv,gzip
from pathlib import Path
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
torch.set_num_threads(1)
def replay():
    g=np.load(D/'poses_tcp.npz')
    a=[]
    for filename,split in [('snapshots','offset'),('natural','random')]:
        with gzip.open(D/(filename+'.csv.gz'),'rt') as f:
            a.extend(r for r in csv.DictReader(f) if r['run']==split)
    indices={(r['run'],r['env_id'],r['lag']):r for r in a}
    with (D/'selected.csv').open() as f:
        rows=list(csv.DictReader(f))
    chosen=[indices[r['run'],r['env_id'],r['lag']] for r in rows]
    p=torch.tensor([[float(r[f'p{k}']) for k in range(3)] for r in chosen],dtype=torch.float64)
    R=torch.tensor([[float(r[f'r{k}']) for k in range(9)] for r in chosen],dtype=p.dtype).reshape(-1,3,3)
    bank=torch.tensor(np.stack([g[r['object']] for r in rows]),dtype=p.dtype)
    valid=torch.ones(bank.shape[:2],dtype=torch.bool)
    op=torch.zeros_like(p)
    I=torch.eye(3,dtype=p.dtype).expand_as(R)
    a,j,goal,T=best_pose(p,R,op,I,bank,valid)
    assert list(j.numpy())==[int(r['dual']) for r in rows]
    # A common rotation and translation leave the score and selected template unchanged.
    Q=torch.tensor(Rotation.random(len(p),random_state=44).as_matrix())
    v=torch.randn_like(p)
    def rot(P): return (Q@P[...,None]).squeeze(-1)
    b,k,goal2,T2=best_pose(rot(p)+v,Q@R,v,Q,bank,valid)
    assert torch.equal(j,k) and torch.allclose(a,b)
    assert torch.allclose(goal2,rot(goal)+v) and torch.allclose(T2,Q@T)
    # Symmetric jaws, directed approach, empty mask.
    Z=torch.diag(torch.tensor([-1.,-1.,1.],dtype=p.dtype))
    X=torch.diag(torch.tensor([1.,-1.,-1.],dtype=p.dtype))
    a2,j2,_,_=best_pose(p,R@Z,op,I,bank,valid)
    assert torch.equal(j,j2) and torch.allclose(a,a2)
    single=bank[:,:1]
    pos,ori=single[:,0,:3,3],single[:,0,:3,:3]
    y=best_pose(pos,ori@Z,op,I,single,valid[:,:1])[0]
    x=best_pose(pos,ori@X,op,I,single,valid[:,:1])[0]
    assert (y>.9999).all() and (x<.1).all()
    s,i,_,_=best_pose(pos,ori,op,I,single,~valid[:,:1])
    assert (s==0).all() and (i==-1).all()
    print(len(rows),'decisions match, frame and symmetry checks passed')
    record=torch.tensor([.2,.2])
    frozen=torch.zeros(2,dtype=torch.bool)
    total=torch.zeros(2)
    for n,t in enumerate([.4,.1,.4,.7,1.]):
        value,record,frozen=advance(torch.tensor([t,t]),record,frozen,torch.tensor([n==3,False]),torch.tensor([False,n==4]))
        total+=value
    assert torch.allclose(total,torch.tensor([.2,.5]))
    print('record and stop checks passed')
if __name__=='__main__':
    replay()
