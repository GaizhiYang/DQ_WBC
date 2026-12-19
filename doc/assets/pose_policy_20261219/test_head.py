"""Finite synthetic states and real object-local grasp banks. Does not simulate or train a robot."""
from grasp_policy import GraspActionHead,canonical
import torch
import numpy as np
from pathlib import Path
from modules.esra import spatiotemporal_candidates,rpy_to_matrix

torch.set_num_threads(1)
torch.manual_seed(44)
D=Path(__file__).resolve().parent
B,C=32,30
bank=np.load(D.parents[2]/'DQ_high-level/data/asset/d1_shapes/inputs_v1.npz')
with __import__('gzip').open(D/'paired.csv.gz','rt') as f:
    names=list(dict.fromkeys(r['object'] for r in __import__('csv').DictReader(f)))
assert len(names)==26
G=torch.tensor(np.stack([bank['grasp/'+names[i%26]] for i in range(B)]),dtype=torch.float32)
assert G.shape==(B,C,4,4)
corr=torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
ctx=torch.randn(B,128)
obj=torch.rand(B,3)*.2
Q=rpy_to_matrix(torch.randn(B,3))
h=torch.tensor([.3,.6,.9]).view(1,-1,1)
future=obj[:,None]+h*torch.tensor([0.,.4,0.])
future_Q=Q[:,None].expand(-1,3,-1,-1)
p0=obj[:,None]+(Q[:,None]@G[:,:,:3,3:4]).squeeze(-1)
R0=Q[:,None]@G[:,:,:3,:3]@corr
p,R=spatiotemporal_candidates(obj,Q,future,future_Q,p0,R0)
tcp=torch.randn(B,3)*.05+obj
tcp_R=rpy_to_matrix(torch.randn(B,3))
cmd=tcp+torch.randn(B,3)*.01
cmd_R=rpy_to_matrix(torch.randn(B,3)*.03)@tcp_R
valid=torch.ones(B,dtype=torch.bool)
valid[0]=False
ok=torch.ones(B,C,dtype=torch.bool)
ok[1]=False
net=GraspActionHead()
def run(t=p,r=R,mask=ok):
    return net(ctx,t,r,tcp,tcp_R,cmd,cmd_R,valid,mask)
o=run()
assert o['means'].shape==(B,31,9)
assert o['alpha'][0,1:].abs().max()==0
bad=p.clone();bad[0,1:]=float('nan')
torch.testing.assert_close(run(bad)['means'],o['means'])
a,lp,info=net.act(o)
assert lp.shape==(B,1) and info['component'][1]==C
torch.testing.assert_close(net.distribution(o).log_prob(a)[:,None],lp)
a2,lp2,_=net.act(o,a)
assert torch.equal(a,a2)
torch.testing.assert_close((lp2-lp.detach()).exp(),torch.ones_like(lp))
m,_,info=net.act(o,deterministic=True)
assert torch.equal(m,o['means'][torch.arange(B),info['component']])
# Equivalent labels on an arbitrary subset of the candidate tracks.
flip=torch.tensor([-1.,-1.,1.])
swapped=R.clone()
swapped[:,:,::2]*=flip
e=run(p,swapped)
for k in ['means','alpha','logits','gain']:
    torch.testing.assert_close(o[k],e[k])
exact=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
assert torch.equal(canonical(exact,torch.eye(3)),canonical(exact*flip,torch.eye(3)))
perm=torch.randperm(C)
z=run(p[:,:,perm],R[:,:,perm],ok[:,perm])
torch.testing.assert_close(o['means'][:,:C][:,perm],z['means'][:,:C])
torch.testing.assert_close(net.act(z,a)[1],lp)
# Exercise the gradient path for both mixture weights and means with mock PPO advantages.
adv=torch.randn(B,1)
rho=(lp2-lp.detach()).exp()
loss=-torch.minimum(rho*adv,rho.clamp(.8,1.2)*adv).mean()
loss.backward()
for v in net.parameters():
    assert v.grad is not None and torch.isfinite(v.grad).all()
for g in [net.decode[-1].weight.grad[0],net.decode[-1].weight.grad[1],
          net.decode[-1].weight.grad[2:],net.time.weight.grad,net.log_std.grad]:
    assert g.norm()>0
print('PASS: 26 object banks, 32 x 4 x 30 poses, 31 x 9 means, %d trainable parameters'%sum(v.numel() for v in net.parameters()))
print('PASS: mixed log density, replay ratio, no future, fallback, permutation, jaw exchange, PPO gradients')

