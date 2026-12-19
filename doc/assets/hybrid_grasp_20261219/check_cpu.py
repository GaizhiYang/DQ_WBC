"""Run CPU regression tests without Isaac Gym using the repo's test class loader."""
from pathlib import Path
import sys,math
D=Path(__file__).resolve().parent
root=D.parents[2]/'DQ_high-level'
sys.path[:0]=[str(root),str(root/'tests'),str(root.parent/'third_party/skrl')]
import torch
from test_teacher_gfm import Policy
from hybrid import hybrid_class,RolloutScaler,decode,align_jaws,E
from modules.reachability import matrix_to_6d
torch.set_num_threads(1)
torch.manual_seed(441)
layout=E.validate_esra_layout(dict(frame_width=287,object_pose=0,ee_position=6,ee_rotation=9,arm_joints=27,
    gripper=[33,1],commands=[56,2],future_poses=79,future_valid=97,horizons=[.3,.6,.9],
    grasp_positions=98,grasp_rotations=188,num_candidates=30,last_action=[278,9]))
pi=hybrid_class(Policy)(2172,9,'cpu',1024,128,None,None,None,num_future_pose_obs=19,
    critic_time_index=-209,esra_index=-220,esra_width=11,static_feature_size=1024,
    actor_history_frames=4,critic_history_frames=4,action_scaling='normalized',
    esra=dict(enabled=True,layout=layout,privilegedActor=False,privilegedCritic=True))
sc=RolloutScaler(2172,pi.stacked_geometry_channels(),device='cpu')
pi.attach_state_scaler(sc)
B=10
x=torch.randn(B,2172)*.05
frame=x[:,-287:]
frame[:,97]=1.
frame[1:3,97]=0.
for start in [9,61]:
    frame[:,start:start+6]=matrix_to_6d(E.rpy_to_matrix(torch.randn(B,3)*.2))
frame[:,98:188]=torch.randn(B,90)*.1
frame[:,188:278]=torch.randn(B,90)
pi.mode=torch.tensor([0,0,7,7,31,31,3,9,10,30])
a,lp,o=pi.act({'states':sc(x)})
assert a.shape==(B,9) and lp.shape==(B,1) and o['packed'].shape==(B,12)
assert o['prob'][1,30:].sum()==0 and o['prob'][2,6]==1.
assert (o['prob'][3]>0).sum()==4 and (o['prob'][3].view(4,30)[:,6]>0).all()
assert o['log_d'][2:3].abs().sum()==0 and (o['log_d'][4:6]==0).all()
assert (o['packed'][4:6,8]==0).all()
assert abs(float((lp[:,0]-o['log_d']-o['log_c']).abs().max()))<1.e-5
pi.clear()
shuf=torch.randperm(B)
rng=torch.random.get_rng_state()
a2,lp2,o2=pi.act({'states':sc(x[shuf]),'taken_actions':o['packed'][shuf]})
assert torch.equal(rng,torch.random.get_rng_state()) and pi.mode is None
torch.testing.assert_close(lp2,lp[shuf])
torch.testing.assert_close(a2,a[shuf])
# No actor dependence on critic-only channels even when their magnitudes are large.
different=x.clone()
different[:,1024:].reshape(B,4,287)[:,:,67:79]=100.
a3,lp3,_=pi.act({'states':sc(different),'taken_actions':o['packed']})
torch.testing.assert_close(lp3,lp)
torch.testing.assert_close(a3,a)
# In POST, the pad slot cannot change the control or likelihood.
pad=o['packed'].clone()
pad[4:6,8]=1000.
a4,lp4,_=pi.act({'states':sc(x),'taken_actions':pad})
torch.testing.assert_close(lp4,lp)
torch.testing.assert_close(a4,a)
pi.mode=torch.ones(B,dtype=torch.long)
pi.clear(torch.arange(B)%2==0)
assert (pi.mode==torch.arange(B)%2).all()
# Exact deterministic geometry: local x translation in a grasp yawed 90 deg becomes arm y.
R=E.rpy_to_matrix(torch.tensor([[0.,0.,math.pi/2]]))
S=R*torch.tensor([-1.,-1.,1.])
I=torch.eye(3)[None]
torch.testing.assert_close(align_jaws(R,I),align_jaws(S,I))
v=torch.zeros(1,10)
v[:,0]=torch.atanh(torch.tensor(.8))
v[:,5]=torch.atanh(torch.tensor(.5))
zero=torch.zeros(1,3)
act,center,angle,pt=decode(v,zero,R,zero,R,torch.tensor([False]))
torch.testing.assert_close(center,torch.tensor([[0.,.008,0.]]))
torch.testing.assert_close(pt,torch.tensor([[0.,.008,-.04]]))
torch.testing.assert_close(angle,E.rpy_to_matrix(torch.tensor([[0.,0.,math.radians(95.)]])))
torch.testing.assert_close(act[0,:6],torch.tensor([0.,.2,-1.,0.,0.,1.]))
print("PASS: 2172 observations, 12 replay fields, 9 executed controls, free/locked/post masks, invalid forecasts")
print("PASS: shuffled replay without RNG, joint density, hidden critic labels excluded, padding ignored, reset")
print("PASS: gripper symmetry, local 8 mm / 5 deg correction, approach point, normalized command limits")
