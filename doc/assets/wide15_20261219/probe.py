"""Read-only replay of a frozen Wide policy. Run at repository root with sweep.py args."""
import os,sys,runpy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()/'DQ_high-level'))
import train_multistate_DQ_teacher as tt
from modules import hybrid_grasp as hg
import torch
from utils.d1_piper_ik import rotation_vector

output=Path(sys.argv[sys.argv.index('--output_dir')+1]).resolve()
sweep=Path(__file__).resolve().parents[1]/'shapes26_hard_20261219/sweep.py'
decoder,act=hg.decode_grasp,hg.HybridGraspMixin.act
case=os.getenv('CASE','full')
if case=='current':
    # Same as the 'current' ablation before close. Reuse the trained weights.
    choose=hg.HybridGraspMixin._select
    def now(self,tokens,query,valid,mode,saved_choice):
        return choose(self,tokens,query,valid & (mode==self.post_mode),mode,saved_choice)
    hg.HybridGraspMixin._select=now
if case=='demo':
    import eval_level03_multi as ev
    build=ev.build_trainer
    def plus_poses(run,args,num_envs):
        trainer=build(run,args,num_envs)
        env=trainer.env._env
        g=env.T_grasp_in_obj.clone()
        names=list(run['objects'])
        with np.load(sweep.parents[1]/'shapes26_joint_20261219/poses_tcp.npz') as bank:
            for name in bank.files:
                i=names.index(name)
                demo=torch.as_tensor(bank[name],device=g.device,dtype=g.dtype).clone()
                assert len(demo)==8
                demo[:,:3,:3]=demo[:,:3,:3] @ env.Rz_rot.T
                g[i::len(names),22:30]=demo
        env.T_grasp_in_obj=g
        return trainer
    ev.build_trainer=plus_poses
values=[]
def decode(x,p,R,cmd,rc,post,settings,lim):
    if case!='full':
        settings=dict(settings)
        if case=='no_rot':settings['rotationLimitDeg']=0.
        if case=='no_pos':settings['positionLimit']=0.
        if case=='zero_gap':settings['approachLimit']=0.
    a,c,r,w=decoder(x,p,R,cmd,rc,post,settings,lim)
    def norm(y):return y.norm(dim=1)
    def angle(y,z):return norm(rotation_vector(y@z.transpose(1,2)))*180/torch.pi
    def yaw_gap(y,z):return ((y[:,:,1]*z[:,:,1]).sum(1).abs().clamp(0,1).acos()*180/torch.pi)
    values.append(dict(dp=norm(c-p)*1000,dr=angle(r,R),gap=norm(w-c)*1000,
                 pre_rot=angle(R,rc),cmd_rot=angle(r,rc),cmd_pos=norm(w-cmd)*1000,
                 jaw_gap=yaw_gap(r,rc),jaw_change=yaw_gap(R,r),
                 toward=(c-p)[:,2]*1000))
    return a,c,r,w
def hook(self,inputs,role='policy'):
    if case=='no_lock': self.hybrid_settings['lockDistance']=0.
    a,b,d=act(self,inputs,role)
    values[-1].update(h=d['horizon'],ix=d['choice']%self.grasp_count,mode=d['mode'],
                      prob=d['probabilities'].amax(1),grip=a[:,6])
    return a,b,d
hg.decode_grasp=decode
hg.HybridGraspMixin.act=hook
runpy.run_path(str(sweep),run_name='__main__')
np.savez(output/'decisions.npz',**{k:torch.stack([d[k] for d in values]).cpu().numpy() for k in values[0]})

