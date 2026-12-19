"""D1/Piper compact ESRA prototype. Env action=9. Buffer row=[mode,k,u(10)].
Import after setting PYTHONPATH to DQ_high-level and the repository's third_party/skrl.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Categorical, Normal
from modules import esra as E
from utils.esra_ppo import ESRAPPO, ESRAStateScaler
from utils.d1_piper_ik import rotation_vector
from utils.d1_piper_orientation import integrate_rotation_vector
from modules.reachability import quat_to_matrix

FREE, POST, N, PACK = 0, 31, 30, 12

def bounded(x,limit):
    """Radial squash: bound the whole vector, not each coordinate."""
    r=x.norm(dim=-1,keepdim=True)
    return x*(limit*torch.tanh(r)/r.clamp_min(1.e-8))

def align_jaws(R,cmd):
    """Same physical grasp for R and R @ diag(-1,-1,1), including at ties."""
    dot=(R[...,:2]*cmd[...,:2]).sum((-2,-1))
    y=R[...,1]
    tie=y.gather(-1,y.abs().argmax(-1,keepdim=True)).squeeze(-1)
    flip=torch.where(dot.abs()<1.e-6,tie,dot)<0.
    return torch.where(flip[...,None,None],R*R.new_tensor([-1.,-1.,1.]),R)

def decode(u,p,R,cmd_p,cmd_R,post):
    """Map one sampled intent to a normalized 9-D action. All matrices are in arm frame A."""
    dp=bounded(u[:,:3],.01)
    dw=bounded(u[:,3:6],math.radians(10))
    eyeq=u.new_tensor([0.,0.,0.,1.]).expand(len(u),4)
    local=quat_to_matrix(integrate_rotation_vector(eyeq,dw))
    target_R=R@local
    center=p+(R@dp[...,None]).squeeze(-1)
    stand=.08*torch.sigmoid(u[:,6:7])
    target_p=center-stand*target_R[:,:,2]
    def toward(e,per_step):
        return e/torch.maximum(e.abs().amax(-1,keepdim=True),e.new_tensor(per_step))
    position=toward(target_p-cmd_p,.02)
    turn=toward(rotation_vector(target_R@cmd_R.transpose(-1,-2)),.06)
    arm=torch.where(post[:,None],u[:,:6].tanh(),torch.cat((position,turn),1))
    return torch.cat((arm,u[:,7:].tanh()),1),center,target_R,target_p

class RolloutScaler(ESRAStateScaler):
    """Keep the state transform fixed during collection AND all PPO epochs."""
    def _compute(self,x,train=False,inverse=False):
        return super()._compute(x,train=False,inverse=inverse)
    @torch.no_grad()
    def observe_rollout(self,raw):
        for part in raw.unbind(0):
            super()._compute(part,train=True)

def hybrid_class(Base):
    class HybridPolicy(Base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            assert self.num_actions==9 and self.esra_enabled and self.static_feature_size==1024
            assert self.frame_observations==287 and self.actor_frame_dim==95
            assert self.action_scaling=='normalized' and self.transform_func is None
            assert self.esra_layout['num_candidates']==N and self.esra_selector.num_horizons==4
            self.command_start=sum(self.esra_layout['commands'])
            self.esra_geometry_channels=sorted(set(self.esra_geometry_channels).union(
                range(self.command_start,self.command_start+9),[self.esra_layout['last_action'][0]+6]))
            # Original net[:-1] = 540 -> 512 -> 256 -> 128; original last layer for post-close.
            self.correction=nn.Linear(128,10).to(self.device)
            with torch.no_grad():
                self.correction.weight.mul_(.01)
                self.correction.bias.zero_()
            self.pre_log_std=nn.Parameter(torch.full((10,),math.log(.5),device=self.device))
            self.mode=None
        def clear(self,done=None):
            if done is None:
                self.mode=None
            elif self.mode is not None:
                self.mode.masked_fill_(done.flatten().bool(),FREE)

        def encode(self,states):
            width=self.frame_observations
            actor=states[:,-self.actor_history_frames*width:].reshape(-1,width)
            body=actor[:,:-self.notrain_obs_num-self.num_actions]
            for start,n in self.critic_only_blocks:
                body=torch.cat((body[:,:start],body[:,start+n:]),-1)
            hist=torch.cat((body,actor[:,-9:]),-1).reshape(len(states),-1)
            feat=self.feature_encoder(states[:,:self.static_feature_size])
            current=states[:,-width:]
            raw=self._esra_scaler.unnormalize(current,states.size(-1)-width)
            L=self.esra_layout
            def col(name,n):
                return raw[:,L[name]:L[name]+n]
            obj=col('object_pose',6)
            future=col('future_poses',18).reshape(-1,3,6)
            valid=raw[:,L['future_valid']]>.5
            tcp=col('ee_position',3)
            tcpR=E.rotation6d_to_matrix(col('ee_rotation',6))
            begin=self.command_start
            cmd=raw[:,begin:begin+3]
            cmdR=E.rotation6d_to_matrix(raw[:,begin+3:begin+9])
            p0=col('grasp_positions',90).reshape(-1,N,3)
            R0=E.rpy_to_matrix(col('grasp_rotations',90).reshape(-1,N,3))
            Q=E.rpy_to_matrix(obj[:,3:])
            future=torch.where(valid[:,None,None],future,obj[:,None])
            p,R=E.spatiotemporal_candidates(obj[:,:3],Q,future[:,:,:3],
                                          E.rpy_to_matrix(future[:,:,3:]),p0,R0)
            R=align_jaws(R,cmdR[:,None,None])
            s=self.esra_selector
            X=E.token_features(p,R,s.horizons,tcp,tcpR,valid,s.velocity_floor,s.max_horizon)
            extra=current.index_select(-1,self.esra_query_channels)
            q=s.query_mlp(torch.cat((feat,obj[:,:3],E.matrix_to_6d(Q),tcp,E.matrix_to_6d(tcpR),extra),-1))
            keys=s.token_mlp(X)+s.horizon_embedding[None,:,None,:]
            logits=s.score_out(F.elu(s.score_key(keys)+s.score_query(q)[:,None,None])).squeeze(-1)
            logits=logits/s.temperature()
            allowed=(s.horizons[None,:,None]==0)|valid[:,None,None]
            logits=logits.masked_fill(~allowed,-torch.inf)
            near=(tcp-obj[:,:3]).norm(dim=-1)<.20
            return (torch.cat((hist,feat),-1),keys,logits,p,R,cmd,cmdR,near)

        def act(self,inputs,role='policy'):
            states=inputs['states']
            saved=inputs.get('taken_actions')
            ctx,keys,logits,p,R,cmd,cmdR,near=self.encode(states)
            B=len(states)
            idx=torch.arange(B,device=states.device)
            if saved is None:
                if self.mode is None:
                    self.mode=torch.zeros(B,dtype=torch.long,device=states.device)
                mode=self.mode.clone()
            else:
                assert saved.shape==(B,PACK)
                mode=saved[:,0].long()
            post=mode==POST
            locked=(mode>FREE)&~post
            c=torch.arange(N,device=states.device)
            mask=(~locked[:,None])|(c[None]==mode[:,None]-1)
            scores=logits.masked_fill(~mask[:,None,:],-torch.inf).flatten(1)
            # A point mass at zero is a padding convention after closure.
            scores=torch.where(post[:,None],
                scores.new_zeros((1,4*N)).masked_fill(torch.arange(4*N,device=states.device)[None]!=0,-torch.inf),scores)
            choice=Categorical(logits=scores)
            if saved is not None:
                k=saved[:,1].long()
            else:
                k=scores.argmax(1) if self.deterministic else choice.sample()
            i=k%N
            h=k//N
            token=keys[idx,h,i]
            s=self.esra_selector
            # The lift head gets a mask-aware pooled readout, not a fictitious selected token.
            weights=logits.flatten(1).softmax(-1).view(B,4,N)
            pooled=(weights[...,None]*s.value_mlp(keys)).sum((1,2))
            selected=s.readout(s.value_mlp(token))
            z=torch.where(post[:,None],s.readout(pooled),selected)
            hidden=self.net[:-1](torch.cat((ctx,z),-1))
            def insert_slot(m):
                return torch.cat([m[...,:6],torch.zeros_like(m[...,6:7]),m[...,6:]],-1)
            mu=torch.where(post[:,None],insert_slot(self.net[-1](hidden)),self.correction(hidden))
            ls=torch.where(post[:,None],insert_slot(self.log_std_parameter),self.pre_log_std).clamp(-20.,0.)
            pdf=Normal(mu,ls.exp())
            active=(~post[:,None])|(torch.arange(10,device=states.device)[None]!=6)
            if saved is not None:
                u=saved[:,2:]
            else:
                u=(mu if self.deterministic else pdf.sample()).masked_fill(~active,0.)
            log_d=choice.log_prob(k)
            log_c=pdf.log_prob(u).masked_fill(~active,0.).sum(-1)
            logp=(log_d+log_c)[:,None]
            pack=torch.cat([mode[:,None].float(),k[:,None].float(),u],dim=-1)
            info=dict(packed=pack.detach(),log_d=log_d,log_c=log_c,prob=choice.probs,
                      mu=mu,mode=mode,pre_log_std=self.pre_log_std)
            with torch.no_grad():
                a,center,goalR,pre=decode(u,p[idx,h,i],R[idx,h,i],cmd,cmdR,post)
                info.update(center=center,goal_R=goalR,pre=pre)
                if self.deterministic:
                    info["mean_actions"]=a
                if saved is None:
                    # Near: retain this grasp on the NEXT step. Never retrospectively change a mask.
                    next_m=torch.where((mode==FREE)&near,i+1,mode)
                    next_m=torch.where(near&(a[:,6]<0),POST,next_m)
                    next_m=torch.where(post&(a[:,6]>=0),FREE,next_m)
                    self.mode=next_m
            return a,logp,info
    return HybridPolicy

class HybridPPO(ESRAPPO):
    """ESRAPPO's update is reused. Only the agent buffer (not the env or models) uses PACK."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        assert not self.esra_supervision and not self._entropy_loss_scale and not self._random_timesteps
        assert isinstance(self._state_preprocessor,RolloutScaler)
        self.pending=None

    def act(self,states,timestep,timesteps):
        a,logp,o=super().act(states,timestep,timesteps)
        self.pending=o['packed']
        return a,logp,o

    def record_transition(self,states,actions,rewards,next_states,terminated,truncated,infos,timestep,timesteps):
        assert self.pending is not None and actions.shape[-1]==9
        super().record_transition(states,self.pending,rewards,next_states,terminated,truncated,infos,timestep,timesteps)
        self.pending=None
        self.policy.clear(terminated|truncated)

    def _esra_objective(self,outputs,raw_states,lam):
        # The old tau*/candidate auxiliary objective is deliberately disabled.
        return None,{'discrete logp':outputs['log_d'].detach().mean(),
                     'continuous logp':outputs['log_c'].detach().mean()}

    def _update(self,timestep,timesteps):
        super()._update(timestep,timesteps)
        self._state_preprocessor.observe_rollout(self.memory.get_tensor_by_name('states'))

