"""Can relative pose history carry the teacher's clock? A transfer probe.
History fields are reconstructed only in the moving arm frame. No query T,
world-frame measurements or updated parameters needed by this small student
at inference. It is not the PPO policy. Only the transfer test uses labels.
"""
import os,sys,torch,numpy as np,argparse
from pathlib import Path
from torch import nn
from replay import load,write_csv,quat_to_matrix,candidates,to_query_frame
from window import TRAIN,pack
from physical import mag,stackh,report,sample_path,effect_path
from fuse import at
from pause import concatenate,labels
from torch.nn.functional import smooth_l1_loss,cross_entropy
# Different targets to pretrain exactly the same actor-side representation.
KEYS=['history','raw','world_disp','current_T','EKF_T','slack','actual_T','reach_by']
INITS=(92,112,132)
def arr(d,k):return d[k].float()
@torch.no_grad()
def from_log(p,case,seed,ordinary_only=False):
    path=sample_path(p,case,seed)
    a=load(path)
    d=pack(path,0)
    e=d['e'].numpy();k=d['k'].numpy()
    hist=k[:,None]+np.arange(-3,1)
    t=torch.as_tensor
    arm=t(a.relative[hist,e[:,None]])
    b=t(a.base[hist,e[:,None]])
    ee=at(quat_to_matrix(b[...,3:]).transpose(-1,-2),t(a.ee[hist,e[:,None]])-t(a.org[hist,e[:,None]]))
    v=arm[...,:3]-ee
    off=t(a.grasps[e%45])
    past=(candidates(arm,off)-ee[:,:,None]).norm(dim=-1).amin(-1)
    # Differential features can be computed directly from teacher observations.
    f=t(a.forecast[k,e])
    future=(candidates(f,off)-ee[:,-1:,None,:]).norm(dim=-1).amin(-1)
    relf=f[:,:,:3]-ee[:,-1:]
    h=d['h']
    current_d=mag(v[:,-1])
    step=(v[:,-2]-v[:,-1])
    body=torch.cat((current_d,mag(v[:,-2])-current_d,mag(v[:,0])-current_d,
                v[:,-1],step,v[:,0]-v[:,-1],ee[:,-1],ee[:,-1]-ee[:,-2],
                past[:,-1:],past[:,-1:]-past[:,-2:-1],t(a.state[k,e,38:40])),dim=-1)
    raw=torch.cat((h[:,:,None],stackh(body)),dim=-1)
    future=torch.cat((relf,mag(relf),future[:,:,None]),dim=-1)
    actor=torch.cat((raw,future),dim=-1)
    # Targets below may use information not given to the learner.
    # Use *all* pre-contact teacher states for cheap pretraining.
    with np.load(path/'diag.npz') as di:
        assert np.array_equal(di['e'],e) and np.array_equal(di['k'],k)
        t0=t(di['t0'])
    me=d['m_ekf'].cummax(dim=1).values
    actual=d['m_gt'].cummax(dim=1).values
    motion=t(a.obj[k,e,:3])
    yaw=t(a.yaw[k,e])

    obj_gt=t(a.low[np.minimum(len(a.low)-1,a.ticks[k,None]+np.array([15,30,45])-1),e[:,None],:3])
    displacement=to_query_frame(obj_gt,motion,yaw)
    mask=d['known']
    # Behaviour-based contact-free target for comparison. Use the full observed
    # trajectory and count a terminal failure before D as no entry thereafter.
    idx=a.ticks[k]
    moved=(t(a.low[:,:,:3])-t(a.low[:,:,7:10])).norm(dim=-1).numpy()
    event=(moved<.10)&(np.arange(len(moved))[:,None]+1<=a.stop[None])
    at10=np.where(event.any(0),event.argmax(0)+1,10**6)
    arrives=t(at10[e,None]<=idx[:,None]+np.array([15,30,45])[None]).float()
    # t0 teacher knows only current object. EKF_T teacher uses the present
    # world-frame EKF estimate. actual_T teacher uses future object trajectories.
    targets={'world_disp':displacement,
        'current_T':(h-t0[:,None]).clamp(-1.,1.).unsqueeze(-1),
        'EKF_T':me.clamp(-1.,1.).unsqueeze(-1),
        'slack':torch.stack((me.clamp(-1.,1.),(me>=0).float(),(me>=.15).float()),-1),
        'actual_T':actual.clamp(-1.,1.).unsqueeze(-1),
        'reach_by':arrives.unsqueeze(-1)}
    # Matched three-output clock controls. T0, two frames, motion known
    # to the simulator, direct episode outcomes, and distance / 0.8 m/s.
    def clock(m):
        x=m.cummax(1).values
        return torch.stack((x.clamp(-1.,1.),(x>=0).float(),(x>=.15).float()),-1)
    targets['static_clock']=clock(h-t0[:,None])
    for tag in ('cv','fast','priv'):
        targets[tag+'_clock']=clock(d['m_'+tag])
    from fuse import predict
    past=hist[:,0:1]+np.arange(-1,4)
    pos=t(a.obj[past,e[:,None]])
    meas=t(a.measuretime[past,e[:,None]])
    world,_=predict(pos,meas,(.3,.6,.9))
    g=to_query_frame(candidates(world,off),t(a.org[k,e]),yaw)
    rho=(g-t(a.state[k,e,:3])[:,None,None,:]).norm(dim=-1).amin(-1)
    targets['distance_clock']=clock(h-rho/.8)
    if ordinary_only:
        cv=pos[:,-1:, :].expand(-1,3,-1).clone()
        vel=(pos[:,-1,:3]-pos[:,-2,:3])/(meas[:,-1]-meas[:,-2]).float()[:,None]
        cv[:,:,:3]+=vel[:,None,:]*h[:,:,None]
        gcv=to_query_frame(candidates(cv,off),t(a.org[k,e]),yaw)
        dcv=(gcv-t(a.state[k,e,:3])[:,None,None,:]).norm(dim=-1).amin(-1)
        targets['cv_distance_clock']=clock(h-dcv/.8)
        return dict(all_x=actor,width=raw.shape[-1],targets=targets)
    paired=dict(np.load(effect_path(p,case,seed)))
    r=paired['idx']
    assert np.array_equal(paired['k'],k[r]) and np.array_equal(paired['e'],e[r])
    first=labels(a)
    for k0 in ('cand5','obj10'):
        seconds=t((first[k0][e]-idx)*.02).float().clamp(min=0.)
        targets[k0+'_clock']=clock(h-seconds[:,None])
    targets['dual']=torch.cat([targets['slack'],targets['cand5_clock']],dim=-1)
    targets['history_slack']=targets['slack']
    targets['history_EKF_T']=targets['EKF_T']
    out=dict(episode=paired['e'],obj=paired['obj'],step=paired['k'],case=np.full(len(r),case),
             cand5=paired['cand5_loss'],obj10=paired['obj10_loss'],obj15=paired['obj15_loss'])
    return dict(all_x=actor,width=raw.shape[-1],x=actor[r],paired=out,mask=mask,targets=targets)

def dataset(p,seed):
    z=[from_log(p,c,seed) for c in TRAIN]
    return dict(width=z[0]['width'],all_x=torch.cat([v['all_x'] for v in z]),
         x=torch.cat([v['x'] for v in z]),paired=concatenate([v['paired'] for v in z]),
         mask=torch.cat([v['mask'] for v in z]),
         targets={k:torch.cat([v['targets'][k] for v in z]) for k in z[0]['targets']})

def encoder(n):
    return nn.Sequential(nn.Linear(n,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU())

def teacher(train,kind,s,epochs=12):
    torch.manual_seed(s)
    data=train['all_x']
    mu=data.mean((0,1));sd=data.std((0,1)).clamp_min(.001)
    enc=encoder(data.shape[-1])
    if kind in ('history','raw','longer'):return enc,mu,sd
    mask=train['mask'] if kind in ('world_disp','actual_T') else torch.ones_like(train['mask'])
    y=train['targets'][kind][mask]
    y=(y-y.mean(0))/y.std(0).clamp_min(.001)
    x=((data[mask]-mu)/sd).clamp(-6,6)
    if kind.startswith('history'):
        x[:,train['width']:]=0
    net=nn.Sequential(enc,nn.Linear(16,y.shape[-1]))
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005)
    for ep in range(epochs):
        for i in torch.randperm(len(y)).split(2048):
            opt.zero_grad(set_to_none=True)
            loss=smooth_l1_loss(net(x[i]),y[i])
            loss.backward()
            opt.step()
    return enc,mu,sd
def tune(teacher_tuple,x,y,test,seed,width,epochs=32):
    import copy
    enc,mu,sd=teacher_tuple
    torch.manual_seed(seed+400)
    x=((x-mu)/sd).clamp(-6,6)
    test=((test-mu)/sd).clamp(-6,6)
    x[...,width:]=0;test[...,width:]=0
    x,y=x.flatten(0,1),y.flatten()
    net=nn.Sequential(copy.deepcopy(enc),nn.Linear(16,3))
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005)
    for ep in range(epochs):
        for ix in torch.randperm(len(x)).split(384):
            opt.zero_grad(set_to_none=True)
            loss=cross_entropy(net(x[ix]),y[ix]+1)
            loss.backward()
            opt.step()
    with torch.no_grad():
        return net(test).softmax(-1).numpy()

def study(p,save,test_seed=38137):
    dev=dataset(p,38101)
    test=dataset(p,test_seed)
    print('cheap teacher states',len(dev['all_x']),'paired',len(dev['x']),len(test['x']),'input',dev['width'],dev['x'].shape)
    rows=[];data={}
    for key in KEYS:
        nets=[teacher(dev,key,s) for s in INITS]
        for slots in (3,12):
            sel=dev['paired']['episode']//45<slots
            for label in ('cand5','obj10','obj15'):
                y=torch.as_tensor(dev['paired'][label][sel]).long()
                pred=[tune(net,dev['x'][sel],y,test['x'],s,dev['width'] if key=='history' else 999)
                      for net,s in zip(nets,INITS)]
                allpred=np.mean(pred,axis=0)
                data['%s_%s_%d'%(key,label,slots)]=allpred
                row=report(dict(label=label,student=key,slots=slots,fit=len(y)),test['paired'][label],allpred)
                rows.append(row)
                if label=='cand5':print(key,slots,len(y),round(row['auc'],5),round(row['brier'],5),flush=True)
    write_csv(save,rows)
    np.savez(p/('student_%d.npz'%test_seed),**data,**test['paired'])

if __name__=='__main__':
    torch.set_num_threads(2)
    ap=argparse.ArgumentParser()
    ap.add_argument('p',type=Path);ap.add_argument('save',type=Path)
    ap.add_argument('--test_seed',type=int,default=38137)
    a=ap.parse_args()
    study(a.p,a.save,a.test_seed)

