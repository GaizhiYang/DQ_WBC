"""Probability that at least one ITG opportunity by D disappears if the
available time shrinks by one high-level step. Evaluation distinguishes
the frozen-pose proxy from a real perturbation of the commands (pause.py).
"""
from pathlib import Path
import torch,os,sys,argparse
import torch.nn as nn
import numpy as np
from replay import (load,reach_model,tquery,query_frame,write_csv)
from fuse import HS,TICKS,noisy_stream,forecast,at
from gate import TRAIN,feat
NAMES=['point','fast','half','static','kin','norev','full','priv']
DELTA=.15

def features(d,kind):
    # d['m_*'] are *per-deadline* maxima over 30 candidates. The first
    # crossing by D uses the prefix maximum of these margins.
    x=feat(d,'time')
    if kind=='static': # Per-horizon, margin-only calibration
        mask=[0,23,24]
    elif kind=='kin': # Current T, history, distances but no T revisions
        mask=list(range(25))
    elif kind=='norev':
        mask=[i for i in range(28) if i not in (1,9,18,22,26)]
    elif kind=='full':
        mask=list(range(28))
    else:raise KeyError(kind)
    z=torch.zeros_like(x)
    z[...,mask]=x[...,mask]
    return z

@torch.no_grad()
def make(p,sig=0):
    a=load(p)
    key,mode,seed,per,_=p.name.split('-')
    m=reach_model(key,'cpu')
    obj=noisy_stream(a,sig,int(seed)+1829)
    def f(x):return torch.as_tensor(x)
    k,e=np.nonzero(a.ok&np.roll(a.ok,1,axis=0)&(a.ticks[:,None]<a.contact))
    assert k.min()>=5
    chunks={}
    for i in range(0,len(k),640):
        r,j=k[i:i+640],e[i:i+640]
        tr=a.ticks[r,None]+TICKS
        end=np.minimum(tr,len(a.low))-1
        s=f(a.state[r,j]);offs=f(a.grasps[j%45])
        o,y=query_frame(f(a.base[r,j,:3]),f(a.base[r,j,3:]),a.offset)
        hist=r[:,None]+np.arange(-5,1)
        times=f(a.measuretime[hist,j[:,None]])
        meas=f(obj[hist,j[:,None]])
        z,mu,v=forecast(meas,times)
        from fuse import relative
        h=s.new_tensor(HS)[None,:].expand(len(s),-1)
        d=dict(h=h,innov=relative(mu,meas[:,-1]),v=v,k=r,e=j,
               known=tr<a.contact[j,None],far=tr<a.far[j,None],
               d=np.linalg.norm(a.ee[r,j]-a.obj[r,j,:3],axis=1))
        # priv and gt are diagnostic targets, not inputs.
        z['gt']=f(a.low[end,j[:,None],:7])
        z['priv']=f(a.priv[r,j,1:4])
        for v0 in ('ekf','prev','fast','cv','gt','priv'):
            t,g=tquery(m,s,o,y,offs,z[v0])
            tmin,idx=t.min(-1)
            d['m_'+v0]=h-tmin
            if v0=='ekf':idx0=idx
            # The same candidate index for all geometry differences.
            if v0 not in ('gt','priv'):
                d['g_'+v0]=g.gather(2,idx0[:,:,None,None].expand(-1,-1,1,3)).squeeze(-2)
                d['r_'+v0]=(d['g_'+v0]-s[:,None,:3]).norm(dim=-1)
        for name,val in d.items():
            chunks.setdefault(name,[]).append(val if isinstance(val,np.ndarray) else val.cpu().numpy())
    out={name:np.concatenate(x) for name,x in chunks.items()}
    if sig==0:
        with np.load(p/'diag.npz') as vs:
            for v in ('gt','prev','ekf','cv','priv'):
                ok=out['known']
                assert np.max(np.abs((out['m_'+v]+vs[v]-out['h'])[ok]))<.00025
    print('window',p.name,sig,len(k),out['known'].sum(),flush=True)
    np.savez(p/('window%03d.npz'%round(sig*1000)),**out)

def pack(p,mm=0):
    with np.load(Path(p)/('window%03d.npz'%mm)) as a:
        d={k:torch.from_numpy(a[k]) for k in a.files}
    return d
def target(d,delta=DELTA):
    return point(d['m_gt'],delta)
def point(m,delta=DELTA):
    x=m.cummax(1).values
    return torch.stack(((x>=0).float(),(x>=delta).float()),dim=-1)
def category(p):
    return torch.stack((1.-p[:,:,0],p[:,:,0]-p[:,:,1],p[:,:,1]),dim=-1)
class Window(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.register_buffer('mu',torch.zeros(28))
        self.register_buffer('sd',torch.ones(28))
        self.net=nn.Sequential(nn.Linear(28,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
    def forward(self,x,margin,delta=DELTA):
        x=((x-self.mu)/self.sd).clamp(-6,6)
        r=self.net(x)
        centre=margin+.16*torch.tanh(r[...,0])
        scale=.001+.10*torch.nn.functional.softplus(r[...,1]-1.25)
        # CDF of earliest (grid) deadline, for immediate availability
        # and for a time budget shortened by one step at the same pose.
        scores=torch.stack((centre/scale,(centre-delta)/scale),dim=-1).sigmoid()
        return scores.cummax(1).values
def fit(p,datasets,kind,epochs=24):
    torch.manual_seed(945)
    net=Window(kind)
    x=torch.cat([features(d,kind) for d in datasets],dim=0)
    m=torch.cat([d['m_ekf'] for d in datasets])
    valid=torch.cat([d['known'] for d in datasets])
    c=torch.cat([category(target(d)) for d in datasets])
    keep=valid.any(-1)
    x,m,valid,c=[v[keep] for v in (x,m,valid,c)]
    net.mu[:]=x[valid].mean(0)
    net.sd[:]=x[valid].std(0).clamp_min(.001)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    for ep in range(epochs):
        for k in torch.randperm(len(x)).split(1536):
            pred=category(net(x[k],m[k]))
            loss=-(c[k]*torch.log(pred+1.e-5)).sum(-1)[valid[k]].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
    torch.save(net.state_dict(),p/('window_'+kind+'.pt'))
    print('fitted',kind,flush=True)

def load_models(p):
    models={}
    for kind in ('static','kin','norev','full'):
        net=Window(kind)
        net.load_state_dict(torch.load(p/('window_'+kind+'.pt'),map_location='cpu',weights_only=True))
        models[kind]=net.eval()
    return models

@torch.no_grad()
def assess(d,models,delta=DELTA):
    est={k:net(features(d,k),d['m_ekf'],delta) for k,net in models.items()}
    est.update(point=point(d['m_ekf'],delta),fast=point(d['m_fast'],delta),
               priv=point(d['m_priv'],delta),half=point((d['m_ekf']+d['m_fast'])*.5,delta))
    for k,pr in est.items():
        assert (pr[:,1:,:]>=pr[:,:-1,:]).all() and (pr[:,:,0]>=pr[:,:,1]).all()
    return {k:category(v) for k,v in est.items()}

def prepare(p,cases):
    for sig in [0,5]:
        for path in cases:
            if (path/'pass').exists() and not (path/('window%03d.npz'%sig)).is_file():
                make(path,sig/1000.)

def train(p):
    ds=[pack(p/(name+'-38101-12-read'),mm) for name in TRAIN for mm in (0,5)]
    for kind in ('static','kin','norev','full'):fit(p,ds,kind)

def measure(p,cases,save,sigs=(0,5)):
    models=load_models(p); rows=[]
    for path in cases:
        for mm in sigs:
            d=pack(path,mm)
            gt=category(target(d))
            out=assess(d,models)
            for group,mask in [('all',d['known']),('far',d['far']),('complete',d['known'].all(1,keepdim=True).expand(-1,3))]:
                for name in NAMES:
                    g=gt[mask];r=out[name][mask]
                    bad=((r-g)**2).sum(-1)
                    rows.append(dict(run=path.name,mm=mm,group=group,name=name,n=len(bad),rate=g[:,1].mean().item(),
                         brier3=bad.mean().item(),brier=((r[:,1]-g[:,1])**2).mean().item(),
                         err=(r.argmax(1)!=g.argmax(1)).float().mean().item(),
                         lost_pred=r[:,1].mean().item()))
    for group in ('all','far','complete'):
        for key in ('brier3','brier','err'):
            vals=[]
            for name in NAMES:
                z=[v for v in rows if v['group']==group and v['name']==name]
                vals.append(round(sum(v[key]*v['n'] for v in z)/sum(v['n'] for v in z),5))
            print(group,key,vals)
    print('names',NAMES)
    if save:write_csv(save,rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('p',type=Path)
    ap.add_argument('--make',type=Path,nargs='+')
    ap.add_argument('--train',action='store_true')
    ap.add_argument('--measure',type=Path,nargs='+')
    ap.add_argument('--save',type=Path)
    a=ap.parse_args()
    torch.set_num_threads(3)
    if a.make:prepare(a.p,a.make)
    if a.train:train(a.p)
    if a.measure:measure(a.p,a.measure,a.save)

