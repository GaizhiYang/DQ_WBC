"""Small controlled comparison: fixed filters vs a causal mixture trained
for ordinary 3D error or frozen reach-time error. No policy gradients here."""
import argparse,sys,os,copy
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from replay import write_csv,reach_model
from fuse import HS
SEED=944
NAMES=['ekf','fast','cv','half','xyz','time','risk','blind','no_rev']
TRAIN=['cart-hard','cart-cart','w2-belt','w2-switch']
def stats(x):
    return x.mean(0),x.std(0).clamp_min(1.e-3)

def feat(d,kind):
    # All features measured at the decision time or earlier. All variants
    # use the same noise sources, history and IMU-independent rigid geometry.
    # Drop vertical speed only from the roughness proxies when indicated.
    h=d['h']
    vel=d['v']
    diff=vel[:,1:]-vel[:,:-1]
    def norm(x):return x.norm(dim=-1)
    def dot(x,y):return (x*y).sum(-1)
    def share(x):return x.view(-1,1).expand_as(h)
    shared=[]
    for sl in (slice(None,3),slice(3,6)):
        dv=diff[:,:,sl]
        v=vel[:,:,sl]
        shared.extend([norm(d['innov'][:,sl]),norm(v[:,-1]),norm(v.mean(dim=1)),
                       norm(dv[:,-1]),norm(dv).mean(-1),
                       norm(v[:,-1]-v[:,0]),norm(dv[:,1:]-dv[:,:-1]).mean(-1),
                       dot(dv[:,1:],dv[:,:-1]).mean(-1)])
    f=[h]+[share(x) for x in shared]
    f.extend((norm(d['g_fast']-d['g_ekf']),norm(d['g_prev']-d['g_ekf']),
              norm(d['g_cv']-d['g_ekf']),d['r_ekf'],d['r_fast']-d['r_ekf'],
              d['r_prev']-d['r_ekf']))
    bypass=kind=='blind'
    x=d['m_ekf']
    zero=torch.zeros_like(x)
    f.extend((x,x.abs(),d['m_fast']-x,d['m_prev']-x,d['m_cv']-x) if not bypass else (zero,)*5)
    if kind=='no_rev':
        for i in (1,9,18,22,26):
            f[i]=zero
    return torch.stack(f,dim=-1).clamp(-10,10)

class Net(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.register_buffer('mu',torch.zeros(28))
        self.register_buffer('sd',torch.ones(28))
        self.ff=nn.Sequential(nn.Linear(28,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
    def forward(self,x):
        return self.ff(((x-self.mu)/self.sd).clamp(-6,6)).squeeze(-1).sigmoid()

def read(path,sig):
    with np.load(Path(path)/('f%03d.npz'%sig)) as a:
        d={k:torch.from_numpy(a[k]) for k in a.files}
    return d
def batch(d,kind):
    valid=d['known']
    f=feat(d,kind)[valid]
    pos=torch.stack((d['g_ekf'],d['g_fast'],d['g_gt']),dim=-1)[valid]
    mar=torch.stack((d['m_ekf'],d['m_fast'],d['m_gt']),dim=-1)[valid]
    return [f,pos,mar]
def fit(batches,kind,epochs=20):
    torch.manual_seed(SEED)
    net=Net(kind)
    f,pos,mar=[torch.cat(x,dim=0) for x in zip(*batches)]
    net.mu[:],net.sd[:]=stats(f)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    for ep in range(epochs):
        for rows in torch.randperm(len(f)).split(2048):
            a=net(f[rows])
            p,q,t=pos[rows].unbind(-1)
            u,v,y=mar[rows].unbind(-1)
            goal=p+a[:,None]*(q-p)
            loss_p=(((goal-t)*30)**2).sum(-1).mean()
            r=u+a*(v-u)
            loss_t=(((r-y)*25)**2).mean()
            # Soft sign: errors right across the feasibility boundary matter most.
            loss_b=nn.functional.binary_cross_entropy_with_logits(r/.04,(y>=0).float())
            if kind=='xyz':loss=loss_p
            elif kind=='risk':loss=loss_b+.02*loss_t
            else:loss=loss_t
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
    return net.eval()
def restore(p,key,device='cpu'):
    model=Net(key)
    model.load_state_dict(torch.load(Path(p)/('gate_'+key+'.pt'),map_location='cpu',weights_only=True))
    return model.to(device).eval()
def train(p,cases=TRAIN):
    data=[read(Path(p)/(case+'-38101-12-read'),sig) for case in cases for sig in [0,5]]
    for kind in NAMES[4:]:
        print('Fit',kind,flush=True)
        model=fit([batch(d,kind) for d in data],kind)
        torch.save(model.state_dict(),Path(p)/('gate_'+kind+'.pt'))
@torch.no_grad()
def evalset(d,m,models,keep):
    gt=d['m_gt'];gp=d['g_gt'];valid=d['known']&keep
    out={}
    for name in NAMES:
        if name=='cv':g=d['g_cv'];x=d['m_cv'];a=torch.zeros_like(x)
        else:
            if name in models:a=models[name](feat(d,name))
            else:a=torch.full_like(gt,{'ekf':0.,'fast':1.,'half':.5}[name])
            g=d['g_ekf']+a.unsqueeze(-1)*(d['g_fast']-d['g_ekf'])
            x=d['h']-m(d['s'],g)
        trouble=((x>=0)!=(gt>=0))&valid
        out[name]=dict(wrong=trouble,margin=x,goal=g,alpha=a)
    return out
@torch.no_grad()
def results(p,paths,save=None,sigs=(0,5)):
    p=Path(p)
    models={k:restore(p,k) for k in NAMES[4:]}
    rows=[];pool={}
    for path in paths:
        key,mode,seed,per,_=path.name.split('-')
        m=reach_model(key,'cpu')
        for sig in sigs:
            d=read(path,sig)
            o=evalset(d,m,models,torch.ones_like(d['known']))
            gt=d['m_gt'];gp=d['g_gt']
            mask=d['known']
            for group,valid in [('all',mask),('far',d['far']),('near',mask&(d['m_prev'].abs()<=.1))]:
                for name,a in o.items():
                    x=a['margin']
                    def avg(y):return y[valid].double().mean().item()
                    data=dict(case=key+'-'+mode,seed=seed,sig=sig,group=group,name=name,n=valid.sum().item(),
                        errors=a['wrong'][valid].sum().item(),bad_yes=((x>=0)&(gt<0)&valid).sum().item(),
                        bad_no=((x<0)&(gt>=0)&valid).sum().item(),
                        mae_xyz_mm=avg((a['goal']-gp).norm(dim=-1))*1000,
                        mae_ms=avg((x-gt).abs())*1000, wrong_pct=avg(a['wrong'])*100,alpha=avg(a['alpha']))
                    rows.append(data)
            vals=[round(100*o[name]['wrong'][mask].double().mean().item(),2) for name in NAMES]
            print(path.name,sig,vals,flush=True)
            pool[(path.name,sig)]=[o[name]['wrong'].sum().item() for name in NAMES]+[mask.sum().item()]
    counts=np.array(list(pool.values())).sum(0)
    print(NAMES,counts,np.round(counts[:-1]/counts[-1]*100,3))
    if save:write_csv(save,rows)
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('p',type=Path)
    parser.add_argument('--fit',action='store_true')
    parser.add_argument('--cases',nargs='+',default=TRAIN)
    parser.add_argument('--test',type=Path,nargs='+')
    parser.add_argument('--save',type=Path)
    parser.add_argument('--sig',nargs='+',type=int,default=[0,5])
    a=parser.parse_args()
    torch.set_num_threads(2)
    if a.fit:train(a.p,a.cases)
    if a.test:results(a.p,a.test,a.save,a.sig)

