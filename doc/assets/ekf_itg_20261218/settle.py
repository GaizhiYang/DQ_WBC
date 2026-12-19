"""First approach vs remaining close to ONE physical grasp point.
Diagnostics on trajectories, never visible to a policy or the EKF.
The dwell test looks forward after entry and may include contact.
"""
from pathlib import Path
import sys,numpy as np,torch
from replay import load,quat_to_matrix,write_csv
from pause import concatenate,success
from gate import TRAIN
def events(a):
    rows=[]
    off=torch.from_numpy(a.grasps[np.arange(a.n)%45])
    for i in range(0,len(a.low),48):
        obs=torch.as_tensor(a.low[i:i+48])
        rot=quat_to_matrix(obs[...,3:7])
        rel=(rot.transpose(-1,-2)@(obs[...,7:10]-obs[...,:3]).unsqueeze(-1)).squeeze(-1)
        rows.append((rel[:,:,None,:]-off[None]).norm(dim=-1))
    dist=torch.cat(rows).numpy()
    t=np.arange(len(dist))[:,None]+1
    def first(mask):
        return np.where(mask.any(0),mask.argmax(0)+1,10**6)
    out={}
    for radius in (3,5):
        inside=(dist<radius*.01)&(t<=a.stop)[:,:,None]
        out['r%d_once'%radius]=first(inside.any(-1))
        running=inside.copy()
        # Interval [entry,entry+L], L ticks of 20 ms, requires L+1 points.
        for k in range(1,13):
            running[:-k]&=inside[k:]
            if k in (4,8,12):out['r%d_%dms'%(radius,k*20)]=first(running[:-k].any(-1))
    return out

def paired(p,case,seed):
    a=p/(case+'-'+str(seed)+'-12-read')
    b=p/(case+'-'+str(seed)+'-12-pause')
    d=dict(np.load(b/'effect.npz'))
    e=d['e'];t=d['clock']
    row=dict(seed=np.full(len(e),seed),case=np.full(len(e),case),e=e,s0=d['s0'],s1=d['s1'])
    for j,path in enumerate([a,b]):
        a0=load(path)
        if not (path/'settle.npz').exists():np.savez(path/'settle.npz',**events(a0))
        with np.load(path/'settle.npz') as tab:
            for k in tab.files:row[k+'_'+str(j)]=tab[k][e]-t
        row['contact_'+str(j)]=a0.contact[e]-t
        assert np.array_equal(row['r5_once_'+str(j)],d['cand5_t'+str(j)])
    print(case,seed,len(e),flush=True)
    return row
def describe(z,mask,split):
    rows=[]
    s=z['s0'][mask];alt=z['s1'][mask]
    lost=s&~alt;gain=alt&~s
    for rad in (3,5):
        for m in (0,80,160,240):
            key='r%d_'%rad+('once' if not m else '%dms'%m)
            x,y=(z[key+'_'+str(j)][mask] for j in [0,1])
            for h in (15,30,45,75,10000):
                a,b=x<=h,y<=h
                harm=a&~b
                better=~a&b
                conf=x+m//20<z['contact_0'][mask]
                rows.append(dict(seed=split,radius_cm=rad,dwell_ms=m,deadline_s=h/50 if h<10000 else 'end',
                    n=len(s),entered=int(a.sum()),entered_pause=int(b.sum()),
                    entered_and_success=int((a&s).sum()),entered_and_before_force=int((a&conf).sum()),
                    lost_entry=int(harm.sum()),gained_entry=int(better.sum()),
                    both_ok_despite_lost_entry=int((harm&s&alt).sum()),
                    lost_entry_and_lost_hold=int((harm&lost).sum()),
                    lost_entry_and_gained_hold=int((harm&gain).sum()),
                    hold_loss_given_lost_entry_if_success=(harm&lost).sum()/max((harm&s).sum(),1),
                    hold_loss_given_retained_entry_if_success=(a&b&lost).sum()/max((a&b&s).sum(),1),
                    lost_hold=int(lost.sum()),gained_hold=int(gain.sum())))
    return rows
def export_cases(z,dest):
    rows=[]
    for i in range(len(z['seed'])):
        def ms(name):
            k=z[name][i]
            return int(k*20) if k<10000 else ''
        rows.append(dict(seed=z['seed'][i],case=z['case'][i],env=z['e'][i],
             arrival_ms=ms('r5_once_0'),paused_ms=ms('r5_once_1'),
             hold=int(z['s0'][i]),paused_hold=int(z['s1'][i]),
             stay3_ms=ms('r3_160ms_0'),paused_stay3_ms=ms('r3_160ms_1')))
    write_csv(dest/'paired_cases.csv',rows)
if __name__=='__main__':
    torch.set_num_threads(2)
    p=Path(sys.argv[1]);dest=Path(sys.argv[2])
    seeds=[int(x) for x in sys.argv[3:]] or [38137,38189]
    z=concatenate([paired(p,c,s) for s in seeds for c in TRAIN])
    rows=[]
    for seed in seeds:rows+=describe(z,z['seed']==seed,seed)
    if len(seeds)>1:rows+=describe(z,z['seed']>0,'pooled')
    write_csv(dest/'settle.csv',rows)
    np.savez_compressed(p/'settle.npz',**z)
    export_cases(z,dest)
