"""Early alignment in a fixed world frame. Receiver and target are the hand and
one rigidly attached grasp point. Only a diagnostic; no preferred controller.
"""
import sys,csv,gzip
import numpy as np
from scipy.spatial.transform import Rotation
from pathlib import Path
from analyse import output,D
from extract import save,rows,norm

def dot(x,y):
    return np.einsum('...i,...i->...',x,y)
def signed_angle(x,y):
    return np.degrees(np.arctan2(x[...,0]*y[...,1]-x[...,1]*y[...,0],dot(x,y)))
def build(path):
    for seed,mode in [(26517,'natural'),(28181,'natural'),(31907,'natural'),(28181,'early')]:
        for m in ('G','I'):
            tag=f'4d6083a-{m}20000-{seed}-{mode}'
            p=path/tag
            with np.load(p/'wave0.npz') as raw:
                h=raw['high'][:11].astype('float64');t=raw['t'][:11]*.02
                belt=raw['belt']
            n=len(belt);ii=np.arange(n)
            off=np.load(p/'grasps.npy')[ii%45]
            def convert(k):
                a=Rotation.from_quat(h[k,:,13:17]).as_matrix()
                return np.einsum('nij,nkj->nki',a,off)+h[k,:,None,10:13]
            ref=norm(convert(0)-h[0,:,None,:3]).argmin(1)
            if m=='G':initial=ref.copy()
            else:assert np.array_equal(initial,ref)
            with (p/'episodes.csv').open() as f:
                finished=sorted(csv.DictReader(f),key=lambda row:int(row['env_id']))
                assert len(finished)==n and all(int(row['steps'])>10 for row in finished)
            assert np.min(h[:,:,47])>.20
            a=4
            all0=convert(a)[:,:,:2];hand0=h[a,:,:2]
            for k in (8,10):
                all1=convert(k)[:,:,:2];hand=h[k,:,:2]
                delta=hand-hand0
                base=h[k,:,23:25]-h[a,:,23:25]
                R=all0-hand0[:,None,:]
                S=all1-hand[:,None,:]
                shift=all1-all0
                side=np.stack([-R[...,1],R[...,0]],-1)/norm(R)[...,None]
                q=dot(shift,side)
                assert np.min(np.abs(q)/(t[k]-t[a]))>.05
                ratio=dot(delta[:,None,:],side)/q
                ang=abs(signed_angle(R,S))
                r=R[ii,ref];s=S[ii,ref];w=shift[ii,ref]
                rec=dict(seed=np.repeat(seed,n),mode=np.repeat(mode,n),model=np.repeat(m,n),id=ii,
                         k=np.repeat(k,n),a_s=np.full(n,t[a]),b_s=np.full(n,t[k]),ref=ref,
                         belt=belt,held=np.array([int(u['success']=='True') for u in finished]),
                         rx=r[:,0],ry=r[:,1],hx=delta[:,0],hy=delta[:,1],gx=w[:,0],gy=w[:,1],
                         bx=base[:,0],by=base[:,1],median30_angle=np.median(ang,axis=1),
                         median30_ratio=np.median(ratio,axis=1))
                yield from rows(rec)

def report():
    arr=np.genfromtxt(D/'bearing_samples.csv.gz',delimiter=',',names=True,dtype=None,encoding='utf-8')
    result=[]
    for seed,mode in [(26517,'natural'),(28181,'natural'),(31907,'natural'),(28181,'early')]:
        for k in (8,10):
            for m in ('G','I'):
                x=arr[(arr['seed']==seed)&(arr['model']==m)&(arr['mode']==mode)&(arr['k']==k)]
                assert np.array_equal(x['id'],np.arange(len(x)))
                def xy(key):return np.column_stack([x[key+'x'],x[key+'y']])
                r,h,g,b=map(xy,'rhgb')
                s=r+g-h
                side=np.stack([-r[:,1],r[:,0]],-1)/norm(r)[:,None]
                y=dot(g,side)
                assert np.min(abs(y))>.02 and np.min(norm(h))>.01
                dt=x['b_s']-x['a_s']
                angle=abs(signed_angle(r,s))
                metrics={'turn_deg':angle,'lead_deg':signed_angle(r,h)*np.sign(y),
                       'hand_fraction':dot(h,side)/y,'base_fraction':dot(b,side)/y,
                       'closing_mps':(norm(r)-norm(s))/dt,'end_m':norm(s),'hand_mps':norm(h)/dt,
                       'lateral_error_m':abs(dot(h,side)-y),
                       'median30_angle':x['median30_angle'],'median30_ratio':x['median30_ratio']}
                if m=='G':
                    gref=metrics;gid=x['ref'];gwin=x['held']
                if m=='I':assert np.array_equal(gid,x['ref'])
                for direction in (0,-1,1):
                    mask=np.ones(len(x),bool) if direction==0 else np.sign(x['belt'])==direction
                    u=dict(seed=seed,mode=mode,k=k,model=m,axis=direction,n=mask.sum(),start=x['a_s'][0],
                           end=x['b_s'][0],held=x['held'][mask].sum())
                    u.update({key:np.median(val[mask]) for key,val in metrics.items()})
                    if m=='I':
                        u.update(fewer_turn=int((mask&(angle<gref['turn_deg'])).sum()),
                                 larger_comp=int((mask&(metrics['hand_fraction']>gref['hand_fraction'])).sum()),
                                 paired_turn_delta_md=np.median((angle-gref['turn_deg'])[mask]),
                                 both_success=(mask&(x['held']==1)&(gwin==1)).sum())
                    result.append(u)
    output('bearing.csv',result)
if __name__=='__main__':
    if len(sys.argv)>1:
        assert sys.argv[1]=='--build'
        save(D/'bearing_samples.csv.gz',build(Path(sys.argv[2])))
    report()
