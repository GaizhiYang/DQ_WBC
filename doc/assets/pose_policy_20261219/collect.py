"""Reduce the six frozen-policy evaluations to paired outcomes and identical-state probes."""
from pathlib import Path
import csv,sys,gzip,hashlib,json,re
import numpy as np
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent
src=Path(sys.argv[1])
modes=['native','order','unpair','quarter','half','unpair2']
def read(folder):
    with open(folder/'episodes.csv') as f:
        rows=sorted(csv.DictReader(f),key=lambda x:int(x['env_id']))
    z=np.load(folder/'traces.npz')
    obj=np.array([r['object'] for r in rows])
    n=len(rows)
    assert [int(r['env_id']) for r in rows]==list(range(n))
    assert np.array_equal(z['names'][np.arange(n)%len(z['names'])],obj)
    ends=np.array([int(r['steps']) for r in rows])
    t=z['ticks']*z['dt']
    h=z['h']
    init=np.column_stack([h[0,:,:29],h[0,:,38:],z['q'],z['belt'],z['height']])
    np.testing.assert_allclose(t[ends],[float(r['seconds']) for r in rows],atol=1e-5)
    warns=[]
    for line in (folder.parent/(folder.name+'.log')).read_text().splitlines():
        if '[PhysX] Level02 env_step=' in line:
            k=int(re.search(r'env_step=(\d+)',line)[1])-30000+1  # guard runs before post_physics_step increments the counter
            warns.extend((j,k,ends[j]) for j in json.loads(re.search(r'env=(\[.*?\])',line)[1]))
    assert sum(k<=end for j,k,end in warns)==sum(r['outcome']=='physics_failed' for r in rows)
    return rows,obj,h,init,ends,t,z['g']
def save(name,rows):
    with gzip.open(D/name,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
base,names,h,init,end,t,g=read(src/'native')
ids=np.arange(len(base))
out=[dict(env_id=i,object=names[i],init_hash=hashlib.sha256(init[i].tobytes()).hexdigest()) for i in ids]
for k in modes:
    if not (src/k/'traces.npz').exists():continue
    rows,nm,_,initial,*rest=read(src/k)
    np.testing.assert_array_equal(names,nm)
    np.testing.assert_array_equal(init,initial)
    np.testing.assert_array_equal(g,rest[-1])
    for item,r in zip(out,rows):
        item[k]=int(r['success']=='True')
        item[k+'_reason']=r['outcome']
        item[k+'_secs']=r['seconds']
    print(k,sum(r[k] for r in out),'lost',sum(r['native']>r[k] for r in out),'won',sum(r['native']<r[k] for r in out),flush=True)
save('paired.csv.gz',out)
z=np.load(src/'native'/'same.npz')
assert list(z['labels'])==modes
act=z['actions']
live=np.arange(1,len(h))[:,None]<=end
np.testing.assert_allclose(act[:,:,0][live],h[1:,:,29:38][live],atol=1e-5)
D0=act-act[:,:,:1]
trans=np.linalg.norm(D0[:,:,:,:3],axis=-1)*20
rot=np.linalg.norm(D0[:,:,:,3:6],axis=-1)*.06*180/np.pi
rms=np.sqrt(np.mean(D0**2,axis=-1))
closure=np.array([float(r['closure_s'] or 'nan') for r in base])
stop=np.argmin(abs(t[:,None]-closure[None]),axis=0)
stop=np.where(np.isfinite(closure),stop,end)
assert (stop>0).all()
preclose=(np.arange(len(act))[:,None]<stop)&live
near=(np.linalg.norm(h[:-1,:,:3]-h[:-1,:,3:6],axis=-1)<.20)&preclose
entries=[]
for stage,mask in [('until_close',preclose),('near',near),('step_before',preclose & (np.arange(len(act))[:,None]==stop-1) & np.isfinite(closure)[None])]:
    count=mask.sum(0)
    def episode_mean(x):
        return np.where(mask[:,:,None],x,0.).sum(0)/np.maximum(1,count[:,None])
    d,w,v=map(episode_mean,[trans,rot,rms])
    for i in ids[count>0]:
        for j,k in enumerate(modes[1:],1):
            entries.append(dict(stage=stage,mode=k,env_id=i,object=names[i],n=count[i],
                                mm=d[i,j],deg=w[i,j],rms=v[i,j]))
    print(stage,(count>0).sum(),np.median(d[count>0],axis=0),np.median(w[count>0],axis=0),flush=True)
save('same_state.csv.gz',entries)
C=np.array([[0,1,0],[-1,0,0],[0,0,1]])
R=g[...,:3,:3].astype(float)@C
for shift in (11,19):
    diag=(R*np.roll(R,shift,axis=1)).sum(-2)
    ang=np.rad2deg(np.arccos(np.clip((diag[...,2]+abs(diag[...,0]+diag[...,1])-1)*.5,-1,1)))
    print('reassigned pose gap',shift,np.percentile(ang,[25,50,75]),np.mean(ang>30))

