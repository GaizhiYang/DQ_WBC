"""Extract pre-close snapshots, group by the nearest original pose, no simulation needed."""
from pathlib import Path
import csv,sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot
D=Path(__file__).resolve().parent
C=np.array([[0,1,0],[-1,0,0],[0,0,1]])
def save(file,rows):
    with (D/file).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def snapshots(folder):
    with (folder/"episodes.csv").open() as f:
        rows=sorted(csv.DictReader(f),key=lambda x:int(x["env_id"]))
    z=np.load(folder/"traces.npz")
    h=z['h']
    ticks=z["ticks"]
    t=z['ticks']*z['dt']
    names=z['names']
    ids=np.arange(len(rows))
    assert np.array_equal(ids,[int(r["env_id"]) for r in rows])
    obj=np.array([r["object"] for r in rows])
    assert np.array_equal(obj,names[ids%len(names)])
    closure=np.array([float(r['closure_s'] or 'nan') for r in rows])
    good=np.isfinite(closure)
    k=np.argmin(abs(t[:,None]-closure[None]),axis=0)
    np.testing.assert_allclose(t[k[good]],closure[good],atol=1e-5)
    ok=np.array([r['success']=='True' for r in rows])
    gg=z['g'].astype(float)
    gg[:,:,:3,:3]=gg[:,:,:3,:3]@C
    for lag in [1,3]:
        which=ids[good & (k>=lag)]
        v=h[k[which]-lag,which]
        O=Rot.from_quat(v[:,6:10]).as_matrix().transpose(0,2,1)
        P=(O@(v[:,:3]-v[:,3:6])[:,:,None])[:,:,0]
        R=O@Rot.from_quat(v[:,40:44]).as_matrix()
        G=gg[which%len(names)]
        ds=np.linalg.norm(P[:,None]-G[:,:,:3,3],axis=2)*100
        best=ds.argmin(1)
        ix=np.arange(len(which))
        Y=G[ix,best,:3,1]
        angles=np.degrees(np.arccos(np.clip(abs((R[:,:,1]*Y).sum(1)),0.,1.)))
        for j,i in enumerate(which):
            yield dict(run=folder.name,env_id=i,object=obj[i],ok=int(ok[i]),lag=lag,
                tick=int(ticks[k[i]-lag]),sec=round(t[k[i]]-t[k[i]-lag],4),yaw=z['design'][i,0],speed=z['belt'][i],
                nearest=best[j],dist_cm=round(ds[j,best[j]],6),jaw_deg=round(angles[j],6),
                **{f'p{m}':round(p,7) for m,p in enumerate(P[j])},
                **{f'r{m}':round(r,7) for m,r in enumerate(R[j].ravel())})
def summary(rows):
    for lag in [1,3]:
        for obj in dict.fromkeys(r['object'] for r in rows):
            data=[r for r in rows if r["lag"]==lag and r["object"]==obj]
            counts=dict(object=obj,lag=lag,n=len(data),seconds=np.median([r['sec'] for r in data]))
            for prefix,close,align in [('near_aligned',True,True),('near_other',True,False),('far_aligned',False,True),('far_other',False,False)]:
                labels=[r["ok"] for r in data if (r['dist_cm']<3)==close and (r['jaw_deg']<45)==align]
                counts[prefix+'_ok']=sum(labels)
                counts[prefix+'_n']=len(labels)
            yield counts
if __name__=="__main__":
    base=Path(sys.argv[1])
    grid=[r for m in ['front','left','right','offset'] for r in snapshots(base/m)]
    save("preclose.csv",list(summary(grid)))
    import gzip
    with gzip.open(D/"snapshots.csv.gz","wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=grid[0],lineterminator="\n")
        w.writeheader()
        w.writerows(grid)
    natural=list(snapshots(base/"random"))
    with gzip.open(D/"natural.csv.gz","wt",newline="") as f:
        w=csv.DictWriter(f,fieldnames=natural[0],lineterminator="\n")
        w.writeheader()
        w.writerows(natural)
