"""CPU only. Coverage of previously successful poses, not a policy success rate.
Run from repository root with a sweep root containing {random,front,left,right,offset}.
See doc/assets/shapes26_hard_20261219/sweep.py for trace columns.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# Raw candidate -> D1 Piper TCP, right-multiply the rotation.
C = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
TRAIN = ('front', 'left', 'right')


def angle(trace):
    return np.degrees(np.arccos(np.clip((trace-1)/2, -1., 1.)))


def difference(p, r, q, s):
    """Pairwise cm, degrees. q,s may be a bank shared by all or one per sample."""
    pos = np.linalg.norm(p[:, None]-q, axis=-1)*100
    diag = (r[:, None]*s).sum(-2)
    # Max trace over R and R @ diag(-1,-1,1) accounts for the jaw swap.
    rot = angle(diag[..., 2]+abs(diag[..., 0]+diag[..., 1]))
    return pos, rot


def read(folder, bank):
    with (folder/'episodes.csv').open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r['env_id']))
    with np.load(folder/'traces.npz') as z:
        l, h, g, names, ticks, dt = [z[k] for k in ('lo','h','g','names','ticks','dt')]
        baseq, design = z['baseq'], z['design']
    ids = np.arange(len(rows))
    idx = ids % len(names)
    np.testing.assert_array_equal(ids, [int(r['env_id']) for r in rows])
    np.testing.assert_array_equal(names[idx], [r['object'] for r in rows])
    np.testing.assert_array_equal(g, np.stack([bank['grasp/'+n] for n in names]))
    ends = np.array([int(r['steps']) for r in rows])
    ok = np.array([r['success']=='True' for r in rows])
    end = ticks[ends]
    np.testing.assert_allclose(dt, .02)
    np.testing.assert_allclose(end*dt, [float(r['seconds']) for r in rows], atol=1.e-5)
    live = np.arange(1, len(ticks))[:, None] <= ends
    a, b = l[ticks[1:]-1][live], h[1:][live]
    np.testing.assert_allclose(a[:, :14], b[:, [0,1,2,40,41,42,43,3,4,5,6,7,8,9]], atol=1.e-6)
    np.testing.assert_allclose(a[:, 14], b[:, 38]-b[:, 39], atol=1.e-6)
    np.testing.assert_allclose(a[:, 17], b[:, 35], atol=1.e-6)
    if folder.name != 'random':
        # Isaac's xyzw with scipy default. Check measured initial object and robot yaw.
        obj = Rot.from_quat(h[0, :, 6:10])*Rot.from_quat(baseq).inv()
        for r, col in [(obj, 0), (Rot.from_quat(h[0, :, 19:23]), 3)]:
            err = r.inv()*Rot.from_euler('z', design[:, col], degrees=True)
            np.testing.assert_allclose(np.degrees(err.magnitude()), 0., atol=.01)
    # Net force on each finger is a contact proxy. Filter early windows for stability.
    both = (l[..., 15:17].min(-1)>1) & (l[..., 17]<0) & (l[..., 14]>.005)
    near = (np.linalg.norm(l[..., :3]-l[..., 7:10], axis=-1)<.2)
    early = l[..., 9]-h[0, :, 5] < .05
    sw = np.lib.stride_tricks.sliding_window_view(both, 5, axis=0)
    valid = (both & near & early)[:-4] & (sw.sum(-1)>=4) & (np.arange(len(sw))[:, None]+5<=end) & ok
    t, e = np.where(valid)
    x = l[t[:, None]+np.arange(5), e[:, None]]
    objinv = Rot.from_quat(x[..., 10:14].reshape(-1,4)).inv().as_matrix().reshape(-1,5,3,3)
    p = (objinv@(x[..., :3]-x[..., 7:10])[..., None])[..., 0]
    r = objinv@Rot.from_quat(x[..., 3:7].reshape(-1,4)).as_matrix().reshape(-1,5,3,3)
    dp = np.linalg.norm(p-p[:, :1], axis=-1)
    dr = angle((r[:, :1]*r).sum((-2,-1)))
    stable = (dp.max(1)<.01) & (dr.max(1)<10)
    # np.where enumerates times in order. np.unique returns results sorted by environment.
    sel = np.where(stable)[0][np.unique(e[stable], return_index=True)[1]]
    print(folder.name, 'usable/success/episodes', len(sel), ok.sum(), len(rows))
    return names[idx[e[sel]]], p[sel, 0], r[sel, 0], e[sel], t[sel]


def representatives(p, r):
    dp, dr = difference(p, r, p, r)
    covers = (dp<3) & (dr<30)
    remain = np.ones(len(p), bool)
    indices = []
    for _ in range(8):
        hits = (covers & remain).sum(1)
        if not hits.any():
            break
        i = int(np.argmax(hits))
        indices.append(i)
        remain[covers[i]] = False
    return indices


def counts(dp, dr):
    p, r = dp<3, dr<30
    return np.array([len(dp), p.any(1).sum(), r.any(1).sum(), (p.any(1)&r.any(1)).sum(),
                     (p&r).any(1).sum(), ((dp<2)&(dr<20)).any(1).sum(),
                     ((dp<5)&(dr<45)).any(1).sum()])


D = Path(__file__).resolve().parent
def collect(root, bank):
    out = {}
    for key in TRAIN+('offset','random'):
        names,p,r,env,lo = read(root/key,bank)
        for name, value in zip(['name','pos','rot','env','lo'],[names,p,r,env,lo]):
            out[key+'_'+name] = value
        with np.load(root/key/'traces.npz') as z:
            out[key+'_width']=z['lo'][lo,env,14]
    np.savez_compressed(D/'contacts.npz',**out)

def build(archive,bank):
    from preclose import save
    data = np.load(archive)
    prototypes,bundle={},{}
    selected=[]
    fields=['name','pos','rot','env','lo','width']
    objects,p,r,env,lo,width = [np.concatenate([data[key+'_'+field] for key in TRAIN]) for field in fields]
    source=np.concatenate([np.repeat(key,len(data[key+'_name'])) for key in TRAIN])
    for obj in sorted(set(objects)):
        ids = np.where(objects==obj)[0]
        chosen = ids[representatives(p[ids],r[ids])]
        prototypes[obj] = p[chosen], r[chosen]
        mat=np.tile(np.eye(4),(len(chosen),1,1))
        mat[:,:3,3]=p[chosen]
        mat[:,:3,:3]=r[chosen]
        bundle[obj]=mat
        for j,i in enumerate(chosen):
            selected.append(dict(object=obj,id=j,run=source[i],env_id=env[i],lo_tick=lo[i],
                t_s=round(.02*(lo[i]+1),3),measured_gap_mm=round(width[i]*1000,2),
                **{c:round(v*1000,2) for c,v in zip(['x_mm','y_mm','z_mm'],p[i])},
                **{c:round(v,7) for c,v in zip(['qx','qy','qz','qw'],Rot.from_matrix(r[i]).as_quat())}))
    np.savez_compressed(D/'poses_tcp.npz',**bundle)
    save('poses_tcp.csv',selected)
    scores=[]
    for test in ('offset', 'random'):
        objects, p, r = [data[test+'_'+key] for key in fields[:3]]
        for obj in sorted(set(objects)):
            m=objects==obj
            g=bank['grasp/'+obj]
            old=g[:,:3,3],g[:,:3,:3]@C
            for title,pair in [('raw',old)]+([('demo',prototypes[obj])] if obj in prototypes else []):
                dp,dr=difference(p[m],r[m],*pair)
                metrics=dict(zip(['n','position3','rotation30','separate3_30','joint3_30','joint2_20','joint5_45'],counts(dp,dr)))
                scores.append(dict(test=test,object=obj,source=title,size=len(pair[0]),**metrics,
                    min_med_cm=round(np.median(dp.min(1)),3),min_med_deg=round(np.median(dr.min(1)),3)))
    save("coverage.csv",scores)
    for test in ['offset','random']:
        for title in ['raw','demo']:
            print(test,title,[sum(i[c] for i in scores if i['test']==test and i['source']==title and i['object'] in prototypes)
                              for c in ['n','joint3_30','joint2_20','joint5_45']])
if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',nargs='?',type=Path,help='optional raw sweep folder to refresh contacts.npz')
    parser.add_argument('--bank', type=Path, default=Path('DQ_high-level/data/asset/d1_shapes/inputs_v1.npz'))
    args=parser.parse_args()
    with np.load(args.bank) as bank:
        if args.root:
            collect(args.root, bank)
        build(D/'contacts.npz',bank)
