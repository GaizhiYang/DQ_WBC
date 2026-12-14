"""Inspect the local D1 OBJ collection. No simulator or external data required."""
import hashlib, itertools, re, json, csv, subprocess, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import numpy as np
import yaml
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / 'DQ_high-level'
ASSET = ROOT / 'data/asset'
TRAIN = yaml.safe_load((ROOT/'data/cfg/DQ_teacher_d1_piper.yaml').read_text())['env']['asset']['asset_multi']
RUN = ROOT/'DQ_teacher/d1-piper-pick-multi-ekf/esra_pos_nosup_compact_multi30_s44'
LIB = None


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def write(name, rows):
    with (HERE/name).open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def duplicate_files():
    # Hash every file, including material templates and secondary asset formats.
    groups={}
    for source in ('obj_set','unseen_obj_set'):
        for path in sorted((ASSET/source).rglob('*')):
            if path.is_file():
                groups.setdefault(sha(path),[]).append(str(path.relative_to(ASSET)))
    result=[dict(sha256=digest,count=len(paths),paths=' | '.join(paths))
            for digest,paths in groups.items() if len(paths)>1]
    write('duplicate_files.csv',sorted(result,key=lambda r:-r['count']))
    print('files',sum(map(len,groups.values())),'distinct',len(groups),'repeated groups',len(result))


def coords(lines, tag, dim):
    return np.fromstring(' '.join(l[len(tag):] for l in lines if l.startswith(tag)),sep=' ').reshape(-1,dim)


def mesh(base):
    urdf=(base/'model.urdf').read_text()
    vis,col=re.findall(r'<mesh filename="(.*?)" scale="1 1 1"',urdf)
    assert vis=='textured.obj'
    lines=(base/vis).read_text().splitlines()
    mtl=base/next(l.split()[1] for l in lines if l.startswith('mtllib '))
    tex=base/next(l.split()[1] for l in mtl.read_text().splitlines() if l.startswith('map_Kd '))
    v=np.array([line.split()[1:4] for line in lines if line.startswith('v ')], dtype=np.float64)*1000
    uv=coords(lines,'vt ',2)
    f=np.fromstring(' '.join(l[2:] for l in lines if l.startswith('f ')).replace('/',' '),
                    sep=' ',dtype=np.int32).reshape(-1,3,3)-1
    assert f.min()>=0 and f[:,:,0].max()+1<=len(v) and np.isfinite(v).all() and np.ptp(v,0).max()<500
    t=v[f[:,:,0]]
    orig=np.sort(np.ptp(v,axis=0))[::-1]
    areas=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
    w=areas/areas.sum()
    center=w@t.mean(1)
    tc=t-center
    # Integrate the covariance of uniform surface area exactly over triangles.
    cov=(np.einsum('n,nki,nkj->ij',w,tc,tc)+(tc.sum(1)*w[:,None]).T@tc.sum(1))/12
    eig,frame=np.linalg.eigh(cov)
    if np.linalg.det(frame)<0:frame[:,0]*=-1
    radius=np.sqrt(eig.sum())
    rng=np.random.default_rng(2498)
    tri=t[rng.choice(len(t),24000,p=w)]
    r,s=rng.random((2,len(tri),1))
    r=np.sqrt(r)
    points=(1-r)*tri[:,0]+r*(1-s)*tri[:,1]+r*s*tri[:,2]-center
    pc=points/radius
    q=np.linspace(.01,.99,51)
    desc=np.hstack([np.sqrt(eig)/radius*2, np.quantile(np.linalg.norm(pc,axis=1),q)/np.sqrt(len(q)),
                    np.quantile(np.linalg.norm(pc[:12000]-pc[12000:],axis=1),q)/np.sqrt(len(q))])
    a=base.parent.name=='obj_set'
    name=base.name
    feat=np.load(base/'features.npy',allow_pickle=False)
    assert feat.size==1024 and np.isfinite(feat).all()
    m=dict(id=('A/' if a else 'U/')+name,source=base.parent.name,name=name,
           train=int(a and name in TRAIN),dict_idx=TRAIN[name]['dict_idx'] if a and name in TRAIN else '',
           vertex_count=len(v),triangles=len(f),x_mm=round(float(np.ptp(v[:,0])),3),
           y_mm=round(float(np.ptp(v[:,1])),3),z_mm=round(float(np.ptp(v[:,2])),3),
           visual_sha256=sha(base/vis),collision_file=col,collision_sha256=sha(base/col),
           texture_sha256=sha(tex),features_sha256=sha(base/'features.npy'),
           ply_sha256=sha(next(base.glob('*.ply'))),
           urdf_sha256=sha(base/'model.urdf'))
    return dict(m=m,v=v,t=t,uv=uv[f[:,:,1]],tex=tex,dir=base,center=center,frame=frame,
                points=points,r=radius,desc=desc,span=orig)


def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)


def nearest(triangles,p):
    # BVH construction reorders triangles. Preserve original order and make independent copies.
    tc=triangles.copy(order='C')
    p=np.ascontiguousarray(p,dtype=np.float64)
    target=np.empty_like(p)
    LIB.nearest(ptr(tc),len(tc),ptr(p),len(p),ptr(target))
    return target


def turns():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1,1],repeat=3):
            rot=np.eye(3)[list(perm)]*signs
            if np.linalg.det(rot)>0:yield rot


TURNS=np.stack(list(turns()))


def estimate(a,b):
    # Align using normalized surface points. Include identity and principal-axis starts.
    x,y=a['points']/a['r'],b['points']/b['r']
    tree=cKDTree(y)
    rotated=np.vstack([TURNS, a['frame']@TURNS@b['frame'].T])
    err=tree.query(x[:400]@rotated)[0].mean(1)
    rot=rotated[np.argmin(err)]
    u=x[:4608]@rot
    for _ in range(9):
        v=y[tree.query(u)[1]]
        left,_,right=np.linalg.svd(u.T@v)
        left[:,-1]*=np.sign(np.linalg.det(left@right))
        turn=left@right
        rot=rot@turn
        u=u@turn
    return rot


def refine(args):
    a,b=args
    ratio=b['r']/a['r']
    # Distances measured in mm with and without scale adjustment. Center by surface area.
    r=estimate(a,b)
    if a['m']['visual_sha256']==b['m']['visual_sha256']:
        return [1.,0.,0.,0.]
    if a['v'].shape==b['v'].shape and np.allclose(a['v']*ratio,b['v'],atol=.002,rtol=0):
        r=np.eye(3)
    x=a['points']@r
    y=b['points']
    u=(a['t']-a['center'])@r
    v=b['t']-b['center']
    def measure(k):
        da=np.linalg.norm(x*k-nearest(v,x*k),axis=1)
        db=np.linalg.norm(y-nearest(u*k,y),axis=1)
        return np.concatenate((da,db))
    raw=measure(1.)
    scaled=measure(ratio)
    return [round(ratio,5),round(raw.mean(),5),round(np.quantile(raw,.95),5),
            round(scaled.mean()/b['span'][0]*100,4)]


def measure_all(items):
    pairs=[]
    for a,b in itertools.combinations(items,2):
        ma,mb=a['m'],b['m']
        equal=lambda name:int(ma[name+'_sha256']==mb[name+'_sha256'])
        pairs.append((dict(a=ma['id'],b=mb['id'],same_visual=equal('visual'),same_collision=equal('collision'),
                           same_texture=equal('texture'),same_features=equal('features'),
                           signature_gap=round(np.linalg.norm(a['desc']-b['desc']),7)),a,b))
    pairs.sort(key=lambda it:it[0]['signature_gap'])
    keys=['scale_a_to_b','mean_surface_mm','p95_surface_mm','scaled_mean_pct_b_max_span']
    selected=[(a,b) for i,(row,a,b) in enumerate(pairs) if i<52 or row['same_visual'] or row['same_texture']]
    with ThreadPoolExecutor(6) as pool:
        for (a,b),stats in zip(selected,pool.map(refine,selected)):
            row=next(t[0] for t in pairs if t[1] is a and t[2] is b)
            row.update(dict(zip(keys,stats)))
            print(row['a'],row['b'],*stats,flush=True)
    write('pairs.csv',[x[0] for x in pairs])


def compile_lib(folder):
    global LIB
    lib=folder/'surface.so'
    subprocess.run(['g++','-std=c++17','-shared','-fPIC','-O3',str(HERE/'surface.cpp'),'-o',str(lib)],check=True)
    LIB=ct.CDLL(str(lib))
    LIB.nearest.restype=None
    LIB.render.restype=None


def run(folder):
    compile_lib(folder)
    duplicate_files()
    items=[mesh(path) for name in ('obj_set','unseen_obj_set') for path in sorted((ASSET/name).iterdir()) if path.is_dir()]
    saved=yaml.safe_load((RUN/'DQ_teacher_d1_piper.yaml').read_text())['env']['asset']['asset_multi']
    assert list(saved.items())==list(TRAIN.items()) and json.loads((RUN/'teacher_run.json').read_text())['arguments']['object_name']=='all'
    assert len(items)==59 and sum(o['m']['train'] for o in items)==30
    write('objects.csv',[o['m'] for o in items])
    measure_all(items)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
