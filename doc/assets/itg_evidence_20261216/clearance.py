"""Nominal table conflicts at candidate poses, using the actual D1 MJCF collision STL vertices.
No IK, PhysX cooking/contact, palm/object screening, trajectory or policy execution.
All virtual offsets and rotations are for sensitivity measurements only.
"""
import csv,sys,struct,json
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np,yaml
from scipy.spatial.transform import Rotation
from collect import BASE45,NAMES,ROOT,HERE,hashfile
from paired import save
DQ=ROOT/'DQ_high-level'
sys.path.insert(0,str(DQ))
from utils.d1_piper_robot import load_d1_piper_spec,ASSET_PATH
LINKS=('link6','flange_link','gripper_base','gripper_link1','gripper_link2')
XYZ=lambda x:np.fromstring(x,sep=' ')
def pose(node):
    R=Rotation.from_quat(np.roll(XYZ(node.get('quat')),-1)).as_matrix()
    out=np.eye(4);out[:3,:3]=R;out[:3,3]=XYZ(node.get('pos'))
    return out
def stl(path,triangles=None):
    blob=path.read_bytes()
    n=struct.unpack_from('<I',blob,80)[0]
    assert n*50+84==len(blob)
    dtype=[('normal','<f4',3),('v','<f4',(3,3)),('a','<u2')]
    pts=np.frombuffer(blob,offset=84,dtype=dtype)['v'].reshape(-1,3)
    pts,inv=np.unique(pts,axis=0,return_inverse=True)
    if triangles is not None:triangles.append(inv.reshape(-1,3))
    pts=pts.astype(float)
    assert np.isfinite(pts).all()
    return pts

def kinematics(triangles=None):
    spec=load_d1_piper_spec()
    path=DQ/'data/asset'/spec.asset_file
    sources=[ASSET_PATH,path,DQ/'envs/d1_piper_pickmulti.py',DQ/'utils/d1_piper_robot.py',DQ/'envs/b1z1_pickmulti.py']
    mj=ET.parse(path).getroot()
    urdf=ET.parse(ASSET_PATH).getroot()
    assert mj.find('compiler').get('coordinate')=='local'
    parts={b.get('name'):b for b in mj.iter('body')}
    parents={b.get('name'):a.get('name') for a in mj.iter('body') for b in a.findall('body')}
    joints={j.find('child').get('link'):j for j in urdf.findall('joint')}
    def chain(name):
        if name=='link6':return np.eye(4)
        j=joints[name]
        parent=parents[name]
        ori=j.find('origin')
        T=pose(parts[name])
        assert j.find('parent').get('link')==parent
        assert np.allclose(T[:3,3],XYZ(ori.get('xyz')),atol=1.e-10)
        assert np.allclose(T[:3,:3],Rotation.from_euler('xyz',XYZ(ori.get('rpy'))).as_matrix(),atol=1.e-8)
        return chain(parent)@T
    wrist_to_tcp=np.linalg.inv(chain('end_effector'))
    shapes={}
    for i,name in enumerate(LINKS):
        p=parts[name]
        geom,=[g for g in p.findall('geom') if g.get('contype')=='1']
        mesh=mj.find(".//mesh[@name='%s']"%geom.get('mesh'))
        source=path.parent/mesh.get('file')
        sources.append(source)
        assert source.name==Path(urdf.find("link[@name='%s']/collision/geometry/mesh"%name).get('filename')).name
        vertices=stl(source,triangles)*XYZ(mesh.get('scale'))
        T=wrist_to_tcp@chain(name)
        A=T@pose(geom)
        local=vertices@A[:3,:3].T + A[:3,3]
        shift=np.zeros(3)
        if i>=3:
            slide=p.find('joint')
            assert slide.get('type')=='slide' and np.allclose(XYZ(slide.get('axis')),XYZ(joints[name].find('axis').get('xyz')))
            shift=T[:3,:3]@XYZ(slide.get('axis'))*(.5 if i==3 else -.5)
            assert np.allclose(shift,[0.,-.5 if i==3 else .5,0.],atol=1.e-7)
            assert abs(local[:,2].max()-.0425)<1e-5
        shapes[name]=(local,shift)
    correction=np.asarray(spec.grasp_rotation_correction)
    assert np.allclose(correction[:,2],[0,0,1]) and np.allclose(correction[:,1],[1,0,0])
    return shapes,correction,sources

def measure(R,ctr,width,shapes):
    # The table is a 200 x 200 x 100 mm box, top at z=0. An inner cylinder
    # fits for every yaw, with horizontal inset >=10 mm; exclude shallow contact.
    n=len(R)
    witness=np.zeros((n,len(shapes)),bool)
    zmin=np.full_like(witness,np.inf,dtype=float)
    for j,(mesh,shift) in enumerate(shapes.values()):
        pos=ctr+(R@shift)*width[:,None]
        # Map each mesh point into the nominal tabletop frame.
        for i in range(0,n,20):
            sl=slice(i,i+20)
            world=mesh@R[sl].transpose(0,2,1)+pos[sl,None,:]
            z=world[:,:,2]
            zmin[sl,j]=z.min(1)
            witness[sl,j]=((z<-.002)&(z>-.098)&((world[:,:,0]**2+world[:,:,1]**2)<.09**2)).any(1)
    return witness,zmin
def bank(correction):
    run=BASE45/NAMES['I45']
    cfg=yaml.safe_load((run/json.loads((run/'teacher_run.json').read_text())['config_file']).read_text())
    items=cfg['env']['asset']['asset_multi']
    source=DQ/cfg['env']['asset']['shapeBank']
    assert hashfile(source)=='e49431b9ddd67128382eca39ea78f1dc045b32ed7d56ca8da96953b102e69540'
    results=[]
    with np.load(source,allow_pickle=False) as z:
        for obj,item in items.items():
            grasps=z['grasp/'+obj].astype(float)
            trans=Rotation.from_quat(item['orientation']).as_matrix()@grasps[:,:3,:]
            R=trans[:,:,:3]@correction
            pos=trans[:,:,3]+[0,0,item['height']]
            assert R.shape==(30,3,3) and np.max(abs(np.linalg.det(R)-1.))<1e-5
            width=z['width/'+obj] if 'width/'+obj in z else None
            results.append((obj,R,pos,width))
    assert len(results)==45 and sum(z[3] is not None for z in results)==19
    return results
def closures(details,out):
    # The vertical coordinate of every vertex is affine in aperture at a fixed
    # hand pose. Strictly clear at both ends => clear between, for these meshes.
    index={}
    for r in details:
        if r['bank']!='geometry':continue
        key=(r['object'],r['candidate0'],r['rotation'],r['shift_mm'])
        index.setdefault(key,{})[r['width']]=r
    rows=[]
    for obj in ['all']+sorted(set(k[0] for k in index)):
        for rot in ('as_saved','reverse_about_jaw'):
            for gap in (0,20,35,40):
                pairs=[z for (o,_,r,d),z in index.items() if (obj=='all' or o==obj) and r==rot and d==gap]
                clear=[];hits=[]
                for z in pairs:
                    full,target=z['full100'],z['proposed']
                    assert .0<target['opening_mm']<=full['opening_mm']<=100.
                    if full['clear_above'] and target['clear_above']:clear.append(full['object'])
                    if full['below_surface_vertex'] or target['below_surface_vertex']:hits.append(full['object'])
                names=set(z['full100']['object'] for z in pairs)
                rows.append(dict(object=obj,rotation=rot,shift_mm=gap,n=len(pairs),objects=len(names),
                      inside_at_either=len(hits),clear_along_close=len(clear),unknown=len(pairs)-len(clear)-len(hits),
                      objects_with_clear=len(set(clear)),objects_all_inside=sum(hits.count(o)==30 for o in names)))
    save(out/'closure_sweep.csv',rows)

def main(out):
    shapes,correction,paths=kinematics()
    items=bank(correction)
    rows=[];details=[];overall=[]
    for group in ['geometry','retained']:
        objs=[x for x in items if (x[-1] is not None)==(group=='geometry')]
        sel=np.repeat([x[0] for x in objs],30)
        angle=np.concatenate([x[1] for x in objs])
        c=np.concatenate([x[2] for x in objs])
        widths={'full100':np.full(len(c),.1)}
        if group=='geometry':widths['proposed']=np.concatenate([x[-1] for x in objs]).astype(float)
        for attitude in ('as_saved','reverse_about_jaw'):
            R=angle if attitude=='as_saved' else angle@np.diag([-1.,1.,-1.])
            assert np.allclose(R[:,:,1],angle[:,:,1])
            for dist in (0,20,35,40):
                # Interpret the contact candidate either as TCP or a point
                # dist mm further forward on its approach axis.
                pos=c-R[:,:,2]*(dist/1000)
                for label,w in widths.items():
                    hit,lo=measure(R,pos,w,shapes)
                    conflict=hit.any(1);above=lo.min(1)>.002
                    assert not (conflict&above).any()
                    key=dict(bank=group,rotation=attitude,shift_mm=dist,width=label)
                    def summary(m):
                        return dict(**key,n=m.sum(),inside=conflict[m].sum(),clear_above=above[m].sum(),
                             unknown=(~(conflict|above))[m].sum(),wrist_or_palm=hit[m,:3].any(1).sum(),
                             finger=hit[m,3:].any(1).sum(),median_min_height_mm=1000*np.median(lo[m].min(1)))
                    overall.append(summary(np.ones(len(sel),bool)))
                    for obj,_,_,_ in objs:
                        rows.append(dict(object=obj,**summary(sel==obj)))
                    for i,obj in enumerate(sel):
                        details.append(dict(object=obj,candidate0=i%30,**key,opening_mm=w[i]*1000,
                            below_surface_vertex=int(conflict[i]),clear_above=int(above[i]),
                            min_height_mm=lo[i].min()*1000,**{name:int(hit[i,k]) for k,name in enumerate(LINKS)}))
    closures(details,out)
    save(out/'table_clearance.csv',overall)
    save(out/'table_clearance_objects.csv',rows)
    save(out/'table_clearance_poses.csv',details)
    paths+=[DQ/'utils/grasp_candidates.py',DQ/'utils/d1_piper_gripper.py',DQ/'PredictPiontTransform/predictpoint_mul.py']
    for name in ['obj_set/conditioner','obj_set/repellent','unseen_obj_set/pudding_box','unseen_obj_set/soap']:
        paths.extend(DQ/'data/asset'/name/f for f in ('collision.obj','model.urdf'))
    save(out/'clearance_sources.csv',[dict(file=str(f.relative_to(ROOT)),sha256=hashfile(f)) for f in paths])
    for r in overall:
        print(r['bank'],r['rotation'],r['shift_mm'],r['width'],r['n'],r['inside'],r['clear_above'],r['unknown'])
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
