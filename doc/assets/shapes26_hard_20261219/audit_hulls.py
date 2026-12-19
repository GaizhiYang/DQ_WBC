"""Audit local Isaac Gym VHACD cache and nominal shape geometry, no simulator.
Use from repository root. The CSV is written only to stdout.
Run using the same machine as the cache, or rely on the archived CSV.
"""
import csv
import hashlib
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path('DQ_high-level')
DATA = ROOT / 'data/asset'
RUN = ROOT / 'DQ_teacher/d1-piper-pick-shapes26-ekf/esra_current_time_level02_shapes26_s44'
CFG = yaml.safe_load(next(RUN.glob('*.yaml')).read_text())
ASSETS = CFG['env']['asset']['asset_multi']
# DQ_high-level/utils/conveyor.py, the Level02 override.
ASSETS['power_drill'].update(height=.027043, orientation=[-2**-.5, 0, 0, 2**-.5])
GRASPS = np.load(DATA/'d1_shapes/inputs_v1.npz')

def cached_hulls(name):
    # Local Isaac Gym Preview 4 cache. The first 76 bytes contain version and options.
    cache = Path.home()/'.isaacgym/vhacd'
    files = list(cache.glob('*_DQ_WBC_DQ_high_level_data_asset_obj_set_'+name+'_collision_obj.vhacd'))
    assert len(files)==1, (name,files)
    raw = files[0].read_bytes()
    assert struct.unpack_from('<I',raw)[0]==100
    n, = struct.unpack_from('<I',raw,76)
    pos=80
    vertices=[]
    for _ in range(n):
        nv,nt=struct.unpack_from('<II',raw,pos)
        pos+=8
        vertices.append(np.frombuffer(raw,dtype='<f4',offset=pos,count=nv*3).reshape(-1,3))
        pos+=12*nv
        triangles=np.frombuffer(raw,dtype='<u4',offset=pos,count=nt*3).reshape(-1,3)
        pos+=12*nt
        assert triangles.max()==nv-1
    assert pos==len(raw)
    return vertices,hashlib.sha256(raw).hexdigest()

def finger_geometry():
    # XML joints slide symmetrically. STL positions are measured relative to end_effector.
    model=DATA/'d1_piper_l'
    tree=ET.parse(model/'d1_piper_l.xml')
    pos=lambda node: np.fromstring(node.attrib['pos'],sep=' ')
    body=lambda name: tree.find(f'.//body[@name="{name}"]')
    tcp=pos(body('end_effector'))
    base=pos(body('gripper_base'))
    out=[]
    for j in (1,2):
        link=body('gripper_link'+str(j))
        q=np.fromstring(link.attrib['quat'],sep=' ')
        R=Rotation.from_quat(np.roll(q,-1))
        stl=model/f'piper_l/meshes/gripper_link{j}.stl'
        triangles=np.fromfile(stl,dtype=[('n','<f4',3),('v','<f4',(3,3)),('attrs','<u2')],offset=84)
        pts=R.apply(triangles['v'].reshape(-1,3))+pos(link)+base-tcp
        out.append(pts[ConvexHull(pts).vertices])
    return out

def center_solid_height(vertices):
    # Highest point of any convex collision hull over local x=y=0, after initial rotation.
    cuts=[]
    for pts in vertices:
        eq=ConvexHull(pts).equations
        a,b=eq[:,3],eq[:,2]
        if ((np.abs(b)<1e-8)&(a>0)).any():
            continue
        lo=max(-a[b<-1e-8]/b[b<-1e-8])
        hi=min(-a[b>1e-8]/b[b>1e-8])
        if lo<hi:
            cuts.append(hi)
    return max(cuts)*100 if cuts else ''

def row(name,cfg,fingers):
    urdf=DATA/cfg.get('urdf',f'obj_set/{name}/model.urdf')
    doc=ET.parse(urdf)
    mesh=doc.find('.//collision/geometry/mesh')
    assert Path(mesh.get('filename')).name=='collision.obj'
    scale=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
    c=doc.find('.//collision/origin')
    if c is not None:
        assert np.allclose(np.fromstring(c.get('rpy','0 0 0'),sep=' '),0)
    off=np.fromstring(c.get('xyz'),sep=' ') if c is not None else 0.
    rot=Rotation.from_quat(cfg['orientation']).as_matrix()
    trans=np.array([0.,0.,cfg['height']])
    src,sha=cached_hulls(name)
    hulls=[(v*scale+off)@rot.T+trans for v in src]
    allv=np.vstack(hulls)
    x,y,z=np.ptp(allv,axis=0)*100
    angles=np.linspace(0,np.pi,1800,endpoint=False)
    widths=np.ptp(allv[:,:2]@np.array([np.cos(angles),np.sin(angles)]),axis=0)
    g=GRASPS['grasp/'+name][:30]
    pos=g[:,:3,3]@rot.T+trans
    corr=np.array([[0.,1,0],[-1,0,0],[0,0,1]])
    R=rot@g[:,:3,:3]@corr
    def lowest(width):
        v=np.vstack((fingers[0]-[0,width/2,0],fingers[1]+[0,width/2,0]))
        return (R[:,2,:]@v.T).min(1)+pos[:,2]
    out=dict(object=name,mass_kg=float(doc.find('.//inertial/mass').get('value')),
             n_hulls=len(hulls),x_cm=x,y_cm=y,z_cm=z,
             min_xy_projection_cm=100*widths.min(),xy_projection_le10cm_pct=100*np.mean(widths<=.10),
             highest_center_solid_cm=center_solid_height(hulls),max_obj_z_cm=100*allv[:,2].max(),
             min_candidate_z_cm=100*pos[:,2].min(),max_candidate_z_cm=100*pos[:,2].max(),
             n_candidates_above_obj=sum(pos[:,2]>allv[:,2].max()),
             n_approach_within30deg_from_top=sum(R[:,2,2]<=-np.cos(np.pi/6)),
             n_below_plane_closed=sum(lowest(0)<0),n_below_plane_4cm=sum(lowest(.04)<0),
             n_below_plane_full=sum(lowest(.1)<0),median_lowest_point_cm=100*np.median(lowest(.1)),
             sha256_cache=sha)
    return {k:round(v,5) if isinstance(v,(float,np.floating)) else v for k,v in out.items()}

if __name__=='__main__':
    fingers=finger_geometry()
    data=[row(o,cfg,fingers) for o,cfg in ASSETS.items()]
    writer=csv.DictWriter(sys.stdout,fieldnames=data[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
