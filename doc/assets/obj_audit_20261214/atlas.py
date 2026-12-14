"""Render measured OBJ/UV data and embed the two views in a self-contained comparison page."""
import audit as a
from pathlib import Path
import tempfile, io, json, base64, sys
import numpy as np
from PIL import Image

# Horizontal angle in the asset frame, elevation in degrees.
ANGLE={'bleach_cleanser':(17,20),'blue_moon':(112,23),'lipton_tea':(115,24),'glue_1':(59,25),'shampoo':(110,23),'phillips_screwdriver':(-78,33),'flat_screwdriver':(-78,33)}
def angle(name,idx):
    az,el=ANGLE.get(name,(-65,26))
    return (az,el) if idx==0 else (az+110,65)

def view(o,tex,idx):
    az,el=np.deg2rad(angle(o['m']['name'],idx))
    cam=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
    right=np.array([-np.sin(az),np.cos(az),0.])
    axes=np.stack([right,np.cross(right,cam),cam],axis=1)
    size=720
    if o["m"]["name"]=="shampoo":
        axes=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])@axes
    v=o['v']@axes
    center=(v.min(0)+v.max(0))*.5
    span=np.ptp(v[:,:2],axis=0).max()
    screen=np.ascontiguousarray((o['t']@axes-center)*(.88*size/span)+size*.5)
    pixels=np.full((size,size,3),255,dtype=np.uint8)
    a.LIB.render(a.ptr(screen),a.ptr(o['uv']),len(screen),a.ptr(tex),tex.shape[1],tex.shape[0],a.ptr(pixels),size)
    out=io.BytesIO()
    Image.fromarray(pixels).resize((360,360),Image.Resampling.LANCZOS).save(out,format='WEBP',quality=89)
    return [round(float(span),2),base64.b64encode(out.getvalue()).decode('ascii')]

def generate(tmp):
    a.compile_lib(tmp)
    result=[]
    for source in ['obj_set','unseen_obj_set']:
        for folder in sorted((a.ASSET/source).iterdir()):
            if not folder.is_dir():continue
            o=a.mesh(folder)
            with Image.open(o['tex']) as tex:
                data=np.asarray(tex.convert('RGB'))
            entry=o['m']
            entry['views']=[view(o,data,k) for k in (0,1)]
            del data
            result.append(entry)
    return result

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        data=generate(Path(tmp))
    if len(sys.argv)>1:Path(sys.argv[1]).write_text(json.dumps(data))
    else:
        template=(a.HERE/'atlas.template').read_text()
        (a.HERE/'index.html').write_text(template.replace('/*MODELS*/',json.dumps(data,separators=(',',':'))))
