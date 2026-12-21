"""Compare the measured TCP and object frame before the first near-object close command."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
def analyse(run):
    z=np.load(run/'traces.npz')
    h,t,g=z['h'],z['ticks']*float(z['dt']),z['g']
    df=pd.read_csv(HERE/(run.name+'.csv.gz')).sort_values('env_id')
    c=df[df.closure_found].copy()
    ids=c.env_id.to_numpy()
    pre=abs(t[:,None]-c.close_time.to_numpy()[None]).argmin(0)
    np.testing.assert_allclose(t[pre+1],c.closure_s,atol=1e-5)
    v=h[pre,ids]
    obj=Rotation.from_quat(v[:,6:10]).as_matrix()
    tcp=Rotation.from_quat(v[:,40:44]).as_matrix()
    local=obj.transpose(0,2,1)@tcp
    rel=np.einsum('nji,nj->ni',obj,v[:,:3]-v[:,3:6])
    jaw=local[:,:,1]
    c['short_deg']=np.where(c.object=='sugar_box',np.degrees(np.arccos(abs(jaw[:,2]))),
                        np.where(c.object=='lipton_tea',np.degrees(np.arccos(abs(jaw[:,1]))),np.nan))
    c['jaw_vertical_deg']=np.degrees(np.arccos(abs(tcp[:,2,1])))
    c['tcp_height_cm']=100*(v[:,2]-z['height'][ids])
    c['radial_cm']=100*np.linalg.norm((v[:,:3]-v[:,3:6])[:,:2],axis=1)
    cand=g[ids%len(g),:,:3,3]
    c['nearest_cm']=100*np.linalg.norm(cand-rel[:,None],axis=2).min(1)
    c['object_tilt_deg']=np.degrees(np.arccos(np.clip((obj[:,2]*Rotation.from_quat(h[0,ids,6:10]).as_matrix()[:,2]).sum(1),-1,1)))
    c['model']=run.name[:5]
    return c[['object','model','slot','success','ever_lifted','outcome','down','short_deg','jaw_vertical_deg','tcp_height_cm',
              'radial_cm','nearest_cm','object_tilt_deg','closure_rel_speed_mps','base_x','any_close_deg','wheel_ms']]

def main(root):
    frames=[]
    for n in (26,19):
        paths=[root/f'{m}3_30_{n}' for m in 'wa']
        a,b=[np.load(p/'traces.npz')['ticks'] for p in paths]
        k=min(len(a),len(b))
        np.testing.assert_array_equal(a[:k],b[:k])
        frames.extend(analyse(p) for p in paths)
    df=pd.concat(frames)
    df.to_csv(HERE/'closure.csv.gz',index=False,float_format='%.7g')
    for group in [['sugar_box','lipton_tea'],['grey_plate','square_plate_1'],['can'],['book_holder_3'],['magic_clean','blue_moon','bleach_cleanser']]:
        print(group)
        for model,x in df[df.object.isin(group)].groupby('model'):
            print(model,len(x),x.success.sum(),x.ever_lifted.sum(),x.outcome.value_counts().to_dict(),
                  x.iloc[:,6:14].median().round(2).to_list(),(x.short_deg<20).sum())
if __name__=='__main__': main(Path(sys.argv[1]))
