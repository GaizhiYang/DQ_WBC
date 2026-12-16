"""Independent rest-orientation audit. Transform convention: object xyzw -> world.
This checks geometric consistency of saved features, not collision-free reachability.
"""
from pathlib import Path
import sys,hashlib,json
import yaml,numpy as np
from scipy.spatial.transform import Rotation
from paired import HERE,save,read,col,RAW
from collect import BASE45,NAMES
def main(out):
    run=BASE45/NAMES['I45']
    cfg=yaml.safe_load((run/json.loads((run/'teacher_run.json').read_text())['config_file']).read_text())
    objects=cfg['env']['asset']['asset_multi']
    bank=HERE.parents[2]/'DQ_high-level'/cfg['env']['asset']['shapeBank']
    assert hashlib.sha256(bank.read_bytes()).hexdigest()=='e49431b9ddd67128382eca39ea78f1dc045b32ed7d56ca8da96953b102e69540'
    z=np.load(bank,allow_pickle=False)
    tables={(g,n):read(g,n) for g in ('v1','speed45_still','speed45_standard') for n in ('I45','C45')
            if (RAW/g/(n+'.csv.gz')).exists()}
    results=[]
    for name,v in objects.items():
        raw=z['grasp/'+name]
        assert raw.shape==(30,4,4) and np.isfinite(raw).all()
        assert z['feature/'+name].shape==(1,1024)
        world=Rotation.from_quat(v['orientation']).as_matrix() @ raw[:,:3,:]
        dz=world[:,2,2]
        height=v['height']+world[:,2,3]
        new='width/'+name in z
        r=dict(object=name,bank='geometry' if new else 'retained',asset_source=v.get('source','obj_set'),
               down=int((dz<0).sum()),up=int((dz>0).sum()),median_approach_z=np.median(dz),
               object_origin_mm=v['height']*1000,median_center_mm=np.median(height)*1000,
               min_center_mm=np.min(height)*1000,max_center_mm=np.max(height)*1000,
               min_width_mm='',median_width_mm='',max_width_mm='')
        if new:
            widths=z['width/'+name]*1000
            r.update(min_width_mm=widths.min(),median_width_mm=np.median(widths),max_width_mm=widths.max())
        for (g,n),d in tables.items():
            key=g+'_'+n+'_'
            select=d['obj']==name
            r.update({key+'N':select.sum(),key+'hold':d['s'][select].sum(),key+'lift':d['l'][select].sum(),
                      key+'marker':d['c'][select].sum()})
            for k in ['pre_distance_m','pre_width_m','post_width_m','closure_rel_speed_mps','pre_rel_mps','closure_candidate_m']:
                if k in d['r'][0] and d['c'][select].any():r[key+k]=np.nanmedian(col(d['r'],k)[select])
        results.append(r)
    for bank in ['geometry','retained']:
        pick=[r for r in results if r['bank']==bank]
        print(bank,len(pick),'down/up',*[sum(r[k] for r in pick) for k in ['down','up']])
    save(out/'candidates.csv',results)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
