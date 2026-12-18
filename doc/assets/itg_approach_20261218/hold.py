"""Sensitivity of the reported hold proxy to actual gripper motion.
Compute the last 10 high-level samples only on successes; include failures in
all success-rate denominators. Angles and distances relative to the moving hand.
"""
import sys,os,csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from analyse import D,output,MAIN,load,bootstrap
from extract import save,norm
from collections import Counter

def build(root):
    bank=np.load(D.parents[2]/'DQ_high-level/data/asset/d1_shapes/inputs_v1.npz')
    rows=[]
    for p in sorted(root.glob(MAIN+'-?20000-*-natural/pass')):
        path=p.parent
        _,model,seed,_=path.name.split('-')
        with (path/'episodes.csv').open() as f:
            content=sorted(csv.DictReader(f),key=lambda r:int(r['env_id']))
        z=np.load(path/'wave0.npz');high=z['high'];low=z['low'];t=z['t']
        gs=np.load(path/'grasps.npy')
        assert all(np.allclose(gs[k],bank['grasp/'+content[k]['object']][:,:3,3]) for k in range(45))
        rows0=[r for r in content if r['success']=='True']
        idx=np.array([int(r['env_id']) for r in rows0])
        end=np.array([int(r['steps']) for r in rows0])
        r=end[:,None]-np.arange(9,-1,-1)[None,:]
        assert (r>0).all()
        a=high[r,idx[:,None]].astype(float); n=len(idx)
        assert np.all(a[:,:,42]<0) and np.all(a[:,:,47]<.2)
        e=Rotation.from_quat(a[:,:,6:10].reshape(-1,4))
        o=Rotation.from_quat(a[:,:,13:17].reshape(-1,4))
        delta=a[:,:,10:13]-a[:,:,:3]
        # Translation is the object origin measured in the hand's frame.
        objlocal=e.inv().apply(delta.reshape(-1,3)).reshape(n,10,3)
        eelocal=o.inv().apply(-delta.reshape(-1,3)).reshape(n,10,3)
        orien=(e.inv()*o).as_quat().reshape(n,10,4)
        angle=np.rad2deg(2*np.arccos(np.minimum(1.,np.abs(np.sum(orien*orien[:,0:1],-1)))))
        shift=norm(objlocal-objlocal[:,0:1])
        aperture=(a[:,:,45]-a[:,:,46])*1000
        close_width=(a[:,:,42]+1)*50
        contact=low[t[r]-1,idx[:,None],6:8]
        assert np.allclose(aperture,1000*low[t[r]-1,idx[:,None],8],atol=1.e-4)
        # Use shape coordinates on the archived candidates for coverage checks.
        d=norm(eelocal[:,:,None,:]-gs[idx%45][:,None,:,:]).min(2)
        for j,i in enumerate(idx):
            name=rows0[j]['object'];key='width/'+name
            rad=norm(gs[i%45,:,:2])*1000
            w=bank[key]*1000 if key in bank else np.array([np.nan])
            rows.append(dict(model=model[0],seed=seed,id=i,object=name,
                             bank_rmax_mm=rad.max(),bank_wmin_mm=w.min(),bank_wmax_mm=w.max(),
                             elapsed_hold=.02*(t[end[j]]-t[r[j,0]]),phi_deg=angle[j].max(),slip_mm=shift[j].max()*1000,
                             peak_gap_mm=aperture[j].max(),min_gap_mm=aperture[j].min(),end_gap_mm=aperture[j,-1],
                             end_target_mm=close_width[j,-1],end_radius_mm=norm(eelocal[j,-1,:2])*1000,
                             end_nearest_mm=d[j,-1]*1000,object_rise_mm=1000*(a[j,-1,12]-high[0,i,12]),
                             fingers_both_above1=(contact[j].min(-1)>1.).sum(),fingers_end=contact[j,-1].min()))
    save(D/'held_samples.csv.gz',rows)
def summarize():
    samples=np.genfromtxt(D/'held_samples.csv.gz',delimiter=',',names=True,encoding='utf8',dtype=None)
    with (D/'objects.csv').open() as f:
        data=list(csv.DictReader(f))
    results=[];detail=[]
    for seed in sorted(set(samples['seed'])):
        eligible=[r for r in data if r['rev']==MAIN and int(r['seed'])==seed]
        names=sorted(i['object'] for i in eligible)
        assert len(names)==45
        counts=np.array([int(i['n']) for i in eligible])
        assert counts.min()==counts.max()
        n=counts[0]
        for m in ('G','I'):
            a=samples[(samples['seed']==seed)&(samples['model']==m)]
            for tag in ['all']+names:
                x=a if tag=='all' else a[a['object']==tag]
                assert len(x)==sum(int(i[m]) for i in eligible if tag=='all' or tag==i['object'])
                record=dict(seed=seed,model=m,object=tag,n=n*(45 if tag=='all' else 1),held=len(x))
                if len(x):
                    for key in ['slip_mm','phi_deg','end_gap_mm','end_target_mm','end_radius_mm',
                                'end_nearest_mm','object_rise_mm','fingers_both_above1','elapsed_hold']:
                        record[key+'_md']=np.median(x[key])
                    record.update(width99=(x['end_gap_mm']>=99).sum(),width99_all10=(x['min_gap_mm']>=99).sum(),
                                  slip20=(x['slip_mm']>20).sum(),drift20deg=(x['phi_deg']>20).sum(),
                                  both_end1=(x['fingers_end']>1).sum(),both_8of10=(x['fingers_both_above1']>=8).sum())
                    if tag!='all':
                        record.update({k:x[k][0] for k in ['bank_rmax_mm','bank_wmin_mm','bank_wmax_mm']})
                detail.append(record)
        for label,checker in [('hold',lambda x:x['id']>=0),
                     ('slip10',lambda x:x['slip_mm']<=10),('slip20',lambda x:x['slip_mm']<=20),
                     ('slip30',lambda x:x['slip_mm']<=30),
                     ('slip20_angle20',lambda x:(x['slip_mm']<=20)&(x['phi_deg']<=20)),
                     ('width_lt99',lambda x:x['end_gap_mm']<99),
                     ('both_8of10',lambda x:x['fingers_both_above1']>=8),
                     ('slip20_angle20_width_lt99',lambda x:(x['slip_mm']<=20)&(x['phi_deg']<=20)&(x['end_gap_mm']<99)),
                     ('no_can',lambda x:x['object']!='can')]:
            x=samples[samples['seed']==seed]
            f=checker(x)
            shape=np.array([k for k in names if label!='no_can' or k!='can'])
            r=dict(seed=seed,criterion=label,n=n*len(shape))
            arr=[]
            for m in ('G','I'):
                c=Counter(x['object'][f&(x['model']==m)])
                values=np.array([c[k] for k in shape])
                arr.append(values/n);r[m]=values.sum();r[m+'_pct']=values.sum()*100/r['n']
            r['delta_pp']=np.mean(arr[1]-arr[0])*100
            r.update(bootstrap(arr[1]-arr[0],shape))
            results.append(r)
    output('hold_sensitivity.csv',results);output('held_objects.csv',detail)
if __name__=='__main__':
    if len(sys.argv)>1:
        assert sys.argv[1]=='--build'
        build(Path(sys.argv[2]))
    summarize()

