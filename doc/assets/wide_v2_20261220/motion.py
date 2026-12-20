"""Measure true TCP/object motion around a close command, using only shared events."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
runs={k:pd.read_csv(HERE/(k+'.csv.gz')) for k in ['wide','aligned','current']}


def measure(root,model):
    df=runs[model]
    arr=np.load(root/model/'traces.npz')
    lo=arr['lo']
    t=arr['ticks']*arr['dt']
    assert np.isclose(arr['dt'],.02)
    action=np.array([arr['ticks'][np.abs(t-v).argmin()-1] if np.isfinite(v) else -1
                     for v in df.closure_s])
    # Last physics sample before the close command is t=0.
    end=arr['ticks'][df.steps]
    data={}
    for label in ['boxes','drill','bottles','time']:
        if model=='aligned' and label=='time' or model=='current' and label!='time':continue
        if label=='time':
            match=runs['wide'].closure_found & runs['current'].closure_found
            interval=np.arange(-50,1)
        else:
            names={'boxes':['sugar_box','lipton_tea'],'drill':['power_drill'],
                   'bottles':['bleach_cleanser','blue_moon','magic_clean']}[label]
            match=(runs['wide'].closure_found & runs['aligned'].closure_found & df.object.isin(names))
            interval=np.arange(-25,26)
        ids=np.flatnonzero(match & (action+interval[0]>=1) & (end>=action+interval[-1]))
        data[label]=(ids,interval,lo[action[ids,None]+interval-1,ids[:,None]])
    return data


if __name__=='__main__':
    s={k:measure(Path(sys.argv[1]),k) for k in runs}
    records=[]
    for group in ['boxes','drill','bottles','time']:
        models=['wide','current' if group=='time' else 'aligned']
        common=np.intersect1d(*(s[m][group][0] for m in models))
        for model in models:
            ids,interval,frames=s[model][group]
            v=frames[np.isin(ids,common)]
            dt=.02
            dif=v[:,:,:3]-v[:,:,7:10]
            vals={'height':(v[:,:,2]-runs[model].height.to_numpy()[common,None])*1000,
                  'xy':np.linalg.norm(dif[:,:,:2],axis=-1)*100,
                  'gap':v[:,:,14]*1000,
                  'bilateral':(v[:,:,15:17]>.15).all(-1).mean(0)*100,
                  'dz':(v[:,:,2]-v[:,interval==0,2])*1000,
                  'speed':np.linalg.norm(dif[:,5:]-dif[:,:-5],axis=-1)/(dt*5)}
            for k,x in vals.items():
                series=np.median(x,axis=0) if x.ndim==2 else x
                for tick,val in zip(interval[-len(series):],series):
                    records.append(dict(group=group,model=model,metric=k,n=len(common),ms=tick*20,value=val))
    pd.DataFrame(records).to_csv(HERE/'motion.csv',index=False,float_format='%.6g')

