"""Probe point guidance at the last observation BEFORE the first action entering POST."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent

def extract(folder):
    data=[]
    for ck in (15000,30000):
        p=folder/str(ck)
        df=pd.read_csv(p/'episodes.csv').sort_values('env_id').reset_index(drop=True)
        with np.load(p/'traces.npz') as z:
            h,g,names=z['h'],z['g'],z['names']
        with np.load(p/'turn.npz') as z:
            mode=z['mode']
            choice=z['choice']
        change=(mode[:-1]!=31)&(mode[1:]==31)&(np.arange(1,len(mode))[:,None]<df.steps.to_numpy())
        j=np.flatnonzero(change.any(0))
        row=change.argmax(0)[j]
        bank=g[j%len(names)]
        assert np.array_equal(names[j%len(names)],df.object.to_numpy()[j])
        frame=h[row,j]
        inv=Rotation.from_quat(frame[:,6:10]).inv()
        pos=inv.apply(frame[:,:3]-frame[:,3:6])
        rot=(inv*Rotation.from_quat(frame[:,40:44])).as_matrix()
        dist=np.linalg.norm(pos[:,None]-bank[:,:,:3,3],axis=2)
        sel=choice[row,j]%30
        # Compare both jaw endpoints at a common 3 cm lever arm, permitting finger exchange.
        alignment=np.absolute((rot[:,None,:,1]*bank[:,:,:3,1]).sum(2)).clip(0,1)
        endpoints=np.sqrt(dist**2+2*.03**2*(1-alignment))
        tab=df.loc[j,['object','env_id','success']].copy()
        tab['checkpoint']=ck
        tab['origin']=np.linalg.norm(pos,axis=1)
        tab['nearest']=dist.min(1)
        tab['selected']=dist[np.arange(len(j)),sel]
        tab['jaw_pair']=endpoints.min(1)
        data.append(tab)
    pd.concat(data).to_csv(HERE/'before.csv',index=False,float_format='%.9g')


def compare():
    d=pd.read_csv(HERE/'before.csv')
    result=[]
    for ck,df in d.groupby('checkpoint'):
        pair=df[df.success].merge(df[~df.success],on='object',suffixes=('_w','_l'))
        for m in ['origin','nearest','selected','jaw_pair']:
            diff=pair[m+'_l']-pair[m+'_w']
            obj=((np.sign(diff)+1)/2).groupby(pair.object).mean().to_numpy()
            ci=np.quantile(np.random.default_rng(44).choice(obj,(10000,len(obj))).mean(1),[.025,.975])
            result.append([ck,m,len(df),len(obj),len(pair),100*obj.mean(),*list(100*ci)])
    out=pd.DataFrame(result,columns=['checkpoint','metric','eligible','objects','pairs','pct','lo','hi'])
    out.to_csv(HERE/'before_summary.csv',index=False,float_format='%.3f')
    print(out.round(1).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path)
    args=parser.parse_args()
    if args.raw:
        extract(args.raw)
    compare()
