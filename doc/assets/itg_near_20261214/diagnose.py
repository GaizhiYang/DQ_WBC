"""Analyse one-wave frozen replays. Input dirs must contain episodes.csv and trace_0.npz."""
import csv
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'itg_weights_20261214'))
from logs import HARD


def check(path):
    with (path/'episodes.csv').open() as fp:
        rows=sorted(csv.DictReader(fp),key=lambda r:int(r['env_id']))
    with np.load(path/'trace_0.npz') as z:
        x=z['x']
        live,lift,close=z['flags'].transpose(2,0,1)
        dt=z['dt']
    names=np.array([r['object'] for r in rows])
    hard=np.isin(names,HARD)
    success=np.array([r['success']=='True' for r in rows])
    lifted=lift.any(0)
    onset=close.any(0)
    assert [int(r['env_id']) for r in rows]==list(range(len(rows)))
    assert np.array_equal(live.sum(0),[int(r['steps']) for r in rows])
    assert np.array_equal(lifted,[r['ever_lifted']=='True' for r in rows])
    assert np.array_equal(onset,[r['closure_found']=='True' for r in rows])
    assert np.all(lifted[success])
    miss=~success&onset&~lifted
    print(path.name,'successes / episodes',success.sum(),len(success),'hard 8', success[hard].sum(),hard.sum(),
          'other 22',success[~hard].sum(),(~hard).sum())
    print('failures: no near closure or lift, close without lift, lifted then failed',
          (~success&~onset&~lifted).sum(),miss.sum(),(~success&lifted).sum())
    # The closure is detected post-action. Measure predictors at the state BEFORE the action.
    t,j=np.where(close)
    assert len(j)==onset.sum() and np.all(t>0)
    for idx,label in ((18,'EE origin distance (mm)'),(17,'tau (ms)')):
        y=x[t,j,idx]*1000
        ref=success[j]
        fails=miss[j]
        objects=names[j]
        gaps=[y[i]-np.median(y[ref&(objects==objects[i])]) for i in np.flatnonzero(fails)
              if np.any(ref&(objects==objects[i]))]
        print(label,'success median, miss median, median within-object difference, above median / matched',
              *[round(float(v),2) for v in (np.median(y[ref]),np.median(y[fails]),np.median(gaps))],
              int((np.array(gaps)>0).sum()),len(gaps))
    return names,success,x[0,:,10:13],dt


def pair(a,b):
    assert np.array_equal(a[0],b[0])
    n=min(len(a[3]),len(b[3]))
    print('equal dt prefix',np.array_equal(a[3][:n],b[3][:n]),
          'initial object xyz >1 mm',int((np.linalg.norm(a[2]-b[2],axis=-1)>.001).sum()))
    print('first-only, second-only, both successes',
          (a[1]&~b[1]).sum(), (b[1]&~a[1]).sum(),(a[1]&b[1]).sum())


if __name__=='__main__':
    for folder in map(Path,sys.argv[1:]):
        print('----',folder.name)
        off=check(folder/'off')
        on=check(folder/'on')
        pair(off,on)
        if (folder/'defer'/'defer.txt').is_file():
            trial=check(folder/'defer')
            pair(on,trial)
            selected=np.loadtxt(folder/'defer'/'defer.txt')>=0
            for group in (selected,~selected):
                print('deferral arm' if group is selected else 'no deferral',
                      'n, baseline wins, trial wins, gain, loss',group.sum(),
                      on[1][group].sum(),trial[1][group].sum(),(group&~on[1]&trial[1]).sum(),
                      (group&on[1]&~trial[1]).sum())
