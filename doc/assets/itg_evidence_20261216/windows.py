"""Matched rolling snapshot windows and learning curves. Standard library plus NumPy."""
import csv,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from paired import save,HERE
def main(out):
    curves=defaultdict(dict)
    for r in csv.DictReader(open(HERE/'training.csv')):
        curves[r['run']][int(r['step'])]=r
    compact='esra_pos_nosup_compact_multi30_s44'
    plain=compact.replace('nosup_compact','nosup_noshape_compact')
    pairs=[
      ('45',24000,25440,'esra_itg_pos_shapes45_s44','gfm_ekf_shapes45_s44'),
      ('30',19200,20160,compact,plain),
      ('30_r',6480,7440,compact+'_rew',plain+'_rew'),
      ('30_r_match',19200,20160,compact,compact+'_rew'),
      ('30_legacy',25200,26400,'esra_pos_nosup_multi30_s44','ekf_gfm_multi30_s44'),
      ('30_pose',25200,26400,'esra_pos_nosup_multi30_s44','esra_6d_nosup_tcpfix_multi30_s44'),
      ('30_6d',25200,26400,'esra_6d_nosup_multi30_s44','esra_6d_nosup_noshape_multi30_s44'),
      ('30_sup',25200,26400,'esra_6d_nosup_multi30_s44','esra_full_6d_multi30_s44'),
      ('30_dq',25200,26400,'dqnet_multi30_s44_1207_21','dqnet_multi30_s44_no_vel'),
      ('30_weak',5040,6000,compact,compact.replace('nosup_compact','nosup_notrack_compact')),
      ('30_visual',3600,4560,'esra_6d_nosup_multi30_s44','esra_6d_nosup_percep_multi30_s44')]
    rows=[]
    for name,lo,hi,a,b in pairs:
        for run in (a,b):
            q=curves[run]
            ticks=np.array([i for i in q if i<=hi])
            assert ticks[0]==240 and ticks[-1]==hi and np.all(np.diff(ticks)==240)
            assert lo in ticks
            r=dict(comparison=name,run=run,lo=lo,hi=hi,nwindow=int((ticks>=lo).sum()),ncurve=len(ticks))
            for key in ('rolling','macro','hard8','other','priv_nonneg','tau_mean','entropy','value_ev','scale_reward'):
                vals=np.array([float(q[i][key] or 'nan') for i in ticks])
                window=vals[ticks>=lo]
                r[key]=window.mean() if np.isfinite(window).all() else ''
                if key in ('rolling','macro','hard8','other'):
                    r['auc_'+key]=np.trapz(vals,ticks)/(hi-240) if np.isfinite(vals).all() else ''
                    for target in (.8,.9):
                        above=(vals>=target).astype(int)
                        for n in (1,3):
                            h=np.flatnonzero(np.convolve(above,np.ones(n),mode='valid')>=n)
                            r[key+'_first'+str(int(target*100))+'x'+str(n)]=ticks[h[0]] if len(h) else ''
            rows.append(r)
    save(out/'windows.csv',rows)
    for r in rows:
        print(r['comparison'],r['run'],*[round(r[k]*100,2) if r[k]!='' else '-' for k in ('rolling','macro','hard8','other','auc_macro','auc_hard8')],
               't80',r['rolling_first80x3'],'t90',r['rolling_first90x3'])
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
