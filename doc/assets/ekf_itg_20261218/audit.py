"""Flag alignment, reproducible weights and a short-window APPE-style check.
For the search check the reference uses the *same* T, but positions are read
back from the recorded 50 Hz trace. This is not an execution success metric.
"""
import sys, re, csv, os, hashlib, json
from pathlib import Path
import numpy as np,torch
from replay import records,write_csv,CHECK,root
from gate import TRAIN
def audit(p,dest):
    rows=[]
    for path in sorted(p.glob('*-12-*')):
        if not (path/'pass').is_file():continue
        rec=records(path)
        ck=CHECK[path.name.split('-')[0]][1]
        raw=Path(str(path)+'.log').read_text()
        flags=re.findall(r'env_step=(\d+) failed=(\d+) env=\[([0-9, ]+)\]',raw)
        seen=[]
        for step,num,list_ids in flags:
            indices=[int(v) for v in list_ids.split(',')]
            assert len(indices)==int(num)
            seen.extend(int(step)-ck-int(rec[e]['steps']) for e in indices)
        rows.append(dict(run=path.name,n=len(rec),ok=sum(r['success']=='True' for r in rec),
                    outcome_physics_failed=sum(r['outcome']=='physics_failed' for r in rec),flagged=len(seen),
                    before_end=sum(t<0 for t in seen),at_boundary=sum(t==0 for t in seen),
                    after_end=sum(t>0 for t in seen),min_delta=min(seen) if seen else ''))
    write_csv(dest/'runs.csv',rows)
    hashes=[]
    for key,(name,k) in CHECK.items():
        d=root/'DQ_high-level/DQ_teacher/d1-piper-pick-shapes-ekf'/name
        for f in (d/'checkpoints'/('agent_%d.pt'%k),d/'teacher_run.json'):
            h=hashlib.sha256()
            with f.open('rb') as r:
                for s in iter(lambda:r.read(2**20),b''):h.update(s)
            hashes.append(dict(label=key,path=str(f.relative_to(root)),sha256=h.hexdigest()))
    write_csv(dest/'weights.csv',hashes)
    print('runs, flags, before, boundary, failed',len(rows),*[sum(r[k] for r in rows) for k in ('flagged','before_end','at_boundary','outcome_physics_failed')])
def search(p,dest):
    rows=[]
    for case in TRAIN:
        pool=[]
        for seed in [38137,38189]:
            path=p/(case+'-'+str(seed)+'-12-read')
            with np.load(path/'window000.npz') as obs:
                v=obs['known'].all(1)
                with np.load(path/'diag.npz') as di:
                    m0=obs['h']-di['t0'][:,None]
                block={k:obs[k][v] for k in ('m_priv','m_cv','m_fast','m_gt','m_ekf','k','e')}
                block.update(m_current=m0[v],seed=np.full(v.sum(),seed))
                pool.append(block)
        z={k:np.concatenate([d[k] for d in pool]) for k in pool[0]}
        def first(name):
            m=z['m_'+name]
            return (m<0).cumprod(axis=-1).sum(1)
        y=first('gt')
        masks={'all':y>=0,'crossing':y<3,'change':np.isin(z['k'],[9,10,17,18])}
        for label,mask in masks.items():
            if label=='change' and case!='w2-switch':continue
            for method in ('current','priv','ekf','cv','fast'):
                a=first(method)[mask];b=y[mask]
                rows.append(dict(case=case,subset=label,method=method,n=len(a),valid_true=(b<3).sum(),
                     error_pct=100*(a!=b).mean(),early=(a<b).sum(),late=(a>b).sum()))
    write_csv(dest/'search_replay.csv',rows)
if __name__=='__main__':
    base,dest=map(Path,sys.argv[1:3])
    audit(base,dest);search(base,dest)
