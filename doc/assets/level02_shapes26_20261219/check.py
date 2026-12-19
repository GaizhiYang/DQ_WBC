"""Check the archived study against its inputs, scores, figures and links."""
import hashlib, re
from summary import load_csv, HERE, E
from logs import SOURCE
from pathlib import Path
from PIL import Image
import numpy as np

for x in load_csv(HERE/'input_hashes.csv'):
    assert hashlib.sha256((SOURCE/x['file']).read_bytes()).hexdigest()==x['sha256']
assert len(load_csv(HERE/'curves.csv'))==429
expected={'T30000':1325,'I30000':1248,'T25000':881,'I25000':816,'N20000':1314,
          'D15000':1287,'repeat_I30000':232,'repeat_T30000':100}
rows=load_csv(HERE/'phases.csv')
assert {r['model']:int(r['success']) for r in rows if r['group']=='all'}==expected
checks=load_csv(HERE/'checks.csv')
assert all(int(r['through_scored_end'])==0 for r in checks)
assert sum(int(r['n']) for r in checks)==11440
for m in expected:
    samples=load_csv(E/(m+'.csv.gz'))
    assert len(samples)==(1040 if '25000' in m else 1560)
    assert sum(x['success']=='True' for x in samples)==expected[m]
    assert not any(x['outcome']=='physics_failed' for x in samples)
    if m in ['T30000','I30000']:
        data=dict(np.load(E/(m+'_signals.npz')))
        n=0
        for j,item in enumerate(samples):
            sl=slice(1,int(data['ends'][j])+1)
            elevated=(data['d'][sl,j]<.2)&(data['dz'][sl,j]>=.2)
            if item['hard_failure']=='True': elevated[-1]=False
            for cmd,field in [(data['cmd'][sl,j]>=0,'open_high_near10_s'),(data['cmd'][sl,j]<0,'success')]:
                hit=np.convolve((elevated&cmd).astype(int),np.ones(10),'valid').max()==10
                assert hit==(item[field]=='True' if field=='success' else bool(item[field]))
            n+=bool(item['open_high_near10_s'])
        assert n==(322 if m[0]=='I' else 0)
for f in [HERE/'README.md',HERE.parents[1]/'Level02_Shapes26_四组消融与抓取复核_20261219.md']:
    for link in re.findall(r'\]\(([^)]+)\)',f.read_text()):
        target=f.parent/link.split('#')[0]
        assert target.exists(),target
for f in HERE.glob('*.png'):
    Image.open(f).verify()
print('Verified inputs, 429 training points, 11,440 scored episodes, 30k event counts, graphics and links.')
