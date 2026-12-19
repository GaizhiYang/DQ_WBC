"""Audit the exported summary tables and figures for this run."""
from stats import *
from PIL import Image

d={f.name.split('.')[0]:read(f) for f in G.glob('*.csv.gz')}
assert len(d)==11
assert len(read(H/'hulls.csv'))==26
assert sum(len(d[m]) for m in (*TRIALS,'random','across','along'))==9336
assert all(d['T30000'][j]['ok']==x['ok'] for j,x in enumerate(d['random']))
r=[x for x in d['random'] if x['object'] in HARD]
assert len(r)==360 and all(x['first_near_s'] for x in r)
assert count(r)==154 and count(r,'lifted')==170
for x in read(H/'rotate90.csv'):
    assert int(x['n'])==216 and int(x['a_only'])+int(x['both'])==int(x['a'])
    assert int(x['b_only'])+int(x['both'])==int(x['b'])
    assert sum(int(x[k]) for k in ('a_only','b_only','both','neither'))==216
for mode,total,collisions in [('offset',737,39),('across',106,482),('along',79,501)]:
    assert count(d[mode])==total
    assert sum(x['outcome']=='chassis_collision' for x in d[mode])==collisions
    assert all(a['init_hash']==b['init_hash'] for a,b in zip(d['offset'],d[mode]))
for doc in [H/'README.md',H.parents[1]/'Level02_Shapes26_难物体失败原因与下一步_20261219.md']:
    for x in re.findall(r'\]\(([^)]+)\)',doc.read_text()):
        assert (doc.parent/x.split('#')[0]).exists(),x
for f in ['turn.png','heat.png']:
    Image.open(H/f).verify()
print('Checked 9,336 replay/grid/probe trials, natural episode outcomes, pair counts, intervention starts, graphics and links.')
