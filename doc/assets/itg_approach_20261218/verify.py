"""Validate the bundled 2026-12-18 snapshot. CPU only; no simulator or network.
A different GPU or updated raw events can legitimately change the outputs.
"""
import sys,csv,re,gzip,hashlib,ast,json,math
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import unquote,urlsplit
from html.parser import HTMLParser
D=Path(__file__).resolve().parent
root=D.parents[2]
main=D.parents[1]/'Level02_提前跟上与稳定抓取_实验复核和跨领域借鉴_20261218.md'

def table(fname):
    op=gzip.open if fname.endswith('gz') else open
    with op(D/fname,'rt',encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            assert None not in r and None not in r.values(),(fname,r)
            yield r
def get(name,**match):
    rows=[r for r in table(name+'.csv') if all(str(x)==r[k] for k,x in match.items())]
    assert len(rows)==1,(name,match,len(rows))
    return rows[0]

def audit():
    for r in table('sources.csv'):
        path=root/r['file']
        assert path.stat().st_size==int(r['bytes']) and hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256'],path
    hist=list(table('events.csv'))
    assert Counter(i['model'] for i in hist)=={'G':89,'I':102}
    assert len(list(table('training_objects.csv')))==45*191
    assert len(list(table('config_diff.csv')))==6
    for m,n,step in [('I',76.06,10320),('G',51.04,20400)]:
        rows=[i for i in hist if i['model']==m and 19200<=int(i['step'])<=21360]
        assert len(rows)==10 and all(int(i['n'])==4500 for i in rows)
        assert round(sum(float(i['total'])*10 for i in rows),2)==n
        assert int(get('window',model=m)['step_3x_50'])==step
    print('Original files, 191 training points and 8595 object rows checked')
    check={r['trial']:r for r in table('checks.csv')}
    trials=defaultdict(list)
    for r in table('trials.csv.gz'):trials[r['trial']].append((int(r['id']),r['object'],int(r['held']),int(r['lift'])))
    assert set(check)==set(trials) and len(check)==32
    assert sum(map(len,trials.values()))==32400
    for r in table('pairs.csv'):
        tag=lambda m:'{rev}-'.format(**r)+m+'{step}-{seed}-{case}'.format(**r)
        a,b=tag('G'),tag('I')
        assert check[a]['init_sha']==check[b]['init_sha']
        assert check[a]['pair_clock_sha']==check[b]['pair_clock_sha']
        assert len(trials[a])==len(trials[b])==int(r['n'])
        assert all(u[:2]==v[:2] for u,v in zip(trials[a],trials[b]))
        h=Counter((u[2],v[2]) for u,v in zip(trials[a],trials[b]))
        assert (h[1,0],h[0,1],h[1,1],h[0,0])==tuple(int(r[k]) for k in ('only_G','only_I','both','neither'))
        for m,t in [('G',a),('I',b)]:
            assert sum(x[2] for x in trials[t])==int(r[m])
            assert sum(x[3] for x in trials[t])==int(r[m+'_lift'])
            assert check[t]['max_prefix_delta'] in ('','0')
    main=get('pairs',rev='4d6083a',step=20000,seed=26517,case='natural')
    assert tuple(map(int,[main[k] for k in ('G','I','only_G','only_I','G_lift','I_lift')]))==(941,1331,55,445,958,1345)
    for t,g,i in ((5,37,4),(5.5,236,195),(6,471,532),(8,940,1329)):
        row=get('deadlines',rev='4d6083a',step=20000,seed=26517,deadline_s=t)
        assert (int(row['G']),int(row['I']))==(g,i)
    for tag,g,i in [('slow',270,656),('fast',411,629),('up',541,625),('down',234,577),
                    ('early',417,595),('mid',290,563),('near',133,401),('grip',305,381)]:
        r=get('pairs',rev='4d6083a',step=20000,seed=28181,case=tag)
        assert (int(r['G']),int(r['I']))==(g,i)
    for model,mode,cm in [('G','up',7.9),('I','up',14.7),('G','down',-5.4),('I','down',-14.6)]:
        r=get('reaction',model=model,switched=mode,tick=120,no_flag=0)
        assert int(r['n'])==900 and round(100*float(r['delta_hand_m']),1)==cm
    for key,value in [('distance',.223),('switch_ITG',.200),('switch_ONE',.187),('ITG',.386)]:
        r=get('gate',seed=31907,case='natural',subset='observed',method=key)
        assert int(r['n'])==3981 and round(float(r['mae']),3)==value
    for shape,n,v in [('can',0,45),('power_drill',54,3)]:
        r=get('nearest_objects',seed='pooled',object=shape)
        assert (int(r['n']),int(r['min_50hz_n3']),int(r['held']))==(60,n,v)
    for r in table('repeat.csv'):
        assert r['episodes']==r['n_equal_success']
    assert sum(int(r['episodes']) for r in table('repeat.csv'))==4500
    r=get('hold_sensitivity',seed=26517,criterion='slip20_angle20_width_lt99')
    assert (r['G'],r['I'])==('897','1269')
    assert sum(1 for r in table('branch_samples.csv'))==1800
    assert sum(1 for r in table('action_samples.csv.gz'))==2*7*900
    for k,search,dist in [(8,655,664),(16,640,642)]:
        for name,value in [('ITG',search),('d43',dist)]:
            assert int(get('seven_choices',k=k,key=name)['held'])==value
    assert sum(1 for r in table('closure_samples.csv.gz'))==8*900
    for model in ('G','I'):
        ref=get('closure',model=model,mode='z0',subset='all')
        for row in table('closure.csv'):
            if row['model']!=model or row['subset']!='all':continue
            assert int(row['success'])==int(ref['success'])+int(row['gained'])-int(row['lost'])
    assert sum(1 for r in table('bearing_samples.csv.gz'))==18000
    for m,r0,a0 in [('G',24.5,19.45),('I',56.6,12.09)]:
        row=get('bearing',seed=26517,mode='natural',model=m,axis=0,k=10)
        assert round(float(row['hand_fraction'])*100,1)==r0 and round(float(row['turn_deg']),2)==a0
    assert int(row['fewer_turn'])==1409
    assert int(get('bearing',seed=28181,mode='early',model='I',axis=0,k=10)['held'])==595
    with gzip.open(D/'papers.json.gz','rt') as f:assert json.load(f)
    assert sum(1 for r in table('grid_samples.csv.gz'))==54364
    for speed,counts in (('fast',(74,146,66)),('slow',(0,0,0))):
        queries=[get('crossings',group='same',case=c+'_'+speed,k=8) for c in ('slow','fast')]
        assert tuple(sum(int(row[key]) for row in queries) for key in ('back_to_infeasible','shift_gt300ms','shift_gt1s'))==counts
    for k,smooth in ((8,655),(16,643)):
        assert int(get('smooth_choices',k=k)['smooth'])==smooth
    close=defaultdict(dict)
    for item in table('closure_samples.csv.gz'):
        if item['model']=='I':close[item['id']][item['mode']]=item
    eligible=[group for group in close.values() if all(x['match']=='1' for x in group.values())]
    lost=[g for g in eligible if g['z0']['held']=='0']
    assert (len(eligible),len(lost),sum(all(z['held']=='0' for z in g.values()) for g in lost))==(852,226,198)
    assert get('closure',model='G',mode='z4',subset='all')['success']=='429'
    z4=get('closure',model='I',mode='z4',subset='all')
    assert (z4['lost'],z4['gained'],z4['matched'])==('17','17','873')
    for x in D.glob('*.py'):ast.parse(x.read_text(encoding='utf8'),filename=str(x))
    print('32 policy batches, 4 replays, 12 single-step and 6 closure interventions checked')

class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.refs=[];self.tables=0
    def handle_starttag(self,tag,attrs):
        if tag in ('img','a'):
            self.refs.extend(v for k,v in attrs if k in ('href','src'))
        if tag=='table':self.tables+=1
def documents():
    import markdown
    for path in (main,D/'README.md',D/'allinone.md'):
        s=path.read_text(encoding='utf8')
        assert '{{' not in s and chr(166) not in s and 'TODO' not in s and '暂看' not in s
        parser=Links()
        parser.feed(markdown.markdown(s,extensions=['tables','fenced_code']))
        local=external=0
        for url in parser.refs:
            u=urlsplit(url)
            if u.scheme:
                assert u.scheme in ('https','http') and u.netloc,url
                external+=1
                continue
            dest=(path.parent/unquote(u.path)).resolve() if u.path else path
            assert dest.is_file(),(path,dest)
            if u.fragment:
                txt=dest.read_text()
                if re.match('^L[0-9]+$',u.fragment):assert int(u.fragment[1:])<=len(txt.splitlines())
                else:assert ('id="'+u.fragment+'"') in txt,(path.name,url)
            local+=1
        assert parser.tables>=3
        print(path.name,parser.tables,'tables,',local,'local refs and',external,'external refs')
if __name__=='__main__':
    documents()
    audit()

