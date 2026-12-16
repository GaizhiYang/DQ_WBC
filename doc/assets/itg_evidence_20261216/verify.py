"""Archive QA and independent totals. Python standard library, no simulator."""
import argparse,csv,gzip,json,math,hashlib,sys
from pathlib import Path
from collect import ROOT,HERE,hashfile
def read(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def tables():
    expected={(r['group'],r['model']):r for r in read(HERE/'totals.csv') if r['subset']=='all'}
    for r in read(HERE/'transfer_totals.csv'):
        if r['subset']=='all':expected['transfer',r['case']]=r
    protocol={(r['group'],r['model']):r for r in read(HERE/'study_protocol.csv')}
    random={(r['model'],r['arm']):r for r in read(HERE/'trial_totals.csv') if r['subset']=='all'}
    receipt={r['model']:r for r in read(HERE/'trial_receipts.csv')}
    effects={r['model']:r for r in read(HERE/'trial_effects.csv') if r['subset']=='all' and r['outcome']=='final'}
    fixture={(z['mode'],z['model'],z['object'],z['variant'],z['mass_g']):z for z in read(HERE/'fixture_totals.csv') if z['subset']=='all'}
    assert len(fixture)==128
    frc={(r['mode'],r['model']):r for r in read(HERE/'fixture_receipts.csv')}
    nnew=0;ngroup=0;nall=0;ntrial=0;nfix=0
    for file in sorted((HERE/'raw').glob('*/*.csv.gz')):
        group,who=file.parent.name,file.name[:-7]
        data=gzip.open(file,'rb').read()
        raw=hashlib.sha256(data).hexdigest()
        rows=list(csv.DictReader(data.decode().splitlines()))
        assert len(set((r['env_id'],r['wave']) for r in rows))==len(rows)
        counts={}
        for r in rows:
            counts[r['object']]=counts.get(r['object'],0)+1
        assert len(set(counts.values()))==1
        ok=[r for r in rows if r['outcome']=='success']
        assert all((r['success']=='True')==(r['outcome']=='success') for r in rows)
        nall+=len(rows)
        if group!='legacy':
            mf=json.loads(gzip.open(file.with_name(who+'.metadata.json.gz'),'rt').read())
            assert mf['raw_sha256']==raw
        if group.startswith('fixture_'):
            mode=group.split('_',1)[1]
            assert len(rows)==2016 and int(frc[mode,who]['s'])==len(ok)
            assert mf['inertia_sha256']==hashfile(file.with_name(who+'.inertia.npz'))
            assert frc[mode,who]['raw_sha256']==raw
            groups={}
            for r in rows:
                assert r['mode']==mode and abs(float(r['read_mass_kg'])*1000-int(r['mass_g']))<.001
                groups.setdefault((mode,who,r['object'],r['variant'],r['mass_g']),[]).append(r)
            assert len(groups)==32
            for k,z in groups.items():
                ref=fixture[k]
                assert int(ref['n'])==len(z)==(126 if ref['variant']=='saved' else 42)
                assert int(ref['S'])==sum(q['success']=='True' for q in z)
                assert int(ref['by6'])==sum(q['success']=='True' and float(q['seconds'])<=6.000001 for q in z)
                assert int(ref['lift'])==sum(q['ever_lifted']=='True' for q in z)
                assert len(set(q['env_id'] for q in z))*3==len(z)
            nfix+=len(rows)
        if group=='trial':
            assert len(rows)==4320 and int(receipt[who]['s'])==len(ok) and receipt[who]['raw_sha256']==raw
            ntrial+=len(rows)
            for name,value in [('original','0'),('wait','1')]:
                z=[r for r in rows if r['random_wait']==value]
                q=random[who,name]
                assert len(z)==int(q['n'])==2160
                assert sum(r['success']=='True' for r in z)==int(q['S'])
                assert sum(int(r['fired']) for r in z)==int(q['fired'])
                assert all((r['acted']=='1')==(r['fired']=='1' and value=='1') for r in z)
                blocks={}
                for r in z:
                    k=(r['object'],r['wave'])
                    blocks[k]=blocks.get(k,0)+1
                assert len(blocks)==180 and set(blocks.values())=={12}
                for d in [4.5,6]:
                    assert sum(r['success']=='True' and float(r['seconds'])<=d+1.e-6 for r in z)==int(q['by'+str(d)])
            change=int(random[who,'wait']['S'])-int(random[who,'original']['S'])
            assert change==int(effects[who]['delta'])
            assert abs(change/21.6-float(effects[who]['delta_pp']))<1.e-9
        if (group,who) in protocol:
            ref=protocol[group,who]
            assert len(ok)==int(ref['success']) and raw==ref['raw_sha256']
            nnew+=len(rows);ngroup+=1
        if (group,who) in expected:
            q=expected[group,who]
            assert int(q['n'])==len(rows) and int(q['S'])==len(ok)
            for d in [4.5,5,6,8]:
                assert sum(float(r['seconds'])<=d+1.e-6 for r in ok)==int(q['by'+str(d)])
            assert abs(sum(.99**(int(r['steps'])-1) for r in ok)/len(rows)-float(q['G99']))<1.e-10
            assert abs(8.-sum(max(0.,8.-float(r['seconds'])) for r in ok)/len(rows)-float(q['E8']))<1.e-9
            assert sum(int(q[k]) for k in 'SFCL')==len(rows)
    assert (nnew,ngroup,ntrial,nfix,nall)==(54720,38,8640,8064,93504),(nnew,ngroup,ntrial,nfix,nall)
    for r in read(HERE/'closure_sweep.csv'):
        assert sum(int(r[k]) for k in ['inside_at_either','clear_along_close','unknown'])==int(r['n'])
    assert len(read(HERE/'table_clearance_poses.csv'))==15360
    smoke=json.loads((HERE/'smoke_receipt.txt').read_text())
    assert smoke['step']==24 and smoke['episodes']==45 and smoke['success']==0
    assert smoke['eval']['scalers_unchanged'] and all(math.isfinite(x) for x in smoke['scalars'].values())
    assert all(z['exit_code']==0 for z in smoke['logs'].values())
    assert len(read(HERE/'catalog.csv'))==19
    assert len(read(HERE/'training.csv'))==2228 and len(read(HERE/'reach.csv'))==176
    assert len(read(HERE/'recipes.csv'))==21
    tests=read(HERE/'kernel_checks.csv')
    assert len(tests)==8 and all(int(r['n'])==11341 and float(r['max_error_s'])<1.e-6 for r in tests)
    for ln in ((HERE/'heldout_design.txt').read_text()+'\n'+(HERE/'trial_pre.sha').read_text()+'\n'+(HERE/'fixture_pre.sha').read_text()+'\n'+(HERE/'branch_pre.sha').read_text()).splitlines():
        if '  ' in ln and len(ln.split('  ')[0])==64:
            sig,name=ln.split('  ')
            assert hashfile(HERE/name)==sig
    print('Archive OK,',nnew+ntrial+nfix,'new episodes and',nall,'total archived episode rows. Separate smoke receipt verified.')
def sources():
    expected={r['file']:r['sha256'] for r in read(HERE/'sources.csv')}
    for f in (HERE/'raw').glob('*/*.metadata.json.gz'):
        a=json.loads(gzip.open(f,'rt').read())
        expected[a['checkpoint_path']]=a['checkpoint_sha256']
        if 'other' in a['metadata']: expected[a['metadata']['other']]=a['metadata']['other_sha256']
    if (HERE/'dependencies.csv').exists():
        expected.update({r['file']:r['sha256'] for r in read(HERE/'dependencies.csv')})
    expected.update(json.loads((HERE/'smoke_receipt.txt').read_text())['source_sha256'])
    expected.update({r['file']:r['sha256'] for r in read(HERE/'clearance_sources.csv')})
    failed=[s for s,v in expected.items() if not (ROOT/s).is_file() or hashfile(ROOT/s)!=v]
    if failed:raise RuntimeError('Missing or updated sources: '+str(failed))
    print('Verified',len(expected),'source files and checkpoints')
def compare(out):
    files=list(out.glob('*.csv'))
    if not files:raise ValueError('No recomputed tables')
    exact=0
    for f in sorted(files):
        ref=HERE/f.name
        if f.read_bytes()==ref.read_bytes():
            exact+=1
            continue
        a,b=read(ref),read(f)
        if len(a)!=len(b):raise AssertionError((f.name,len(a),len(b)))
        for i,(r,s) in enumerate(zip(a,b)):
            if r.keys()!=s.keys():raise AssertionError((f.name,'column names'))
            for k,v in r.items():
                if v==s[k]:continue
                try:close=math.isclose(float(v),float(s[k]),abs_tol=2.e-7,rel_tol=1.e-6)
                except ValueError:close=False
                if not close:raise AssertionError((f.name,i+2,k,v,s[k]))
    print('Recomputed',len(files),'tables within tolerance,',exact,'byte-identical')
if __name__=='__main__':
    if not __debug__:raise ValueError('Use Python without -O')
    p=argparse.ArgumentParser()
    p.add_argument('--sources',action='store_true')
    p.add_argument('--tables',action='store_true')
    p.add_argument('--compare',type=Path)
    args=p.parse_args()
    if args.tables:tables()
    if args.sources:sources()
    if args.compare:compare(args.compare)
