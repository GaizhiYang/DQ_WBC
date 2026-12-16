"""Frozen policy study. Blocked randomized intention-to-treat analysis, NumPy only.
Design and estimands are in trial_design.txt. No simulator imports.
"""
import argparse, json, re, csv, gzip, math
from pathlib import Path
from paired import np, HERE, RAW, read, save, col, metrics, HARD, deadline
from collect import BASE30, ROOT, NAMES, archive, hashfile

MODELS={'I30':23171,'B30':24171}
REPS=100000
def pack(source):
    receipt=[]
    for label,seed in MODELS.items():
        folder=source/('trial_'+label)
        log=source/('trial_'+label+'.log')
        logtxt=log.read_text(errors='replace')
        def one(pattern):
            f=re.findall(pattern,logtxt,re.M)
            assert len(f)==1,(label,pattern,f)
            return f[0]
        assert not re.search(r'(?i)Traceback|contact.*overflow|buffer.*overflow|out of memory|illegal memory access|dropped contacts|CUDA error',logtxt)
        assert int(one(r'^\s*Exit status: (\d+)'))==0
        n,s,t=one('^COMPLETE '+label+r' (\d+) (\d+) interventions (\d+)$')
        task=one(r'^Task: (.*)$')
        assert 'preset hard' not in task
        info=json.loads((folder/'design.json').read_text())
        assert info['model']==label and info['seed']==seed and not info['stop_pick']
        ckpt=BASE30/NAMES[label]/'checkpoints'/'agent_20000.pt'
        assert ckpt==Path(one(r'^Checkpoint: (.*)$'))
        md=dict(source='trial_'+label,raw_sha256=hashfile(folder/'episodes.csv'),
                checkpoint_sha256=hashfile(ckpt),checkpoint_path=str(ckpt.relative_to(ROOT)),metadata=info)
        archive((folder/'episodes.csv').read_bytes(),RAW/'trial'/(label+'.csv.gz'))
        archive(json.dumps(md,indent=2).encode(),RAW/'trial'/(label+'.metadata.json.gz'))
        receipt.append(dict(model=label,task=task,n=n,s=s,acted=t,
                    raw_sha256=md['raw_sha256'],checkpoint=md['checkpoint_path'],checkpoint_sha256=md['checkpoint_sha256'],
                    plan=one(r'^Environments: (.*)$'),runtime=one(r'^\s*Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (.*)$'),
                    peak_kb=one(r'^\s*Maximum resident set size \(kbytes\): (\d+)$'),
                    exit_code=0,schedule_warning_count=logtxt.count('Cannot load the esra_schedule module'),
                    log_sha256=hashfile(log)))
    save(HERE/'trial_receipts.csv',receipt)

def randomization_test(m,observed,rng):
    # Under the sharp null, 12 of 24 units per stratum are relabelled.
    m=np.asarray(m,int)
    m=m[(m>0)&(m<24)]
    hits=0
    for start in range(0,REPS,1000):
        k=rng.hypergeometric(m,24-m,12,size=(min(REPS-start,1000),len(m)))
        hits+=int((np.abs(2*k.sum(1)-m.sum())>=abs(observed)).sum())
    # Cross-check sparse tails by convolving exact block hypergeometric probabilities.
    probs=np.array([1.])
    for ng in m.tolist():
        mass=[math.comb(ng,j)*math.comb(24-ng,12-j)/math.comb(24,12) for j in range(13)]
        probs=np.convolve(probs,mass)
    assert abs(probs.sum()-1)<1e-12
    exact=probs[np.abs(2*np.arange(probs.size)-m.sum())>=abs(observed)].sum()
    return (hits+1)/(REPS+1),hits,exact

def holm(tests,field):
    a,b=sorted(tests,key=lambda r:r[field])
    a[field+'_holm']=min(1.,2*a[field])
    b[field+'_holm']=min(1.,max(2*a[field],b[field]))

def main(out):
    out.mkdir(exist_ok=True,parents=True)
    totals=[];effects=[];balance=[];subgroups=[];tests=[];objects=[]
    receipts={r['model']:r for r in csv.DictReader((HERE/'trial_receipts.csv').open())}
    for model,base in MODELS.items():
        a=read('trial',model)
        rows=a['r']
        meta=json.load(gzip.open(RAW/'trial'/(model+'.metadata.json.gz'),'rt'))
        info=meta['metadata']
        rr=receipts[model]
        assert info['env']['waves']==6 and info['env']['num_envs']==720
        assert info['physx']==dict(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288)
        assert info['preset']=='Level03' and not info['stop_pick'] and info['model']==model and info['seed']==base
        assert info['envs_per_object']==24 and info['episodes_per_object']==144
        assert len(rows)==4320==int(rr['n']) and a['s'].sum()==int(rr['s'])
        assert meta['checkpoint_sha256']==rr['checkpoint_sha256'] and meta['raw_sha256']==rr['raw_sha256']
        assert rr['exit_code']=='0' and rr['plan'].endswith('seed: '+str(base))
        wait,fired,acted=[col(rows,x,int).astype(bool) for x in ['random_wait','fired','acted']]
        assert (acted==(wait&fired)).all() and acted.sum()==int(rr['acted'])
        wave=col(rows,'wave',int)
        env=col(rows,'env_id',int)
        assert np.array_equal(wave*720+env,np.arange(4320))
        assert np.array_equal(col(rows,'scene',int),base+wave)
        assert len(info['objects'])==30 and np.array_equal(a['obj'],np.array(info['objects'])[env%30])
        # Independently reconstruct random assignments with no simulator state.
        for w in range(6):
            rng=np.random.Generator(np.random.PCG64(363630+base*100+w))
            for j,obj in enumerate(info['objects']):
                slots=rng.permutation(24)[:12]
                ii=(wave==w)&(a['obj']==obj)
                assert ii.sum()==24
                assert np.array_equal(np.sort(slots),env[ii&wait]//30)
        t=col(rows,'trigger_when')
        assert np.array_equal(np.isfinite(t),fired)
        assert (t[fired]>=1).all() and (t[fired]<=a['n'][fired]).all()
        assert (col(rows,'trigger_origin_m')[fired]<.2).all()
        assert (col(rows,'trigger_previous')[fired]>=0).all() and (col(rows,'trigger_proposal')[fired]<0).all()
        dt=col(rows,'trigger_dt_s')[fired]
        assert np.allclose(dt/.02,np.round(dt/.02)) and dt.min()>.135 and dt.max()<.165
        hard=np.isin(a['obj'],HARD)
        block_id=wave*30+env%30
        assert hard.sum()==144*8
        outcomes={'final':a['s'],'by6':deadline(a['h'],6),'by4.5':deadline(a['h'],4.5),
                  'ever_lifted':a['l'],'G99':a['s']*.99**(a['n']-1)}
        subsets=[('all',np.ones_like(wait)),('hard8',hard),('rest',~hard)]
        subsets+=[('wave'+str(i),wave==i) for i in range(6)]
        for subset,q in subsets:
            groups=np.unique(block_id[q])
            assert q.sum()==24*len(groups)
            for arm,w in [('original',~wait),('wait',wait)]:
                sel=q&w
                assert sel.sum()==12*len(groups)
                totals.append(dict(model=model,subset=subset,arm=arm,fired=int((sel&fired).sum()),
                           acted=int((sel&acted).sum()),**metrics(a,sel)))
            for outcome,y in outcomes.items():
                c,d=[np.stack([y[(block_id==b)&w] for b in groups]) for w in (~wait,wait)]
                assert c.shape==d.shape==(len(groups),12)
                delta=(d.mean()-c.mean())*100.
                se=np.sqrt((c.var(1,ddof=1)+d.var(1,ddof=1)).sum()/12)*100/len(groups)
                diff=d.sum()-c.sum()
                r=dict(model=model,subset=subset,outcome=outcome,blocks=len(groups),
                       per_arm=c.size,original=c.sum(),wait=d.sum(),delta=diff,
                       original_percent=100*c.mean(),wait_percent=100*d.mean(),delta_pp=delta,
                       se_pp=se,lower_pp=delta-1.96*se,upper_pp=delta+1.96*se)
                if subset=='all' and outcome=='final':
                    pv,hits,exact=randomization_test(c.sum(1)+d.sum(1),diff,np.random.default_rng(717281+base))
                    r.update(sharp_mc=pv,sharp_hits=hits,sharp_reps=REPS,sharp_exact=exact)
                    tests.append(r)
                effects.append(r)
        for var in ['fired','trigger_when','trigger_before_step_s','trigger_origin_m','trigger_nearest_m',
                    'trigger_relative_mps','trigger_width_m','trigger_previous','trigger_proposal','trigger_dt_s']:
            x=fired.astype(float) if var=='fired' else col(rows,var)
            assert np.array_equal(np.isfinite(x),np.ones_like(wait) if var=='fired' else fired)
            u,v=[x[w&np.isfinite(x)] for w in (~wait,wait)]
            sd=np.sqrt((u.var(ddof=1)+v.var(ddof=1))/2.)
            balance.append(dict(model=model,variable=var,original_n=len(u),wait_n=len(v),
                        original_mean=u.mean(),wait_mean=v.mean(),diff=v.mean()-u.mean(),
                        pooled_sd=sd,standardized_diff=(v.mean()-u.mean())/sd if sd>1e-10 else '',
                        minimum=min(u.min(),v.min()),maximum=max(u.max(),v.max())))
        for var,cut in [('trigger_relative_mps',.15),('trigger_nearest_m',.03)]:
            x=col(rows,var)
            for value in ['below','at_or_above']:
                z=fired&((x<cut) if value=='below' else (x>=cut))
                u,v=[a['s'][z&w] for w in (~wait,wait)]
                subgroups.append(dict(model=model,variable=var,cut=cut,stratum=value,original_n=len(u),wait_n=len(v),
                                 original_S=u.sum(),wait_S=v.sum(),original_rate=u.mean(),wait_rate=v.mean(),
                                 descriptive_pp=100*(v.mean()-u.mean())))
        for obj in sorted(set(a['obj'])):
            z=a['obj']==obj
            u,v=[a['s'][z&w] for w in (~wait,wait)]
            objects.append(dict(model=model,object=obj,hard8=int(obj in HARD),per_arm=len(u),original_S=u.sum(),wait_S=v.sum(),
                               original_rate=u.mean(),wait_rate=v.mean(),descriptive_pp=100*(v.mean()-u.mean())))
    assert len(tests)==2
    for k in ['sharp_mc','sharp_exact']:holm(tests,k)
    for r in tests:print(r)
    for suffix,records in [('effects',effects),('totals',totals),('balance',balance),('subgroups',subgroups),('objects',objects)]:
        save(out/('trial_'+suffix+'.csv'),records)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',nargs='?',type=Path,default=HERE)
    p.add_argument('--pack',type=Path)
    args=p.parse_args()
    if args.pack:pack(args.pack)
    main(args.output)
