"""No simulator imports. Validate four-object perturbations and aggregate by treatment.
Allocation unit is the simulator environment slot, repeated across waves/actors/motions.
"""
import argparse,re,gzip,csv,json,hashlib
from pathlib import Path
from paired import read,col,metrics,HERE,RAW,save,np
from collect import ROOT,BASE45,NAMES,hashfile,archive
MODELS=('I45','C45')
MODES=('standard','still')
ITEMS=['conditioner','repellent','pudding_box','soap']
VARS=['saved','turn','back','both']
def pack(src):
    receipts=[]
    for actor in MODELS:
        tag='fixture_'+actor
        lf=src/(tag+'.log')
        log=lf.read_text(errors='replace')
        def one(pattern):
            m=re.findall(pattern,log,re.M)
            assert len(m)==1,(pattern,m)
            return m[0]
        assert not re.search(r'(?i)Traceback|contact.*overflow|buffer.*overflow|out of memory|illegal memory access|dropped contacts|CUDA error',log)
        assert one(r'^\s*Exit status: (\d+)')=='0'
        task=one(r'^Task: (.*)$')
        ckpt=BASE45/NAMES[actor]/'checkpoints'/'agent_25000.pt'
        assert 'preset hard' not in task and Path(one(r'^Checkpoint: (.*)$'))==ckpt
        assert 'VERIFIED '+actor+' 672 per-slot masses, COM, inertia matrices and candidate transforms' in log
        for mode in MODES:
            folder=src/tag/mode
            info=json.loads((folder/'design.json').read_text())
            dest=RAW/('fixture_'+mode)
            assert info['model']==actor and info['mode']==mode
            n,s=one('^COMPLETE '+mode+r' (\d+) (\d+)$')
            md=dict(source=tag+'/'+mode,raw_sha256=hashfile(folder/'episodes.csv'),metadata=info,
                    checkpoint_path=str(ckpt.relative_to(ROOT)),checkpoint_sha256=hashfile(ckpt),
                    inertia_sha256=hashfile(folder/'inertia.npz'))
            archive((folder/'episodes.csv').read_bytes(),dest/(actor+'.csv.gz'))
            archive(json.dumps(md,indent=2).encode(),dest/(actor+'.metadata.json.gz'))
            (dest/(actor+'.inertia.npz')).write_bytes((folder/'inertia.npz').read_bytes())
            receipts.append(dict(model=actor,mode=mode,n=n,s=s,checkpoint=md['checkpoint_path'],
                checkpoint_sha256=md['checkpoint_sha256'],raw_sha256=md['raw_sha256'],task=task,
                plan=one(r'^Environments: (.*)$'),runtime=one(r'^\s*Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (.*)$'),
                peak_kb=one(r'^\s*Maximum resident set size \(kbytes\): (\d+)$'),exit_code=0,
                schedule_warning_count=log.count('Cannot load the esra_schedule module'),log_sha256=hashfile(lf)))
    save(HERE/'fixture_receipts.csv',receipts)
def checks(model,mode,receipt):
    group='fixture_'+mode
    dest=RAW/group
    a=read(group,model)
    md=json.load(gzip.open(dest/(model+'.metadata.json.gz'),'rt'))
    r=a['r']
    f=md['metadata']
    assert f['model']==model and f['checkpoint']=='25000' and f['objects']==ITEMS
    assert f['mode']==mode and f['seed']==28361 and f['env']['num_envs']==672 and f['env']['waves']==3
    assert f['physx']==dict(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288)
    assert f['envs_per_object']==168 and f['episodes_per_object']==504
    assert len(r)==2016==int(receipt['n']) and a['s'].sum()==int(receipt['s'])
    assert receipt['raw_sha256']==md['raw_sha256'] and receipt['checkpoint_sha256']==md['checkpoint_sha256']
    assert receipt['exit_code']=='0'
    masses=col(r,'mass_g',int)
    kind=col(r,'variant',str)
    i=col(r,'env_id',int)
    w=col(r,'wave',int)
    assert np.array_equal(i+672*w,np.arange(2016))
    assert np.array_equal(w+28361,col(r,'scene',int))
    assert np.array_equal(a['obj'],np.array(ITEMS)[i%4])
    rng=np.random.Generator(np.random.PCG64(466127))
    labels=np.array(([0]*42+[1]*14+[2]*14+[3]*14))
    codes=np.column_stack([rng.permutation(np.r_[labels,labels+4]) for _ in ITEMS]).ravel()
    assert hashlib.sha256(codes.astype('<i8').tobytes()).hexdigest()==f['slot_hash']
    assert np.array_equal(masses,np.where(codes[i]<4,100,500))
    assert np.array_equal(kind,np.array(VARS)[codes[i]%4])
    assert np.array_equal(col(r,'native_mass_g',int),np.where(i%4<2,500,100))
    assert np.isfinite(col(r,'max_height_m')).all()
    depth=col(r,'marker_EEz_worldZ')
    assert np.array_equal(np.isfinite(depth),a['c']) and (np.abs(depth[a['c']])<=1.00001).all()
    assert hashfile(dest/(model+'.inertia.npz'))==md['inertia_sha256']
    with np.load(dest/(model+'.inertia.npz'),allow_pickle=False) as z:props=z['values']
    assert props.shape==(672,3,13)
    src,desired,actual=props.transpose(1,0,2)
    assert np.allclose(src[i,0]*1000,np.where(i%4<2,500,100))
    assert np.allclose(desired[i,0],masses/1000.)
    assert np.allclose(actual[i,0],col(r,'read_mass_kg'))
    assert np.allclose(actual[:,1:4],src[:,1:4],atol=1e-6)
    expected=src[:,4:]*((desired[:,0]/src[:,0])[:,None])
    assert np.allclose(expected,desired[:,4:]) and np.allclose(expected,actual[:,4:],atol=1.e-7,rtol=1.e-4)
    assert np.allclose(actual[i,4:].reshape(-1,3,3).trace(axis1=1,axis2=2),col(r,'inertia_trace'))
    assert np.min(np.linalg.eigvalsh(actual[:,4:].reshape(-1,3,3)))>0
    if mode=='still':
        assert np.allclose(col(r,'target_x'),0.) and np.allclose(col(r,'target_y'),0.)
    return a,kind,masses,props,f['bank_tensor_sha256']
def main(out):
    rs={(z['model'],z['mode']):z for z in csv.DictReader((HERE/'fixture_receipts.csv').open())}
    result=[];effect=[];diagnosis=[]
    bank_hash=None
    for mode in MODES:
        for model in MODELS:
            a,kind,masses,props,bank=checks(model,mode,rs[model,mode])
            if bank_hash is None:bank_hash=bank;ref=props
            else:assert bank_hash==bank and np.allclose(props,ref)
            wave=col(a['r'],'wave',int)
            for obj in ITEMS:
                mask=(a['obj']==obj)
                for variant in VARS:
                    sel=mask&(kind==variant)
                    for name,part in [('all',sel)]+[('wave'+str(k),sel&(wave==k)) for k in range(3)]:
                        arms=[]
                        slot_rates=[]
                        for mass in [100,500]:
                            u=part&(masses==mass)
                            summary=metrics(a,u)
                            assert summary['n']==(42 if variant=='saved' else 14)*(3 if name=='all' else 1)
                            repeats=3 if name=='all' else 1
                            slot_id=col(a['r'],'env_id',int)[u].reshape(repeats,-1)
                            assert np.all(slot_id==slot_id[:1])
                            slot_rates.append(a['s'][u].reshape(repeats,-1).mean(axis=0))
                            peaks=col(a['r'],'max_height_m')[u]
                            orient=col(a['r'],'marker_EEz_worldZ')[u&a['c']]
                            t=dict(model=model,mode=mode,object=obj,variant=variant,mass_g=mass,subset=name,
                                native_mass_g=500 if obj in ITEMS[:2] else 100,
                                lift=int(a['l'][u].sum()),max_height_p50_m=np.median(peaks),max_height_p90_m=np.quantile(peaks,.9),
                                marker_EEz_median=np.median(orient) if orient.size else '',
                                marker_EEz_down=int((orient<0).sum()),**summary)
                            result.append(t)
                            arms.append(t)
                        l,h=arms
                        # A descriptive SE across randomized environment slots, not training seeds.
                        slot_se=100*np.sqrt(sum(np.var(a0,ddof=1)/len(a0) for a0 in slot_rates))
                        effect.append(dict(model=model,mode=mode,object=obj,variant=variant,subset=name,
                            n_per_mass=l['n'],S100=l['S'],S500=h['S'],lift100=l['lift'],lift500=h['lift'],
                            D6100=l['by6'],D6500=h['by6'],delta_pp=(l['S']-h['S'])*100/l['n'],
                            slots_per_mass=len(slot_rates[0]),slot_se_pp=slot_se))
                for mass in (100,500):
                    records=[r for r in result if r['object']==obj and r['mode']==mode and r['model']==model and r['mass_g']==mass and r['subset']=='all']
                    assert len(records)==4
                    row=dict(model=model,mode=mode,object=obj,mass_g=mass)
                    for r in records:
                        k=r['variant']
                        row.update({k+'_n':r['n'],k+'_S':r['S'],k+'_rate':r['success'],k+'_lift':r['lift']})
                    diagnosis.append(row)
    assert sum(r['n'] for r in result if r['subset']=='all')==8064
    save(out/'fixture_totals.csv',result)
    save(out/'fixture_mass.csv',effect)
    save(out/'fixture_frames.csv',diagnosis)
    print('Verified 4 objects and 672 repeated physical slots, 8064 episode records')
    for r in effect:
        if r['subset']=='all' and r['variant']=='saved':
            print(r['model'],r['mode'],r['object'],r['S100'],r['S500'],r['lift100'],r['lift500'],r['D6100'],r['D6500'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path,nargs='?',default=HERE)
    p.add_argument('--pack',type=Path)
    args=p.parse_args()
    if args.pack:pack(args.pack)
    main(args.output)
