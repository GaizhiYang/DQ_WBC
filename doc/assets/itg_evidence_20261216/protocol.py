"""Check complete frozen simulator logs and associate protocol information with the raw data.
An optional --capture reads local simulator logs. Default uses only bundled filtered evidence.
"""
import csv,json,re,sys,gzip,argparse
from pathlib import Path
from collect import hashfile,ROOT
from paired import HERE,RAW,read,save
TAGS={'on':'I30','off':'B30','itg45':'I45','gfm45':'C45','fresh':'I45','hard':'I45','early':'I45','transfer':'I30','branch':'I45'}
def capture(path):
    records=[]
    def one(text,pattern):
        values=re.findall(pattern,text,re.M)
        assert len(values)==1,(pattern,values)
        return values[0]
    for tag in TAGS:
        p=path/(tag+'.log')
        text=p.read_text(errors='replace')
        assert int(one(text,r'^\s*Exit status: (\d+)'))==0
        assert not re.search(r'(?i)Traceback|contact.*overflow|buffer.*overflow|out of memory|illegal memory access|dropped contacts|CUDA error',text)
        task=one(text,r'^Task: (.*)$')
        assert ('preset hard' in task)==(tag=='hard')
        ck=Path(one(text,r'^Checkpoint: (.*)$'))
        for name,n,s in re.findall(r'^COMPLETE (\w+) (\d+) (\d+)',text,re.M):
            records.append(dict(tag=tag,case=name,n=int(n),s=int(s),task=task,
                   plan=one(text,r'^Environments: (.*)$'),
                   checkpoint=str(ck.relative_to(ROOT)),checkpoint_sha256=hashfile(ck),
                   runtime=one(text,r'^\s*Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (.*)$'),
                   peak_kb=one(text,r'^\s*Maximum resident set size \(kbytes\): (\d+)$'),
                   exit_code=0,schedule_warning_count=text.count('Cannot load the esra_schedule module'),
                   log_sha256=hashfile(p)))
    assert len(records)==38 and sum(r['n'] for r in records)==54720
    save(HERE/'run_receipts.csv',records)
def verify(out):
    out.mkdir(exist_ok=True,parents=True)
    lines=list(csv.DictReader(open(HERE/'run_receipts.csv')))
    result=[]
    for r in lines:
        t,name=r['tag'],r['case']
        model=TAGS[t]
        group='speed'+model[1:]+'_'+name
        if t in ('fresh','hard','early','branch'):group='check45_'+t
        if t=='transfer':group,model='transfer',name
        q=read(group,model)
        meta=json.load(gzip.open(RAW/group/(model+'.metadata.json.gz'),'rt'))
        info=meta['metadata']
        assert meta['checkpoint_sha256']==r['checkpoint_sha256'] and meta['checkpoint_path']==r['checkpoint']
        assert len(q['s'])==int(r['n'])==1440 and q['s'].sum()==int(r['s'])
        assert info['env']['waves']==2 and info['env']['num_envs']==720
        assert info['physx']==dict(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288)
        assert len(info['objects']) in (30,45)
        assert ('preset hard' in r['task'])==(group=='check45_hard')
        assert r['plan'].endswith('seed: '+str(info['seed']))
        assert sorted(set(int(z['scene']) for z in q['r']))==[info['seed'],info['seed']+1]
        assert r['exit_code']=='0'
        result.append(dict(group=group,model=model,simulator_task='Level03-H' if t=='hard' else 'Level03',
           motion=info.get('mode','standard'),case=info.get('case',''),seed=info['seed'],seed2=info['seed']+1,
           envs_per_object=info['envs_per_object'],episodes_per_object=info['episodes_per_object'],
           ckpt=info['checkpoint'],n=r['n'],success=r['s'],raw_sha256=meta['raw_sha256'],
           archive='raw/'+group+'/'+model+'.csv.gz',log_tag=t))
    assert len(set(r['archive'] for r in result))==38 and sum(int(r['n']) for r in result)==54720
    save(out/'study_protocol.csv',result)
    print('Validated 38 frozen tests, 54,720 episodes, 9 simulator processes')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path,nargs='?',default=HERE)
    parser.add_argument('--capture',type=Path)
    args=parser.parse_args()
    if args.capture:capture(args.capture)
    verify(args.out)
