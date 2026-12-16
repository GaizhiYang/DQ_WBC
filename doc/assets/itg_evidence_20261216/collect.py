"""Snapshot original evaluation rows without altering them. Python standard library.
Run from the repository root. The compressed archive alone suffices for analysis.
"""
import argparse, gzip, json, hashlib, zipfile, shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
D=ROOT/'DQ_high-level/DQ_teacher'
BASE45=D/'d1-piper-pick-shapes-ekf'
BASE30=D/'d1-piper-pick-multi-ekf'
NAMES={
 'I45':'esra_itg_pos_shapes45_s44','C45':'gfm_ekf_shapes45_s44',
 'I30':'esra_pos_nosup_compact_multi30_s44','B30':'esra_pos_nosup_noshape_compact_multi30_s44'}
def hashfile(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def archive(data,out):
    out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,'wb') as f, gzip.GzipFile(mode='wb',fileobj=f,mtime=0) as z: z.write(data)
    assert gzip.open(out,'rb').read()==data
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--std',type=Path,help='Archived Compact 20k standard directory with on and off subfolders')
    parser.add_argument('--hard',type=Path,help='Archived Compact 20k L03-H directory with on and off subfolders')
    parser.add_argument('--extra',type=Path,help='Directory containing probe outputs. See README')
    parser.add_argument('--legacy',action='store_true',help='Include 30 noncompact from the archived 25k zip')
    parser.add_argument('--base',action='store_true',help='Include 45x100 repository evaluation')
    parser.add_argument('--out',type=Path,default=HERE/'raw')
    args=parser.parse_args()
    out=args.out
    def put(group,name,src,meta='summary.json'):
        raw=(src/'episodes.csv').read_bytes()
        info=json.loads((src/meta).read_bytes())
        env=info['environment'] if 'environment' in info else info['env']
        assert env['deterministic_policy'] and env['scalers_unchanged'] and env['hold_steps']==10
        ckpt=Path(info['checkpoint'])
        run=Path(info.get('run_dir',info.get('run')))
        if not ckpt.is_absolute():ckpt=(run/'checkpoints'/('agent_'+str(ckpt)+'.pt')).resolve()
        if name in NAMES:assert run.name==NAMES[name],(run,name)
        if 'settings' in info:
            assert info['settings']['seed']==2026 and info['settings']['closure_radius_m']==.2
        assert ckpt.is_file(), ckpt
        source=src.relative_to(ROOT) if ROOT in src.parents else Path(*src.parts[-2:])
        manifest=dict(source=str(source),raw_sha256=hashlib.sha256(raw).hexdigest(),
                      checkpoint_sha256=hashfile(ckpt),checkpoint_path=str(ckpt.relative_to(ROOT)),
                      metadata=info)
        archive(raw,out/group/(name+'.csv.gz'))
        archive(json.dumps(manifest,ensure_ascii=False,indent=2).encode(),out/group/(name+'.metadata.json.gz'))
        print(group,name,len(raw.splitlines())-1)
    if args.base:
        for name in ['I45','C45']:
            put('v1',name,BASE45/NAMES[name]/'eval'/'level03_25000_s2026_20x100_20261215_buf10')
    for group,path in [('std',args.std),('hard',args.hard)]:
        if path:
            for name,d in [('I30','on'),('B30','off')]:put(group,name,path/d)
    if args.legacy:
        origin=HERE.parent/'itg_hold_20261213'/'review.zip'
        with zipfile.ZipFile(origin) as src:
            for name in ['pos','pose','C']:
                archive(src.read(name+'/episodes.csv'),out/'legacy'/(name+'.csv.gz'))
    if args.extra:
        for item in sorted(args.extra.glob('*/*/design.json')):
            src=item.parent
            tag=src.parent.name
            if tag not in ['on','off','itg45','gfm45','fresh','hard','early','branch'] and not tag.startswith(('I45_','C45_','I30_','B30_')):continue
            name={'on':'I30','off':'B30','itg45':'I45','gfm45':'C45'}.get(tag,tag.split('_')[0])
            group='speed'+name[1:]+'_'+src.name if '_' not in tag else 'curve'+name[1:]+'_'+tag.split('_')[1]
            if tag in ('fresh','hard','early','branch'):
                name='I45'
                group='check45_'+tag
            put(group,name,src,'design.json')
            for shadow in sorted(src.parent.glob('shadow_'+src.name+'_*.npz')):
                wave=int(shadow.stem.split('_')[-1])
                target=out/group/('shadow_'+str(wave)+'.npz')
                shutil.copyfile(shadow,target)
                assert hashfile(target)==hashfile(shadow)
if __name__=='__main__':main()
