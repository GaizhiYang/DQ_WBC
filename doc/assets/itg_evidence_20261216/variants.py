"""Opt-in D1 reward comparisons, outside the learner source tree.
Defaults to a dry configuration check. Only the explicit train subcommand starts PPO.
"""
import argparse,csv,hashlib,importlib.util,json,os,runpy,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
DQ=HERE.parents[2]/'DQ_high-level'
OLD=HERE.parent/'itg_experiments_20261214'/'run.py'
sys.path.insert(0,str(DQ))
OPTIONS=('SOFT2','SOFT4','SOFT8','CAP09','GATE','LEVEL','STEP','JOINT')
def coefficients():
    with open(HERE/'coefficients.csv') as f:
        rows=list(csv.DictReader(f))
    order=['current']+[f'h{k:02d}_b{b}' for k in (2,3,5,7,10,15) for b in (2,4,8)]
    if [r['key'] for r in rows]!=order:raise ValueError('unexpected basis order')
    result={key.upper():[float(r[key]) for r in rows] for key in ('level','step','joint')}
    for w in result.values():
        if min(w)<0 or abs(sum(w)-1)>1e-6:raise ValueError('invalid convex weights')
    return result
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def make_score(group):
    import torch
    from modules.reachability import intercept_time
    if group not in OPTIONS: raise ValueError(group)
    weights=coefficients()
    cache={}
    def score(group_arg,state,times,goals,horizons,model):
        if group_arg!=group:raise ValueError('variant mismatch')
        if horizons.numel()!=16:raise ValueError('only 16 horizons at 0.3 s supported')
        key=(horizons.device,horizons.dtype)
        if key not in cache:
            if not torch.allclose(horizons,torch.arange(16,device=horizons.device,dtype=horizons.dtype)*.30):
                raise ValueError('unexpected query times')
            cache[key]=(horizons.new_tensor([2.,4.,8.]),
                        torch.tensor([2,3,5,7,10,15],device=horizons.device),
                        horizons.new_tensor(weights.get(group,[])),horizons.new_tensor([3.,2.,1.]))
        beta,idx,w,reverse=cache[key]
        if group=='GATE':
            # Position-only, D1-controlled future target. Not the DynaMOMA code.
            current=goals[:,0]
            ee=state[:,None,:3]
            d=(current-ee).norm(dim=-1).amin(-1,keepdim=True)
            alpha=((d-.1)/.4).clamp(0,1)
            probs=torch.softmax((1.-alpha)*reverse[None,:],dim=1)
            pred=(goals[:,1:4]*probs[:,:,None,None]).sum(1)
            target=alpha[:,:,None]*current+(1.-alpha[:,:,None])*pred
            return (target-ee).norm(dim=-1).amin(-1)/.8
        q=times.amin(dim=-1)
        m=horizons-q
        if group=='CAP09':return intercept_time(m[:,:4],horizons[:4],8.)
        first=intercept_time(m,horizons,8.)
        if group.startswith('SOFT'):
            return torch.minimum(first,(horizons+float(group[-1])*(-m).clamp_min(0.)).amin(-1))
        # For each capped prefix retain the first crossing if present, else
        # continue the prefix with its own last q. No extra queries of T.
        reached=m.cummax(dim=1).values.index_select(1,idx)>=0
        initial=torch.where(reached,first[:,None],q.index_select(1,idx))
        cost=horizons[None,:,None]+(-m).clamp_min(0.)[:,:,None]*beta[None,None,:]
        prefix=cost.cummin(1).values.index_select(1,idx)
        b=torch.minimum(initial[:,:,None],prefix)
        all_terms=torch.cat((q[:,:1],b.flatten(1)),1)
        return (all_terms*w).sum(1)
    return score
def load_base():
    spec=importlib.util.spec_from_file_location('itg_base_recipes',OLD)
    base=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.OUT=Path(os.environ.get('ITG_ROOT',DQ/'DQ_teacher'/'itg_signals_45')).expanduser().resolve()
    for name in OPTIONS:
        base.GROUPS[name]=base.FULL
        base.ALT.add(name)
    return base
def install(group,base):
    base.reward_time=make_score(group)
    base.install(group)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('check','train'),nargs='?',default='check')
    p.add_argument('group',choices=(*OPTIONS,'ALL'),nargs='?',default='ALL')
    p.add_argument('seed',type=int,nargs='?',default=44)
    p.add_argument('--smoke',action='store_true',help='90 environments, 24 steps, small PhysX buffers, separate output')
    a=p.parse_args()
    if a.action=='train' and a.group=='ALL':p.error('select a single group for training')
    if a.action=='train':
        lib=str(Path(sys.prefix)/'lib')
        if os.environ.get('LD_LIBRARY_PATH','').split(':')[0]!=lib:
            os.environ['LD_LIBRARY_PATH']=lib+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
            os.execv(sys.executable,[sys.executable,'-Bu',str(Path(__file__).resolve()),*sys.argv[1:]])
        import isaacgym  # must precede torch
    base=load_base()
    co=coefficients()
    os.chdir(DQ)
    smoke_physx=None
    if a.smoke:
        from utils import config
        native=config.load_cfg
        smoke_physx=dict(default_buffer_size_multiplier=4.,max_gpu_contact_pairs=524288)
        def bounded(path):
            cfg=native(path)
            cfg['sim']['physx'].update(smoke_physx)
            return cfg
        config.load_cfg=bounded
    for group in (OPTIONS if a.group=='ALL' else [a.group]):
        argv,run,effective,asset=base.resolve(group,a.seed,a.smoke)
        print('Output',run,flush=True)
        files=[HERE/'variants.py',OLD,HERE/'coefficients.csv',Path(asset['shapeBank']).resolve(),DQ/'utils/margin_task.py']
        manifest=dict(group=group,training_seed=a.seed,smoke=a.smoke,smoke_physx=smoke_physx,controls=effective,
                      argv=argv,objects=list(asset['asset_multi']),weights=co.get(group),
                      gate_near_m=.1,gate_far_m=.5,gate_speed_mps=.8,
                      sha256={str(f.relative_to(DQ.parent)):digest(f) for f in files})
        content=json.dumps(manifest,indent=2)+'\n'
        if a.action=='check':continue
        if run.exists():raise FileExistsError(run)
        install(group,base)
        run.mkdir(parents=True,exist_ok=False)
        (run/'itg_variant.json').write_text(content)
        sys.argv=['train_multistate_DQ_teacher.py',*argv]
        runpy.run_path(sys.argv[0],run_name='__main__')
if __name__=='__main__':main()
