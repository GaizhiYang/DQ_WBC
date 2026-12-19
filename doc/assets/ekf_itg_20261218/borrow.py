"""Short reference implementation: scan future poses in time order.
Adaptation of Bowling & Veloso (Sec. 3.3), Hujic et al. and PAF-Grasp.
Uses learned position T, not those papers' original robot travel model.
To try this on existing traces, run python borrow.py <scratch> <results>.
"""
import argparse
from pathlib import Path
import torch,numpy as np
from replay import write_csv

@torch.no_grad()
def select_time(times,deadlines,buffer_s=0.,valid=None):
    """times [batch,H,C], seconds to reach the physical goals from ONE state.
    valid can mask unreachable poses, out-of-episode horizons, invalid EKF etc.
    Return H and -1 if no feasible candidate is found. Not an action command.
    """
    slack=deadlines[None,:,None]-times-buffer_s
    if valid is not None:slack=slack.masked_fill(~valid,-torch.inf)
    slack=slack.masked_fill(~torch.isfinite(slack),-torch.inf)
    best,which=slack.max(-1)
    possible=best>=0
    idx=possible.long().argmax(-1)
    c=which.gather(1,idx[:,None]).squeeze(-1)
    missing=~possible.any(1)
    return idx.masked_fill(missing,len(deadlines)),c.masked_fill(missing,-1),best

@torch.no_grad()
def timed_targets(model,state,rel,base,timestamps,offsets,arm_offset,
                  *,buffer_s=0.,close_s=.15,age_s=None,query_base=None,valid=None,remaining=None):
    """Training/reference use only. 5 samples in a single episode, SI units.
    base[N,5,7] and rel[N,5,7] must be synchronized; xyzw quaternions.
    state[N,40] comes from _margin_reach_state at the current decision time.
    offsets[N,C,3] are constant physical grasp points in the object frame.
    Optional age_s[N] offsets the last measurement to now. In that case
    base[:,-1] must still match the last measurement; require a separate
    current pose using the query_base argument for a moving robot.
    """
    from replay import (predict,tquery,from_arm,query_frame,quat_to_matrix,
                        candidates,to_query_frame)
    if close_s<=0:raise ValueError('close_s must be positive')
    if rel.shape!=base.shape or rel.shape[1:]!=(5,7):
        raise ValueError('5 synchronized base/object pairs required')
    if not (timestamps[:,1:]>timestamps[:,:-1]).all():
        raise ValueError('increasing measurement times required')
    if age_s is not None and query_base is None:
        raise ValueError('specify the robot pose at the decision time')
    b=base.flatten(0,1)
    o,_=query_frame(b[:,:3],b[:,3:7],arm_offset)
    w=from_arm(rel.reshape(-1,1,7),o,quat_to_matrix(b[:,3:7])).reshape_as(rel)
    now=base[:,-1] if query_base is None else query_base
    o,yaw=query_frame(now[:,:3],now[:,3:7],arm_offset)
    plans=(.30,.60,.90)
    ends=tuple(round(t+close_s,6) for t in plans)
    all_h=sorted(set(plans+ends))
    poses,_=predict(w,timestamps,all_h,age_s)
    h=state.new_tensor(plans)
    beg=poses[:,[all_h.index(t) for t in plans]]
    end=poses[:,[all_h.index(t) for t in ends]]
    times,contact=tquery(model,state,o,yaw,offsets,beg)
    closed=to_query_frame(candidates(end,offsets),o,yaw)
    if remaining is not None:
        ok=h[None,:,None]+close_s<=remaining[:,None,None]
        valid=ok if valid is None else valid&ok
    index,choice,best=select_time(times,h,buffer_s,valid)
    ok=index<len(plans)
    rows=torch.arange(len(index),device=state.device)
    j=index.clamp_max(len(plans)-1)
    # Same physical c for beginning and end. Return all C points in the
    # chosen time slice so that no hard candidate label need be imposed.
    def slot(points):
        return points[rows,j].masked_fill(~ok[:,None,None],0.)
    return dict(valid=ok,seconds=h[j].masked_fill(~ok,-1.),hint=choice,
                reach_seconds=times,slack_after_buffer=best,
                start=slot(contact),end=slot(closed))

def save_demo(p,dest):
    """Package just the two current states and their pasts. No future data."""
    import json
    from replay import load
    path=p/'w2-switch-38137-12-read'
    a=load(path)
    d=np.load(p/'w2-switch-38137-12-pause/effect.npz')
    idx=np.array([np.flatnonzero(d['e']==e)[0] for e in [377,197]])
    e=d['e'][idx];k=d['k'][idx];hist=k[:,None]+np.arange(-4,1)
    obj=dict(state=a.state[k,e],rel=a.relative[hist,e[:,None]],base=a.base[hist,e[:,None]],
             timestamps=a.measuretime[hist,e[:,None]],offsets=a.grasps[e%45],arm_offset=a.offset)
    (dest/'example_input.json').write_text(json.dumps({k:v.tolist() for k,v in obj.items()},indent=1)+'\n')

def demo(path):
    import json
    from replay import reach_model
    raw=json.loads(path.read_text())
    raw={k:torch.tensor(v,dtype=torch.float64 if k=='timestamps' else torch.float32)
            if k!='arm_offset' else tuple(v) for k,v in raw.items()}
    model=reach_model('w2','cpu')
    for extra in (0.,.15):
        out=timed_targets(model,**raw,buffer_s=extra,close_s=.15)
        assert out['valid'].all()
        idx=out['hint']
        delta=(out['end']-out['start'])[torch.arange(len(idx)),idx]
        print('extra budget (s)',extra)
        print('earliest slot (s)',np.round(out['seconds'].numpy(),3))
        print('remaining slack (ms)',np.round(out['slack_after_buffer'].numpy()*1.e3))
        print('same-point motion during a nominal 150 ms closure (cm, frozen query frame)',
              np.round(delta.numpy()*100,2))
    blocked=timed_targets(model,**raw,remaining=torch.tensor([.10,.10]))
    assert not blocked['valid'].any() and not blocked['start'].any() and (blocked['hint']==-1).all()


def test_selector():
    deadlines=torch.tensor([.30,.60,.90])
    times=torch.tensor([[[.42,.55],[.50,.49],[.30,.42]],
                        [[.40,.50],[.9,.83],[1.,1.2]],
                        [[.3,.6],[.61,.63],[.88,.83]]])
    j,c,best=select_time(times,deadlines)
    assert j.tolist()==[1,3,0] and c.tolist()==[1,-1,0]
    mask=torch.ones_like(times,dtype=torch.bool);mask[0,1]=False
    mask[2]=False
    j,c,_=select_time(times,deadlines,.05,mask)
    assert j.tolist()==[2,3,3] and c.tolist()==[0,-1,-1]
    print('Earliest feasible, not largest slack. No-feasible and mask checks passed.')

def experiment(p,dest,seeds):
    from passage import data
    from pause import concatenate
    # Exactly one trigger per retained pair, same inputs as the regular traces.
    # Only actual entry time on the original branch is used as the outcome.
    res=[]
    for s in [38101]+seeds:
        z,_,_,out=data(p,s,False,True)
        res.append(dict(group=np.where(np.char.startswith(out['case'],'w2'),'belt','cart'),
            seed=out['e']*0+s,case=out['case'],env=out['e'],t0=out['t0'],
            dist=out['distance'],target=(out['t0'][:,None]>[15,30,45]).sum(1),
            T=z[:,52:55].numpy(),T0=z[:,55:58].numpy(),
            distance=z[:,58:61].numpy(),CV_T=z[:,61:64].numpy()))
    d=concatenate(res)
    y=d['target'];fit=d['seed']==38101
    rows=[];params=[];individual=[]
    for platform in ('belt','cart'):
        f=(d['group']==platform)&fit
        methods={}
        for j in [0,1,2,3]:methods['constant_'+str(j)]=np.full_like(y,j)
        # Simple alternative: distance thresholds fitted to 3 binary deadlines.
        cuts=np.linspace(0,.60,121)
        thresholds=[]
        for j in range(3):
            error=((d['dist'][f,None]<=cuts[None])!=(y[f,None]<=j)).mean(0)
            thresholds.append(cuts[error.argmin()])
        thresholds=np.maximum.accumulate(thresholds)
        methods['distance_bins']=(d['dist'][:,None]>thresholds).sum(-1)
        for label in ('distance','T0','CV_T','T'):
            grid=np.arange(7)*.05
            # Prefix maximum margins have the exact same first crossing
            # as the corresponding raw per-deadline margins.
            def choose(offset):return ((d[label]<offset).cumprod(1)).sum(1)
            quality=np.array([np.mean(choose(q)[f]==y[f]) for q in grid])
            b=grid[quality.argmax()]
            methods[label]=choose(0.)
            methods[label+'_buffer']=choose(b)
            # Equal count of fitted thresholds to the distance-bin control.
            # A statistical calibration, not a latency estimate.
            trials=np.linspace(-.5,.5,201)
            th=[]
            for j in range(3):
                mr=d[label][f,j,None]
                errors=((mr>=trials[None])!=(y[f,None]<=j)).mean(0)
                threshold=trials[errors==errors.min()]
                th.append(threshold[np.argmin(abs(threshold))])
            methods['distance_time_bins' if label=='distance' else label+'_bins']=choose(np.array(th)[None])
            params.append(dict(platform=platform,method=label,chosen_s=round(b,3),
                       three_offsets_s='/'.join('%.3f'%t for t in th),
                       fit_acc=quality.max(),fit_n=int(f.sum()),distance_bins_m='/'.join('%.3f'%t for t in thresholds)))
        for split in [str(s) for s in seeds]+['pooled']:
            sel=(~fit)&(d['group']==platform)
            if split!='pooled':sel&=d['seed']==int(split)
            for case in ['all']+sorted(set(d['case'][sel])):
                use=sel if case=='all' else (sel&(d['case']==case))
                for name,pr in methods.items():
                    a=pr[use];b=y[use]
                    rows.append(dict(platform=platform,seed=split,case=case,method=name,n=len(a),
                         accuracy=(a==b).mean(),too_early=(a<b).mean(),too_late=(a>b).mean(),
                         avg_bin_error=np.abs(a-b).mean(),no_forecast_rate=(a==3).mean()))
        for ix in np.where((~fit)&(d['group']==platform))[0]:
            individual.append(dict(seed=d['seed'][ix],case=d['case'][ix],env=d['env'][ix],
                actual=y[ix],first_tick=int(d['t0'][ix]) if d['t0'][ix]<10000 else '',
                three_slacks_ms='/'.join(str(int(round(x*1000))) for x in d['T'][ix]),
                **{k:methods[k][ix] for k in ('distance_bins','distance','distance_buffer','distance_time_bins','T0','T0_buffer','CV_T','CV_T_buffer','T','T_buffer','T_bins')}))
    write_csv(dest/'borrow.csv',rows)
    write_csv(dest/'borrow_params.csv',params)
    write_csv(dest/'borrow_cases.csv',individual)
    for row in rows:
        if row['seed']=='pooled' and row['case']=='all':
            print(row['platform'],row['method'],round(row['accuracy'],4))
if __name__=='__main__':
    torch.set_num_threads(2)
    test_selector()
    parser=argparse.ArgumentParser()
    parser.add_argument('p',type=Path,nargs='?')
    parser.add_argument('dest',type=Path,nargs='?')
    parser.add_argument('--seeds',type=int,nargs='+',default=[38137,38189])
    args=parser.parse_args()
    if args.p:
        if not args.dest:parser.error("an output directory is required with a scratch path")
        args.dest.mkdir(parents=True,exist_ok=True)
        save_demo(args.p,args.dest)
        demo(args.dest/'example_input.json')
        experiment(args.p,args.dest,args.seeds)
    else:demo(Path(__file__).with_name('example_input.json'))
