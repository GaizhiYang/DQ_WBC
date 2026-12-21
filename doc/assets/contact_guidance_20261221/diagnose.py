"""Reanalyse fixed Wide V3 XDown rollouts. See the companion note for scope and labels.
Default: use the saved per-window measurements. --raw PATH: re-extract 0/-15/15 traces.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
W = HERE.parent / 'wide_v3_xdown_20261221'
T = HERE.parent / 'wide_twist_20261221'
TAGS = ('0','-15','15')


def stages():
    rows = []
    for version in ('w3_30','a3_30','w3_15'):
        sets = ('26','19') if version.endswith('30') else ('26',)
        parts = [pd.read_csv(W/f'{version}_{k}.csv.gz') for k in sets]
        data = pd.concat(parts,ignore_index=True)
        assert (data.groupby('object').size()==60).all()
        assert (~data.ever_lifted | data.closure_found).all()
        assert (~data.success | data.ever_lifted).all()
        for name,g in [('all',data),*zip(sets,parts),*list(data.groupby('object'))]:
            n = len(g)
            close, lift, win = (int(g[c].sum()) for c in ('closure_found','ever_lifted','success'))
            rows.append(dict(model=version,scope=name,n=n,closed=close,lifted=lift,held=win,
                             no_close=n-close,closed_no_lift=close-lift,lifted_no_hold=lift-win,
                             held_near_lt1=int((g.success & (g.any_ms<1000)).sum())))
    table = pd.DataFrame(rows)
    table.to_csv(HERE/'stages.csv',index=False)
    print(table[table.scope.isin(['all','26','19'])].to_string(index=False))


def local(pose):
    return R.from_quat(pose[:,3:7]).inv().apply(pose[:,7:10]-pose[:,:3])


def extract(root, holdout=False):
    meta = pd.read_csv(T/'pairs.csv')
    contacts = pd.read_csv(T/'contacts.csv')
    assert np.array_equal(meta.env_id,contacts.env_id)
    keep = meta[[tag+'_paired' for tag in TAGS]].all(axis=1)
    frames = []
    first = None
    for tag in (('15000','30000') if holdout else TAGS):
        path = root/tag
        d = pd.read_csv(path/'episodes.csv').sort_values('env_id').reset_index(drop=True)
        assert np.array_equal(d.env_id,meta.env_id) and np.array_equal(d.object,meta.object)
        if not holdout:
            assert np.array_equal(d.success, meta[tag+'_success'])
        elif (d.outcome=='physics_failed').any():
            raise RuntimeError('Inspect physics failures before pooling these evaluation runs')
        with np.load(path/'traces.npz') as raw:
            h,lo,ticks,dt = [raw[k] for k in ('h','lo','ticks','dt')]
            floor = raw['height']+raw['zrest']
            if holdout:
                initial = np.column_stack([h[0],raw['height'],raw['belt'],raw['q'],raw['zrest']])
                if first is not None:
                    assert np.array_equal(first,initial)
                first = initial
                assert len(d)==900 and (d.groupby('object').size()==20).all()
                print(tag,"N, closure, lifted, success",len(d),int(d.closure_found.sum()),
                      int(d.ever_lifted.sum()),int(d.success.sum()))
                d[['env_id','object','slot','closure_found','ever_lifted','success','outcome']].to_csv(
                    HERE/f'episodes_{tag}.csv',index=False)
        with np.load(path/'turn.npz') as raw:
            modes = raw['mode']
            locking = raw['start'].argmax(0)
        time = np.arange(len(modes))[:,None]
        end = d.steps.to_numpy()
        triggers = (modes[:-1]!=31) & (modes[1:]==31) & (time[1:]<end)
        start = triggers.argmax(0)
        present = triggers.any(0)
        if not holdout:
            present &= (start>locking) & keep.to_numpy()
            assert np.array_equal(present,contacts[tag+'_trigger'].notna().to_numpy())
            assert np.array_equal(start[present],contacts.loc[present,tag+'_trigger'])
        # Geometry and distance-record proxy computed only through the current control step.
        distance = np.linalg.norm(h[:,:,:3]-h[:,:,3:6],axis=-1)
        change = np.maximum(0., np.minimum.accumulate(distance,axis=0)[:-1]-distance[1:])
        progress = .5*np.tanh(10*change)
        for count in (1,2,3):
            stop = start+count
            # Exclude episode resets, but do not select on future outcome or contact.
            idx = np.flatnonzero(present & (stop<=end))
            st = start[idx]
            en = stop[idx]
            begin = ticks[st]
            final = ticks[en]
            dticks = final-begin
            k = np.arange(dticks.max())[None,:]
            valid = k<dticks[:,None]
            f = lo[np.minimum(begin[:,None]+k,final[:,None]-1),idx[:,None]]
            lesser = f[:,:,15:17].min(axis=2)
            closing = (f[:,:,17]<0) & valid
            assert (f[:,0,17]<0).all()
            row = meta.loc[idx,['env_id','object','slot']].copy()
            row['tag'],row['steps'] = tag,count
            row['success'] = d.success.to_numpy()[idx]
            row['seconds'] = dticks*float(dt)
            row['lift_by_end'] = d.first_lift_s.to_numpy()[idx] <= final*dt+1e-6
            for threshold,name in ((.5,'both05'),(1.,'both1'),(2.,'both2')):
                both = closing & (lesser>threshold)
                row[name] = both.sum(1)/dticks
                if threshold==1.:
                    row['both_once'] = (both[:,1:] & both[:,:-1]).any(1).astype(float)
                    row['both_last'] = both[np.arange(len(idx)),dticks-1].astype(float)
            row['tcp_near'] = -distance[en,idx]
            row['min_distance_score'] = -np.minimum.accumulate(distance,axis=0)[en,idx]
            if not holdout:
                row['record_proxy'] = (progress[:,idx]*((time>=locking[idx]) & (time<en))).sum(0)
            # Last 100 ms in the gripper frame. Lower relative displacement is better.
            last = lo[final-1,idx]
            prior = lo[final-1-round(.1/float(dt)),idx]
            row['stable'] = -np.linalg.norm(local(last)-local(prior),axis=1)
            if count >= 2:
                prev = lo[ticks[en-1]-1,idx]
                row['step_stable'] = -np.linalg.norm(local(last)-local(prev),axis=1)
            row['close_kept'] = closing.sum(axis=1)==dticks
            row['height'] = last[:,9]-floor[idx]
            frames.append(row)
    path = HERE/('holdout.csv' if holdout else 'measurements.csv')
    pd.concat(frames,ignore_index=True).to_csv(path,index=False,float_format='%.9g')


def report():
    data = pd.read_csv(HERE/'measurements.csv',dtype={'tag':str})
    meta = pd.read_csv(T/'pairs.csv')
    y = meta[[k+'_success' for k in TAGS]].to_numpy(int)
    mixed = meta[[k+'_paired' for k in TAGS]].all(axis=1) & (y.min(1)!=y.max(1))
    print('outcome differs',mixed.sum())
    out = []
    for steps,frame in data.groupby('steps'):
        def wide(name):
            return frame.pivot(index='env_id',columns='tag',values=name).reindex(index=meta.env_id,columns=TAGS)
        all_present = wide('success').notna().all(axis=1).to_numpy()
        early = wide('lift_by_end').eq(True).any(axis=1).to_numpy()
        valid = mixed.to_numpy() & all_present & ~early
        wins = y[valid,:,None]>y[valid,None,:]
        print('steps',steps,'all three present',int((all_present & mixed).sum()),
              'before any lift',valid.sum(),'duration range',frame.seconds.min(),frame.seconds.max())
        for metric in ['tcp_near','min_distance_score','record_proxy','height','stable','both_last','both_once','both05','both1','both2','step_stable']:
            if metric == 'step_stable' and steps == 1:
                continue
            x = wide(metric).to_numpy(float)[valid]
            assert np.isfinite(x).all()
            gap = x[:,:,None]-x[:,None,:]
            value = np.where(gap>1e-7,1.,np.where(gap< -1e-7,0.,.5))
            mean = (wins*value).sum((1,2))/wins.sum((1,2))
            s = pd.DataFrame({'object':meta.object.to_numpy()[valid],'score':mean}).groupby('object').score.agg(['sum','count'])
            draw = np.random.default_rng(44).integers(len(s),size=(10000,len(s)))
            boot = s['sum'].to_numpy()[draw].sum(1)/s['count'].to_numpy()[draw].sum(1)
            low,high = np.quantile(boot,[.025,.975])
            out.append([steps,metric,len(mean),len(s),100*mean.mean(),100*low,100*high])
    df = pd.DataFrame(out,columns=['steps','metric','scenes','objects','pct','lo','hi'])
    df.to_csv(HERE/'ranking.csv',index=False,float_format='%.3f')
    print(df[df.steps==2].round(1).to_string(index=False))
    print(df[df.metric.isin(['height','both1','stable'])].round(1).to_string(index=False))


def contact_marker(data):
    rows = []
    by_object = []
    for tag,g in data[(data.steps==2) & ~data.lift_by_end].groupby('tag'):
        print('Second control step',tag,'n',len(g),'success',g.success.sum(),
              'median motion (mm), failed vs held',(-1000*g.groupby('success').step_stable.median()).round(2).to_list())
        bilateral = g.both_last.eq(1) & g.close_kept
        tests = {'closed_bilateral':bilateral, 'near50mm':g.tcp_near>=-.05,
                 'motion10mm':g.step_stable>=-.01}
        for mm in (5,10,15,20):
            tests[f'bilateral_motion{mm}mm'] = bilateral & (g.step_stable>=-mm*.001)
        fire = tests['bilateral_motion10mm']
        obj = g.assign(mark=fire,tp=fire&g.success).groupby('object').agg(
            n=('env_id','size'),wins=('success','sum'),marked=('mark','sum'),true_positive=('tp','sum'))
        obj['checkpoint']=tag
        by_object.append(obj)
        for method,fire in tests.items():
            hits = g.success & fire
            rows.append(dict(checkpoint=tag,marker=method,eligible=len(g),wins=g.success.sum(),
                             marked=fire.sum(),true_positive=hits.sum(),false_positive=(fire&~g.success).sum(),
                             missed=(~fire&g.success).sum(),precision=100*hits.sum()/fire.sum(),
                             recall=100*hits.sum()/g.success.sum(),base_rate=100*g.success.mean()))
    pd.concat(by_object).to_csv(HERE/'marker_objects.csv')
    pd.DataFrame(rows).to_csv(HERE/'marker.csv',index=False,float_format='%.3f')


def confirm():
    # Each object contributes equally. Within object, every win and every loss have equal weight.
    # A matched pair contributes half a point on a tie. Bootstrap whole objects.
    data = pd.read_csv(HERE/'holdout.csv')
    contact_marker(data)
    out = []
    for (tag,n),g in data.groupby(['tag','steps']):
        d = g[~g.lift_by_end]
        pair = d[d.success].merge(d[~d.success],on='object',suffixes=('_w','_l'))
        gap = np.abs(pair.tcp_near_w-pair.tcp_near_l)
        for name,sub in [('all',pair),('within5mm',pair[gap<=.005]),('within10mm',pair[gap<=.01]),('within20mm',pair[gap<=.02])]:
            for metric in ['tcp_near','min_distance_score','height','stable','step_stable','both1','both_once']:
                if n==1 and metric=='step_stable':
                    continue
                delta = sub[metric+'_w']-sub[metric+'_l']
                score = np.where(delta>1.e-7,1.,np.where(delta< -1.e-7,0.,.5))
                obj = pd.Series(score,index=sub.index).groupby(sub.object).mean().to_numpy()
                draws = np.random.default_rng(44).choice(obj,(10000,len(obj)))
                ci = np.quantile(draws.mean(axis=1),[.025,.975])
                out.append([tag,n,name,len(d),d.success.sum(),len(sub),len(obj),metric,100*obj.mean(),*list(ci*100)])
    result = pd.DataFrame(out,columns=['checkpoint','steps','pairs','eligible','wins','n_pairs','n_objects',
                                       'metric','pct','lo','hi'])
    result.to_csv(HERE/'holdout_summary.csv',index=False,float_format='%.3f')
    print(result[(result.steps==2) & result.pairs.isin(['all','within10mm']) & result.metric.isin(['tcp_near','stable','step_stable','both1','height'])].round(1).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path)
    parser.add_argument('--holdout',type=Path)
    args = parser.parse_args()
    stages()
    if args.raw:
        extract(args.raw)
    report()
    if args.holdout:
        extract(args.holdout,holdout=True)
    if (HERE/'holdout.csv').exists():
        confirm()
