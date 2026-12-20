"""Compare identical scenarios. All rates are percentages; success counts are raw."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE=Path(__file__).resolve().parent
CASES='aligned wide aligned30 nearest current fixed03 no_pos no_rot no_pose no_lock zero_gap lower pause'.split()
GROUPS={'boxes':['lipton_tea','sugar_box'],
        'hard6':'sugar_box lipton_tea phillips_screwdriver plastic_banana power_drill pitcher'.split(),
        'bottles':['magic_clean','bleach_cleanser','blue_moon'],
        'seven':['lipton_tea','sugar_box','pitcher','clear_box','plate_holder',
                 'plastic_banana','phillips_screwdriver'],
        'drill':['power_drill'],'book':['book_holder_3']}
MEASURES='closure_s pre_height pre_d pre_xy pre_dz pre_lead pre_tilt pre_cross short_axis_error pre_down near_cand jaw3 closure_rel_speed_mps lock_s h dp dr gap dz retreat_z selected_tilt selected_jaw selected_error cmd_pos cmd_rot'.split()


def compare(first,second):
    # Within each object resample complete pairs. The seed/checkpoints remain fixed.
    assert first.init_hash.equals(second.init_hash)
    delta = first.success.to_numpy(int)-second.success.to_numpy(int)
    per = delta.reshape(60,26)
    assert first.object.nunique()==26 and (first.object.to_numpy().reshape(60,26)==first.object.to_numpy()[:26]).all()
    freq = np.column_stack([(per==v).mean(0) for v in [-1,0,1]])
    rng = np.random.default_rng(44)
    samples = np.stack([rng.multinomial(60,f,10000) for f in freq]).sum(0)
    lo,hi = np.percentile((samples[:,2]-samples[:,0])*100/len(first),[2.5,97.5])
    gain,loss=(delta==1).sum(),(delta==-1).sum()
    return dict(first_only=gain,second_only=loss,diff_pp=100*delta.mean(),
                low95=lo,high95=hi,paired_p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.)


def main():
    t = pd.read_csv(HERE/'train_objects.csv').set_index('object')
    GROUPS['other20'] = list(t.index.difference(GROUPS['hard6']))
    cases = {c:pd.read_csv(HERE/(c+'.csv.gz')) for c in CASES if (HERE/(c+'.csv.gz')).exists()}
    wide = cases['wide']
    w1=pd.read_csv(HERE.parent/'wide15_20261219/w15.csv.gz')
    assert w1.init_hash.equals(wide.init_hash)
    old = w1.rename(columns={'ok':'success','lifted':'ever_lifted','close':'closure_found'})
    cases['wide_v1']=old
    summary,groups,details=[],[],[]
    for case,frame in cases.items():
        assert frame.init_hash.equals(wide.init_hash) and frame.object.equals(wide.object)
        t[case+'_wins']=frame.groupby('object').success.sum()
        t[case+'_lift']=frame.groupby('object').ever_lifted.sum()
        if case!='wide':
            stats=compare(wide,frame)
            t[case+'_wide_minus']=wide.groupby('object').success.sum()-t[case+'_wins']
        else:
            stats={}
        row=dict(model=case,success=frame.success.sum(),rate=100*frame.success.mean(),
                 close=frame.closure_found.sum(),lifted=frame.ever_lifted.sum(),**stats)
        row['physics']=(frame.outcome=='physics_failed').sum()
        row['chassis']=(frame.outcome=='chassis_collision').sum()
        if case!='wide_v1':
            both=frame.closure_found & wide.closure_found
            row.update(both_close=both.sum(),wide_rel=wide.loc[both,'closure_rel_speed_mps'].median(),
                       other_rel=frame.loc[both,'closure_rel_speed_mps'].median(),
                       seconds=frame.seconds.mean(),both_success=(wide.success&frame.success).sum())
        summary.append(row)
        for group,objects in GROUPS.items():
            x=frame[frame.object.isin(objects)]
            groups.append(dict(model=case,group=group,n=len(x),success=x.success.sum(),
                               rate=x.success.mean()*100,close=x.closure_found.sum(),lift=x.ever_lifted.sum()))
        if case=='wide_v1': continue
        for target in list(GROUPS)+list(t.index)+['all']:
            sub=frame if target=='all' else frame[frame.object.isin(GROUPS.get(target,[target]))]
            for tag,q in [('all',sub),('success',sub[sub.success]),('failure',sub[~sub.success])]:
                if len(q)==0: continue
                details.append(dict(model=case,target=target,outcome=tag,n=len(q),success=q.success.sum(),
                  close=q.closure_found.sum(),lift=q.ever_lifted.sum(),tilt45=q.tipped_before_lift.sum(),
                  pre_tilt45=(q.pre_tilt>45).sum(),**q[[k for k in MEASURES if k in q]].median().to_dict()))
    t.to_csv(HERE/'object_comparison.csv',float_format='%.4f')
    for dst,rows in [('summary',summary),('groups',groups),('diagnostics',details)]:
        pd.DataFrame(rows).to_csv(HERE/(dst+'.csv'),index=False,float_format='%.7g')
    print(pd.DataFrame(summary).iloc[:,:11].round(3).to_string(index=False))


if __name__=='__main__':
    main()
