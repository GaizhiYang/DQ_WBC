"""Rebuild the per-object, joint and paired outcome tables from compressed episodes."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/'DQ_high-level'))
from tools.visualize_d1_grasps import LABELS

def save(name, rows):
    pd.DataFrame(rows).to_csv(HERE/(name+'.csv'),index=False,float_format='%.7g',encoding='utf-8-sig')

def load():
    datasets = {}
    for path in sorted(HERE.glob('[wa][23]_??_??.csv.gz')):
        label = path.name.split('.')[0]
        df = pd.read_csv(path).sort_values(['object','slot']).reset_index(drop=True)
        assert (df.groupby('object').size()==60).all() and len(df)==int(label[-2:])*60
        assert df.init.is_unique and df.init.notna().all()
        assert not df[df.success & ~df.ever_lifted].shape[0]
        assert (df.any_before_ms.dropna()<=df.any_ms[df.closure_found]).all()
        datasets[label]=df
    for m in ['w3','a3']:
        keys=[m+'_30_'+n for n in ('26','19')]
        if all(k in datasets for k in keys):
            datasets[m+'_30_45']=pd.concat([datasets[k] for k in keys],ignore_index=True)
    return datasets

def score(x):
    c=x[x.closure_found]
    s=x[x.success]
    # First approach to any joint limit in a successful episode, by phase.
    sc=s[s.closure_found & s.any_s.notna()]
    d=sc.any_s-.002
    before=(d<=sc.close_time)
    closing=(d>sc.close_time)&(d<=sc.closure_s)
    lifting=(d>sc.closure_s)&(d<=sc.first_lift_s)
    held=(d>sc.first_lift_s)
    assert ((before.astype(int)+closing+lifting+held)==1).all()
    row=dict(n=len(x),wins=x.success.sum(),rate=100*x.success.mean(),lifted=x.ever_lifted.sum(),
             closed=len(c),close_sec=c.close_time.median(),win_sec=s.seconds.mean(),seconds=x.seconds.mean(),
             per_min=60*x.success.sum()/x.seconds.sum(),down30=(c.down<=30).sum(),tilt_p50=c.down.median(),
             x_up=(c.x_elevation_deg>0).sum(),base_cm=c.base_x.median()*100,wrist_projection_cm=c.wrist_forward_m.median()*100,
             near_at_close=(c.any_close_deg<5).sum(),near_ever=(x.any_ms>0).sum(),near_1s=(x.any_ms>=1000).sum(),
             near_1deg_at_close=(c.any_close_deg<1).sum(),near_1deg_ever=(x.any_min_deg<1).sum(),
             near_ms_median=x.any_ms.median(),near_time_share=0.1*x.any_ms.sum()/x.seconds.sum(),
             near_before=(c.any_before_ms>0).sum(),first_after=((c.any_before_ms==0)&(c.any_ms>0)).sum(),
             success_near=(s.any_ms>0).sum(),success_close=s.closure_found.sum(),
             success_first_before=before.sum(),success_first_during=closing.sum(),
             success_first_lift=lifting.sum(),success_first_hold=held.sum(),
             success_clear=(s.any_ms==0).sum(),success_near_lt1s=(s.any_ms<1000).sum(),
             wheel_any=x.wheel.sum(),wheel_1s=(x.wheel_ms>=1000).sum(),wheel_10N=x.test_10N.sum(),
             success_wheel_lt1s=(s.wheel_ms<1000).sum(),wheel_median_ms=x.wheel_ms.median(),
             chassis=x.chassis_collision.sum(),fall=x.object_fell.sum(),tracking=(x.outcome=='arm_tracking_fail').sum(),
             physx=(x.outcome=='physics_failed').sum())
    for j in (5,6):
        row[f'j{j}_close']=(c[f'joint{j}_close']<5).sum()
        row[f'j{j}_ever']=(x[f'j{j}_ms']>0).sum()
        row[f'j{j}_1s']=(x[f'j{j}_ms']>=1000).sum()
    return row

def compare(label,left,right):
    assert len(left)==len(right)
    for col in ['object','slot','init']:
        np.testing.assert_array_equal(left[col].values,right[col].values)
    # Resample matched scenarios within each fixed object. No training seed inference.
    delta=left.success.astype(int).to_numpy()-right.success.astype(int).to_numpy()
    matrix=delta.reshape(-1,60)
    assert (left.object.to_numpy().reshape(-1,60)==left.object.to_numpy()[::60,None]).all()
    rng=np.random.default_rng(20261221)
    draws=np.zeros(10000)
    for group in matrix:
        probs=np.bincount(group+1,minlength=3)/60
        sim=rng.multinomial(60,probs,size=len(draws))
        draws+=sim[:,2]-sim[:,0]
    lo,hi=np.percentile(draws*100/len(left),[2.5,97.5])
    both=left.success & right.success
    wins,losses=(delta==1).sum(),(delta==-1).sum()
    return dict(comparison=label,n=len(left),diff_pp=100*delta.mean(),lo=lo,hi=hi,both=both.sum(),only_left=wins,
                only_right=losses,neither=(~(left.success|right.success)).sum(),
                p_paired=binomtest(wins,wins+losses).pvalue if wins+losses else 1.,
                win_objects=(matrix.sum(1)>0).sum(),lose_objects=(matrix.sum(1)<0).sum(),ties=(matrix.sum(1)==0).sum(),
                left_seconds=left[both].seconds.mean(),right_seconds=right[both].seconds.mean(),
                median_delay=(left[both].seconds-right[both].seconds).median())

def main():
    data=load()
    rows, joints, per, comp, outcomes=[],[],[],[],[]
    for key,x in sorted(data.items()):
        rows.append(dict(model=key,**score(x)))
        outcomes.append(dict(model=key,**x.outcome.value_counts().to_dict()))
        if not key.endswith('_45'):
            for name,v in x.groupby('object'):
                per.append(dict(model=key[:5],subset=key[-2:],object=name,label=LABELS[name],**score(v)))
        for j in range(1,7):
            m=x[f'j{j}_ms']
            margin=x[f'joint{j}_close']
            joints.append(dict(model=key,joint=j,closed=margin.notna().sum(),near=(margin<5).sum(),strict=(margin<1).sum(),
                high=(x[f'j{j}_close_side']=='upper').sum(),low=(x[f'j{j}_close_side']=='lower').sum(),
                n=len(x),ever=(m>0).sum(),strict_ever=(x[f'joint{j}_min']<1).sum(),
                before=(x[f'j{j}_before_ms']>0).sum(),at_least_1s=(m>=1000).sum(),
                total_s=m.sum()/1000,high_s=x[f'j{j}_hi_ms'].sum()/1000,low_s=x[f'j{j}_lo_ms'].sum()/1000))
    pairs=[('w3_30','a3_30','45'),('w3_30','a3_30','26'),('w3_30','a3_30','19'),('w3_15','a3_15','26'),
           ('w2_15','a2_15','26'),('w3_15','w2_15','26'),('w3_30','w2_15','26'),('w3_30','w3_15','26')]
    for a,b,n in pairs:
        left,right=a+'_'+n,b+'_'+n
        if left in data and right in data:
            comp.append(compare(left+' - '+right,data[left],data[right]))
    for name,table in [('summary',rows),('joints',joints),('by_object',per),('pairs',comp),('outcomes',pd.DataFrame(outcomes).fillna(0))]:
        save(name,table)
    print(pd.DataFrame(rows)[['model','n','wins','rate','closed','near_at_close','near_ever','near_1s','wheel_1s','chassis','physx']].round(2).to_string(index=False))
    print(pd.DataFrame(comp).round(3).to_string(index=False))

if __name__=='__main__': main()
