from pathlib import Path
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
grid=pd.read_csv(D/'grid.csv')
live=pd.concat([pd.read_csv(D/f'live_{n}.csv') for n in (26,19)],ignore_index=True)
assert grid.shape[0]==1080 and (grid.groupby('object').top_v2.first().sum()==956)
assert not live.duplicated(['object','slot','phase']).any()
cols=[]
for key,x in [('grid',grid), *live.groupby('phase')]:
    for col in x.columns:
        if not col.startswith(('point_','path_')) or 'chosen' in col or 'corrected' in col: continue
        y=x[col]
        cols.append(dict(phase=key,test=col,n=len(y),mean=y.mean(),median=y.median(),zero=(y==0).sum(),
                         under5=(y<5).sum(),at_least_one=(y>0).mean()))
    if key=='grid':continue
    z=x.point_v3_down
    print(key, 'n wins chosen either corrected nonempty_miss',
          len(x),x.success.sum(),x.point_chosen.sum(),x.point_either_chosen.sum(),x.point_corrected.sum(),
          ((z>0)&(x.point_chosen==0)).sum())
    print(pd.crosstab(z==0,x.success))
    print(pd.crosstab([x.point_chosen,x.point_corrected],x.success))
    print(pd.crosstab(x.point_v2_cmd==0,z==0))
    for flag in [x.horizon_s==0,x.horizon_s>0]:
        sub=x[flag]
        print(len(sub),sub.point_v3_down.mean(),sub.point_chosen.mean(),sub.point_corrected.mean(),sub.success.mean())
summ=pd.DataFrame(cols)
summ.to_csv(D/'counts.csv',index=False,float_format='%.6g')
print(summ.query('phase=="lock" or phase=="grid"').round(2).to_string(index=False))
lock=live[live.phase=='lock'].copy()
lock['empty']=lock.point_v3_down==0
lock['few']=lock.point_v3_down<5
per=lock.groupby('object').agg(dict(success=['size','sum'],empty='sum',few='sum',point_v2_cmd='mean',point_v3_cmd='mean',
                                 point_v3_down='mean',point_v3_both='mean',point_chosen='sum',point_corrected='sum',path_v3_down='mean'))
per.columns=['lock_n','wins','empty','under5','V2_cmd','V3_cmd','V3_down','V3_both','chosen','corrected','three_point_down']
per=per.join(grid.groupby('object').agg(top_v2=('top_v2','first'),grid_v2=('path_v2_both','mean'),
              grid_v3=('path_v3_both','mean'),grid_down=('path_v3_down','mean')))
per.to_csv(D/'objects.csv',float_format='%.6g')
print(per.sort_values('empty',ascending=False).iloc[:8,:9].round(2).to_string())

# Same 26 objects, two different checkpoints. Use the arm pose and horizon at each actual lock.
windows=[]
for run in ('early_26','live_26','live_19','live_45'):
    f=live if run=='live_45' else pd.read_csv(D/f'{run}.csv')
    q=f.loc[f.phase=='lock']
    windows.append(dict(run=run,n=len(q),wins=q.success.sum(),v2_cmd=q.point_v2_cmd.mean(),
        v3_cmd=q.point_v3_cmd.mean(),xdown=q.point_v3_down.mean(),empty=(q.point_v3_down==0).sum(),
        empty_all=(q.point_anytime==0).sum(),under5=(q.point_v3_down<5).sum(),
        selected=q.point_chosen.mean(),corrected=q.point_corrected.mean(),rotation_deg=q.rot_deg.mean()))
pd.DataFrame(windows).to_csv(D/'checkpoints.csv',index=False,float_format='%.7g')
