"""Measure concordance within object and split, on successes AND failures before closing."""
import gzip,csv
import numpy as np
from scipy.stats import rankdata
from preclose import D,save,C,summary
from contact import difference
def auc(cost,ok):
    a=ok.sum()
    b=len(ok)-a
    if a*b==0:
        return ''
    return round(float((rankdata(-cost)[ok].sum()-a*(a+1)/2)/(a*b)),5)
with gzip.open(D/'snapshots.csv.gz','rt') as f:
    data=list(csv.DictReader(f))
for r in data:
    for key in ['ok','lag']:
        r[key]=int(r[key])
    for key in ['dist_cm','jaw_deg','sec']:
        r[key]=float(r[key])
save('preclose.csv',list(summary(data)))
bank=np.load('DQ_high-level/data/asset/d1_shapes/inputs_v1.npz')
demo=np.load(D/'poses_tcp.npz')
rows=[]
for name in demo.files:
    g=bank['grasp/'+name].astype(float)
    g[:,:3,:3]=g[:,:3,:3]@C
    for lag in (1,3):
        selected=[r for r in data if r['object']==name and r['lag']==lag and r['run']=='offset']
        ok=np.array([r['ok'] for r in selected],bool)
        p=np.array([[float(r['p'+str(k)]) for k in range(3)] for r in selected])
        R=np.array([[float(r['r'+str(k)]) for k in range(9)] for r in selected]).reshape(-1,3,3)
        for src,ref in [('demo',demo[name]),('raw',g)]:
            d,a=difference(p,R,ref[:,:3,3],ref[:,:3,:3])
            x,y=(d/3)**2,(a/30)**2
            j=(x+y).min(1)
            near=d.argmin(1)
            idx=np.arange(len(ok))
            rows.append(dict(object=name,lag=lag,bank=src,n=len(ok),success=ok.sum(),xyz=auc(d.min(1),ok),
                ang=auc(a.min(1),ok),separate=auc(x.min(1)+y.min(1),ok),joint=auc(j,ok),dual=auc(-(.4/(1+x/100+y/4)+.6/(1+x+y)).max(1),ok),
                xyz_first=auc((x+y)[idx,near],ok),different_selection=(near!=(x+y).argmin(1)).sum()))
save('score.csv',rows)
for r in rows:
    if r['bank']=='demo':
        print(*r.values())


# A top-1 test. Which candidate chosen before closure resembles the measured later contact?
# The reference consists of 8 poses per object, from front/left/right only.
zz=np.load(D/"contacts.npz")
result=[]
details=[]
for src in ['offset','random']:
    labels={int(e):i for i,e in enumerate(zz[src+'_env'])}
    if src!='offset':
        # The optional random snapshot file is separate from the 4-run grid.
        if not (D/'natural.csv.gz').exists():
            continue
        with gzip.open(D/'natural.csv.gz','rt') as f:
            scene=list(csv.DictReader(f))
    else:
        scene=[s for s in data if s['run']==src]
    for name in demo.files:
        ref=demo[name]
        for lag in (1,3):
            sel=[s for s in scene if s["object"]==name and int(s["lag"])==lag and int(s['env_id']) in labels]
            ii=np.array([labels[int(s['env_id'])] for s in sel])
            delta_t=(zz[src+'_lo'][ii]+1-np.array([int(s['tick']) for s in sel]))*.02
            assert np.all(zz[src+'_name'][ii]==name) and all(int(s['ok'])==1 for s in sel)
            p=np.array([[float(s['p'+str(k)]) for k in range(3)] for s in sel])
            R=np.array([[float(s['r'+str(k)]) for k in range(9)] for s in sel]).reshape(-1,3,3)
            d,a=difference(p,R,ref[:,:3,3],ref[:,:3,:3])
            dp,da=difference(zz[src+'_pos'][ii],zz[src+'_rot'][ii],ref[:,:3,3],ref[:,:3,:3])
            idx=np.where(delta_t>0)[0]
            assert len(idx)==len(sel)
            match=(dp<3)&(da<30)
            ydot=(R[:,None,:,1]*ref[None,:,:3,1]).sum(-1)
            zdot=(R[:,None,:,2]*ref[None,:,:3,2]).sum(-1)
            ey=np.degrees(np.arccos(abs(ydot).clip(0,1)))
            ez=np.degrees(np.arccos(zdot.clip(-1,1)))
            choose=lambda ang: ((d/3)**2+(ang/30)**2).argmin(1)
            decisions={'position' :d.argmin(1),'orientation':a.argmin(1),'joint':choose(a),'pos_jaw':choose(ey),'pos_forward':choose(ez),'dual':(.4/(1+(d/30)**2+(a/60)**2)+.6/(1+(d/3)**2+(a/30)**2)).argmax(1)}
            pos,ori,joint,py,pz,dual=[match[idx,decisions[method]] for method in decisions]
            upper=match.any(1)
            result.append(dict(run=src,object=name,lag=lag,n=len(idx),pos=pos.sum(),rot=ori.sum(),joint=joint.sum(),
                dual=dual.sum(),pos_jaw=py.sum(),pos_forward=pz.sum(),any_hit=upper.sum(),both=(pos&joint).sum(),pos_only=(pos&~joint).sum(),joint_only=(~pos&joint).sum(),
                pos_not_dual=(pos&~dual).sum(),dual_not_pos=(dual&~pos).sum()))
            for i in idx:
                details.append(dict(run=src,object=name,env_id=sel[i]['env_id'],lag=lag,sec_to_contact=round(delta_t[i],3),
                    **{t:ids[i] for t,ids in decisions.items()},**{t+'_hit':int(match[i,ids[i]]) for t,ids in decisions.items()},
                    **{t+'_cm':round(dp[i,ids[i]],3) for t,ids in decisions.items()},
                    **{t+'_deg':round(da[i,ids[i]],3) for t,ids in decisions.items()}))
save('selection.csv',result)
save('selected.csv',details)
for src in ('offset','random'):
    for lag in [1,3]:
        print(src,lag,[sum(r[k] for r in result if r['run']==src and r['lag']==lag)
              for k in ['n','pos','rot','joint','dual','pos_jaw','pos_forward','any_hit','pos_not_dual','dual_not_pos']])

