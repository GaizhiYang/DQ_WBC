"""Prespecified diagnostic variables (see diagnostic_design.txt). No policy training."""
import numpy as np
from paired import (HERE,RAW,read,save,col,metrics,deadline,matching,masks,DEAD)
from pathlib import Path
import csv,sys
MODES=['still','cross18','cross43','away18','away43','toward43','standard']
def get_outcomes(a):
    s=a['s']
    return dict(final=s.astype(float),G99=s*.99**(a['n']-1),**{'F'+str(d):deadline(a['h'],d).astype(float) for d in DEAD})
def combine(a,b,choose):
    return {k:np.where(choose,a[k],b[k]) for k in a}
def add_selector(out):
    baseline='esra_pos_nosup_noshape_compact_multi30_s44'
    t={row['object']:float(row['w20160']) for row in csv.DictReader(open(HERE/'training_objects.csv')) if row['run']==baseline}
    assert len(t)==30
    save(out/'groups30.csv',[dict(object=o,train_B_19200_20160=t[o],selected90=int(t[o]<.90)) for o in sorted(t,key=t.get)])
    groups=['std','hard']+['speed30_'+mode for mode in MODES if (RAW/('speed30_'+mode)/'B30.csv.gz').exists()]
    rows=[]
    def metric(vals,z):
        return dict(final=vals['final'][z].mean(),G99=vals['G99'][z].mean(),by4_5=vals['F4.5'][z].mean(),by6=vals['F6'][z].mean())
    for g in groups:
        a,b=read(g,'I30'),read(g,'B30')
        assert a['k']==b['k']
        r=np.array([t[o] for o in a['obj']])
        wave=col(a['r'],'wave',int)
        x,y=get_outcomes(a),get_outcomes(b)
        for cutoff in (.80,.90,.95):
            active=r<cutoff
            c=combine(x,y,active)
            n=active.mean()
            # Uniformly pick the same number of object identities without looking at their outcomes.
            rnd={k:n*x[k]+(1-n)*y[k] for k in x}
            sets={'all':np.ones(len(r),bool),'risky':active,'others':~active}
            if wave.max()>0:sets.update({'wave'+str(j):wave==j for j in np.unique(wave)})
            for sub,mask in sets.items():
                if not mask.any():continue
                for who,vals in [('I30',x),('B30',y),('select',c),('equal_size_random',rnd)]:
                    f=dict(group=g,cutoff=cutoff,n_selected=len(set(a['obj'][active])),subset=sub,N=mask.sum(),
                           model=who,**metric(vals,mask),**{k:v[mask].sum() for k,v in vals.items() if k.startswith('F')})
                    rows.append(f)
    save(out/'selection.csv',rows)
def add_interactions(out):
    rows=[]
    for which,A,B in [('30','I30','B30'),('45','I45','C45')]:
        by={}
        for mode in MODES:
            g='speed'+which+'_'+mode
            if not (RAW/g/(B+'.csv.gz')).exists():continue
            a,b=read(g,A),read(g,B)
            assert a['k']==b['k']
            if by:assert a['k']==ref['k']
            ref=a
            x,y=get_outcomes(a),get_outcomes(b)
            by[mode]={k:x[k]-y[k] for k in x}
        if len(by)!=len(MODES):continue
        w=col(ref['r'],'wave',int)
        for key in ('final','G99','F4.5','F6'):
            d={m:by[m][key]*100 for m in MODES}
            d['cross_high_minus_low']=d['cross43']-d['cross18']
            d['away_high_minus_low']=d['away43']-d['away18']
            d['interaction']=d['cross_high_minus_low']-d['away_high_minus_low']
            d['cross_minus_still']=d['cross43']-d['still']
            d['away_minus_still']=d['away43']-d['still']
            d['native_minus_still']=d['standard']-d['still']
            for sub,mask in masks('speed'+which,ref):
                objs=sorted(set(ref['obj'][mask]))
                idx=np.random.default_rng(2288).integers(0,len(objs),(10000,len(objs)))
                for test,arr in d.items():
                    o=np.array([arr[mask&(ref['obj']==k)].mean() for k in objs])
                    assert abs(o.mean()-arr[mask].mean())<1.e-9
                    lo,hi=np.percentile(o[idx].mean(1),[2.5,97.5])
                    rows.append(dict(A=A,B=B,metric=key,subset=sub,test=test,delta_x100=o.mean(),
                                     boot_lo=lo,boot_hi=hi,n_obj=len(o),n_cases=int(mask.sum())))
    save(out/'interactions.csv',rows)
if __name__=='__main__':
    out=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    out.mkdir(exist_ok=True,parents=True)
    add_selector(out)
    add_interactions(out)
