"""Analyze 2x2 swaps and one-control-step postponement for frozen policies."""
import argparse,json
from pathlib import Path
from paired import (np,HERE,RAW,read,save,col,deadline,matching,metrics,masks,compare,sensitivity)
from collect import BASE30,ROOT,NAMES,archive,hashfile
CASES=('II','BB','IB','BI','Iwait','Bwait')
def pack(source):
    for label in CASES:
        folder=source/label
        info=json.loads((folder/'design.json').read_text())
        assert info['case']==label and info['scaler_B_unchanged'] and not info['stop_pick']
        assert info['other_sha256']==hashfile(BASE30/NAMES['B30']/'checkpoints'/'agent_20000.pt')
        assert info['seed']==11621 and info['episodes_per_object']==48
        ckpt=BASE30/NAMES['I30']/'checkpoints'/'agent_20000.pt'
        md=dict(source='transfer/'+label,raw_sha256=hashfile(folder/'episodes.csv'),
                checkpoint_sha256=hashfile(ckpt),checkpoint_path=str(ckpt.relative_to(ROOT)),metadata=info)
        archive((folder/'episodes.csv').read_bytes(),RAW/'transfer'/(label+'.csv.gz'))
        archive(json.dumps(md,indent=2).encode(),RAW/'transfer'/(label+'.metadata.json.gz'))
def main(out):
    out.mkdir(exist_ok=True,parents=True)
    d={label:read('transfer',label) for label in CASES}
    msk=dict(masks('transfer',d['II']))
    records=[];results=[];contrasts=[];checks=[];sens=[];by_object=[]
    for tag,a in d.items():
        assert a['k']==d['II']['k'] and len(a['k'])==1440
        assert set(col(a['r'],'scene',int))=={11621,11622}
        assert set(col(a['r'],'case',str))=={tag}
        for obj in sorted(set(a['obj'])):
            m=a['obj']==obj
            by_object.append(dict(case=tag,object=obj,**metrics(a,m)))
        for name,m in msk.items():
            trig=col(a['r'],'trigger_step',int)[m]
            r=dict(case=tag,subset=name,triggered=int(sum(trig!=0)),**metrics(a,m))
            r.update(opp_sign_fraction=col(a['r'],'grip_disagreement')[m].mean(),
                     abs_grip_gap=col(a['r'],'grip_mean_abs_difference')[m].mean())
            records.append(r)
            if name in ['all','hard8']:
                print(tag,name,r['n'],r['S'],r['by4.5'],r['by6'],round(r['G99']*100,2),
                      r['triggered'],r['closed'],round(r['pre_rel_mps'],3),round(r['closure_s'],3))
    for A,B in [('II','BB'),('IB','BB'),('BI','BB'),('II','BI'),('II','IB'),('Iwait','II'),('Bwait','BB')]:
        a,b=d[A],d[B]
        f=matching(a,b)
        assert f['same_clock20']==1.
        checks.append(dict(A=A,B=B,**f))
        sens.extend(dict(A=A,B=B,**r) for r in sensitivity(a,b))
        for name,m in msk.items():
            cur=compare(a,b,m)
            if A.endswith('wait'):
                x,y=col(a['r'],'trigger_step',int),col(b['r'],'trigger_step',int)
                cur['same_trigger']=np.mean(x[m]==y[m])
                cur['common_triggered']=((x>0)&(y>0)&m).sum()
            results.append(dict(A=A,B=B,subset=name,**cur))
    for name,m in msk.items():
        for outcome in ('final','by4.5','by6','G99'):
            def metric(tag):
                a=d[tag]
                if outcome=='final':s=a['s']
                elif outcome=='G99':s=a['s']*.99**(a['n']-1)
                else:s=deadline(a['h'],float(outcome[2:]))
                return np.mean(s[m])*100
            ii,bb,ib,bi=map(metric,CASES[:4])
            contrasts.append(dict(subset=name,metric=outcome,II=ii,BB=bb,IB=ib,BI=bi,
                  move_I_vs_B_with_B_grip=ib-bb,move_I_vs_B_with_I_grip=ii-bi,
                  grip_I_vs_B_with_B_move=bi-bb,grip_I_vs_B_with_I_move=ii-ib,
                  interaction=ii-ib-bi+bb,mean_move=.5*(ii-bi+ib-bb),mean_grip=.5*(ii-ib+bi-bb),
                  Iwait_delta=metric('Iwait')-ii,Bwait_delta=metric('Bwait')-bb))
    for suffix,rows in [('totals',records),('objects',by_object),('pairs',results),('effects',contrasts),('matches',checks),('sensitivity',sens)]:
        save(out/('transfer_'+suffix+'.csv'),rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',nargs='?',type=Path,default=HERE)
    p.add_argument('--pack',type=Path)
    args=p.parse_args()
    if args.pack:pack(args.pack)
    main(args.output)
