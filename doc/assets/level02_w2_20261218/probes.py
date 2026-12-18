"""Check timing against candidate entry and test inference-time forecast substitution."""
from study import load,save,out,ci,raw
import re,csv
import numpy as np

def timing():
    def read(tag):
        p=next(out.glob('ed992c5-I30000-*'+tag+'.time.csv.gz'))
        return np.genfromtxt(p,delimiter=',',names=True,dtype=None,encoding='utf8')
    tr=read('natural')
    rows=[]
    # Least absolute error, one positive scale fitted per estimator across all five stages.
    def fit(x,y):
        ok=np.isfinite(x+y)&(x>0)
        x=x[ok];y=y[ok]
        rank=np.argsort(y/x)
        q=np.searchsorted(np.cumsum(x[rank]),x.sum()/2)
        return (y/x)[rank[q]]
    for tag,z in [('natural',tr),('slow',read('slow')),('fast',read('fast'))]:
        for radius in ['y05','y03','y10']:
            for method in ['ITG','T0','ONE','FIX','d']:
                scale=fit(tr[method],tr[radius])
                for k in [0,4,8,12,16,20]:
                    window=(z['k']==k)|(k==0)
                    ok=np.isfinite(z[radius])&window
                    y=z[radius][ok];x=z[method][ok]
                    err=x*(2 if method=='d' else 1)-y
                    rows.append(dict(tag=tag,radius=radius,method=method,step=k,n=len(y),eligible=window.sum(),
                        observed_s=np.median(y),raw_abs_med=np.median(abs(err)),raw_mae=abs(err).mean(),
                        fit=scale,scaled_mae=abs(scale*x-y).mean(),scaled_abs_med=np.median(abs(scale*x-y)),
                        scaled_bias=np.median(scale*x-y)))
    save('timing_eval.csv',rows)

def masks(m):
    rows=[]
    scores={}
    for tag,k in [('natural',0),('early',4),('near',16)]:
        folder='ed992c5-'+m+'30000-31001-'+tag
        if not (raw/folder/'pass').exists():continue
        x,init,t,h=load(folder)
        log=(raw/(folder+'.log')).read_text()
        altered=int(re.search('altered valid forecast frames ([0-9]+)',log)[1])
        if tag=='natural':
            ref=x;original=init;H=h;clock=t
        L=min(len(t),len(clock))
        assert np.array_equal(t[:L],clock[:L]) and np.array_equal(init,original)
        start_delta=np.max(abs(h[:k+1]-H[:k+1]))
        scores[tag]=x
        print(m,tag,'altered',altered,'prefix diff',start_delta)
        assert start_delta<1.e-5 and altered==(6 if k else 0)*len(init)
        for group,ok in [('all',x['id']>=0),('+Y',x['y']>0),('-Y',x['y']<0),('slow',abs(x['speed0'])<.4),('fast',abs(x['speed0'])>=.4)]:
            dif=x['held'][ok]-ref['held'][ok]
            lo,hi=ci(dif,x['object'][ok])
            rec=dict(mode=tag,group=group,n=ok.sum(),first=t[k],last=t[k+5] if k else 0,held=x['held'][ok].sum(),
                gained=(dif>0).sum(),lost=(dif<0).sum(),delta_pp=dif.mean()*100,lo=lo*100,hi=hi*100,
                lift=x['lift'][ok].sum(),phys=(x['outcome'][ok]=='physics_failed').sum())
            for key in ['qs4_10','q_pick','lag10','hires20','pre_g','hires_vy']:
                use=ok&np.isfinite(x[key]+ref[key])
                rec[key+'_n']=use.sum()
                rec[key]=np.median(x[key][use])
                rec[key+'_original']=np.median(ref[key][use])
            rows.append(rec)
    save('mask_'+m+'.csv',rows)
    return scores
if __name__=='__main__':
    timing()
    g,i=masks('G'),masks('I')
    compare=[]
    for mode in ['natural','early','near']:
        if mode not in g or mode not in i: continue
        a,b=g[mode],i[mode]
        base=i['natural']['held']-g['natural']['held']
        gap=b['held']-a['held']
        lo,hi=100*ci(gap-base,a['object'])
        compare.append(dict(mode=mode,G=a['held'].sum(),I=b['held'].sum(),gap_pp=gap.mean()*100,
            change_pp=(gap-base).mean()*100,lo=lo,hi=hi,valid_G=1-(a['outcome']=='physics_failed').mean(),
            valid_I=1-(b['outcome']=='physics_failed').mean()))
    save('mask_comparison.csv',compare)

