"""Read existing 9k rollouts and optional sidecar grid measurement. Python + NumPy."""
from pathlib import Path
import csv,io,json,sys,zipfile
import numpy as np

D=Path(__file__).resolve().parent
HARD='pitcher power_drill book_holder_3 lipton_tea sugar_box plate_holder phillips_screwdriver plastic_banana'.split()

def stdrows(rows):
    return sorted(rows,key=lambda x:(int(x['wave']),int(x['env_id'])))

def read_archive():
    out={}
    with zipfile.ZipFile(D.parent/'itg_hold_20261213'/'review.zip') as src:
        for name in ['C','pos','pose']:
            r=stdrows(csv.DictReader(io.StringIO(src.read(name+'/episodes.csv').decode())))
            z=dict(np.load(io.BytesIO(src.read(name+'/diagnostics.npz')),allow_pickle=False))
            assert len(r)==3000 and len(set((x['wave'],x['env_id']) for x in r))==3000
            for key in ['wave','env_id']:
                assert np.array_equal(z[key],[int(x[key]) for x in r])
            for k,col in [('duration','seconds'),('lift','first_lift_s'),('post','closure_s')]:
                assert np.allclose(z[k],[float(x[col] or 'nan') for x in r],equal_nan=True)
            z['obj']=np.array([x['object'] for x in r])
            z['success']=np.array([x['success']=='True' for x in r])
            z['vis']=np.array([x['visible_at_closure']=='True' for x in r])
            z['holdtime']=np.where(z['success'],z['duration'],np.inf)
            out[name]=z
            if name!='C':
                for key in ['wave','env_id','obj']:
                    assert np.array_equal(z[key],out['C'][key])
    return out

def metrics(a,idx):
    s=a['success'][idx]
    k=np.isfinite(a['post'][idx])
    u=np.isfinite(a['lift'][idx])
    return [len(s),s.sum(),(a['holdtime'][idx]<=5).sum(),(~s&~k).sum(),(~s&k&~u).sum(),(~s&k&u).sum(),k.sum(),a['vis'][idx].sum()]

def shape(a,b):
    return .99*(1-b/8)-(1-a/8)

def describe(f):
    return dict(n=len(f),abs_median=np.median(abs(f)),rms=np.mean(f*f)**.5,absmax=max(abs(f)),
                over_02=(abs(f)>.2).sum(),sq_share_02=(f[abs(f)>.2]**2).sum()/(f*f).sum())

def archive_audit():
    data=read_archive()
    c,p=data['C'],data['pos']
    assert np.all(np.unique(c['obj'],return_counts=True)[1]==100)
    hard=np.isin(c['obj'],HARD)
    assert hard.sum()==800
    subsets={'all':np.ones(len(hard),bool),'hard':hard,'other':~hard}
    with open(D/'breakdown.csv','w') as f:
        w=csv.writer(f)
        w.writerow('group policy n held held_by_5s fail_no_closure fail_closure_no_lift fail_after_lift closures visible_post_closure'.split())
        for o,i in list(subsets.items())+[(o,c['obj']==o) for o in sorted(set(c['obj']))]:
            for name,a in data.items():
                w.writerow([o,name]+metrics(a,i))
    stats={}
    for o,i in subsets.items():
        k=i&np.isfinite(c['pre'])&np.isfinite(p['pre'])
        diff=p['min_dist_pre'][k]-c['min_dist_pre'][k]
        dv=p['pre_x'][k,1]-c['pre_x'][k,1]
        j=i&p['success']&c['success']
        stats[o]={'common_success':j.sum(),'held_earlier_mean_s':(c['duration'][j]-p['duration'][j]).mean(),
                  'common_close':k.sum(),'median_d_diff_mm':1000*np.median(diff),'median_v_diff_mps':np.median(dv),
                  'closer_fraction':(diff<0).mean(),'slower_fraction':(dv<0).mean()}
    deltas={k:int(p['success'][p['obj']==k].sum()-c['success'][c['obj']==k].sum()) for k in sorted(set(p['obj']))}
    stats['gain_by_object']=sorted(deltas.items(),key=lambda x:-x[1])
    stats['initial_max_obj_pos_diff_m']=np.linalg.norm(c['initial'][:,7:10]-p['initial'][:,7:10],axis=-1).max()
    assert c['active4'].all() and p['active4'].all()
    stats['C_speed_tertiles_pp']=[100*(p['success'][i].mean()-c['success'][i].mean()) for i in np.array_split(np.argsort(c['state4'][:,2]),3)]
    # Standalone diagnostic on an existing checkpoint, only nonterminal closings before first lift.
    m=np.isfinite(p['post'])&(p['duration']>p['post'])&(~np.isfinite(p['lift'])|(p['lift']>p['post']))
    before,after=[p[v][m].astype(float) for v in ('pre_x','post_x')]
    for col,name in [(3,'dynamic'),(4,'static')]:
        f=shape(before[:,col],after[:,col])
        stats[name]=describe(f)
        if col==3:
            back=(before[:,col]>4.5)|(after[:,col]>4.5)
            stats[name].update(fallback=back.sum(),sq_share_fallback=(f[back]**2).sum()/(f*f).sum())
    i=np.where((p['wave']==0)&(p['env_id']==184))[0].item()
    assert m[i]
    stats['example']={'object':p['obj'][i],'held':p['success'][i].item(),
        'tau_static_margin':[p[k][i,3:6].tolist() for k in ('prev_x','pre_x','post_x')]}
    return stats

def tau(m,h):
    hit=m>=0
    k=hit.argmax(-1)
    j=np.maximum(k-1,0)
    def at(index):
        return np.take_along_axis(m,index[...,None],axis=-1)[...,0]
    lo,hi=at(j),at(k)
    frac=(-lo/np.maximum(hi-lo,1e-6)).clip(0,1)
    return np.where(hit.any(-1),h[j]+(h[k]-h[j])*frac,h[-1]-m[...,-1]).clip(0,8)

def grid_audit(folder):
    z=dict(np.load(folder/'grid_0.npz',allow_pickle=False))
    h,m=z['h'].astype(float),z['m'].astype(float)
    with open(folder/'episodes.csv') as f: r=stdrows(csv.DictReader(f))
    live,lift,close=z['flags'].transpose((2,0,1))
    assert np.array_equal(live.sum(0),[int(x['steps']) for x in r]) and len(r)==1020
    assert np.array_equal(close.sum(0),[int(x['closure_found']=='True') for x in r])
    assert np.array_equal(lift.any(0),[int(x['ever_lifted']=='True') for x in r])
    assert np.all(np.isfinite(m[1:][live])) and np.isfinite(m[0]).all()
    over=live&~np.vstack((live[1:],np.zeros_like(live[:1])))
    # Every live transition prior to first lift, excluding the transition that lifts or terminates.
    idx=live&~over&~np.maximum.accumulate(lift,axis=0)
    ts={str(q):tau(m[:,:,::q],h[::q]) for q in [4,2,1]}
    ts['static']=-m[:,:,0]
    base=ts['4']
    err=np.nanmax(abs(base-z['tau']))
    check=abs((1-base[1:]/8)-z['phi'][1:])[idx]
    summary={'episodes':len(r),'held':sum(x['success']=='True' for x in r),'live_steps':live.sum(),
        'tau_max_diff_s':err,'phi_max_diff':check.max(),'n_checks':len(check)}
    assert err<.002 and check.max()<.0003
    # Same transitions, same carrier, same trained model; use grids nested by construction.
    preclose=idx&~np.maximum.accumulate(close,axis=0)
    summary['any_preclose_jump_gt_1s_episodes']=((abs(np.diff(base,axis=0))>1)&preclose).any(0).sum()
    for phase,mask in [('all_pre_lift',idx),('before_command',preclose),('command',idx&close),
                       ('far',idx&(z['dist'][:-1]>.5)),('near',idx&(z['dist'][:-1]<.2))]:
        d={}
        mg=m[:-1,:,::4][mask]
        d['any_margin_decrease']=(np.diff(mg,axis=-1)<-1e-5).any(-1).sum()
        d['hit_then_miss']=((mg[:,:-1]>=0)&(mg[:,1:]<0)).any(-1).sum()
        d['pre_coarse_miss_fine_hit']=((mg.max(-1)<0)&(m[:-1][mask].max(-1)>=0)).sum()
        for name,v in ts.items():
            a,b=v[:-1][mask],v[1:][mask]
            f=shape(a,b)
            diff=abs(a-base[:-1][mask])
            d[name]={**describe(f),'tau_diff_median':np.median(diff),'tau_diff_p95':np.quantile(diff,.95),
                'tau_diff_over_015':(diff>.15).sum(),'tau_diff_over_1':(diff>1).sum(),
                'one_step_jumps_over_1':(abs(b-a)>1).sum(),'fallback_pre':(a>4.5).sum()}
        summary[phase]=d
    return summary

if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else D/'level03'
    report={'archive':archive_audit()}
    if (folder/'episodes.csv').exists():
        report['grid']=grid_audit(folder)
    dest=folder/'audit.json' if 'grid' in report else D/'archive.json'
    dest.write_text(json.dumps(report,indent=2,default=lambda a:a.item(),allow_nan=False)+'\n')
    print(dest)
