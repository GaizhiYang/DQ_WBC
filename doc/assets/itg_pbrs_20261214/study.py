"""Read the matched Compact logs, draw training curves, and audit two frozen rollouts."""
import csv
from pathlib import Path
import sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'itg_weights_20261214'))
from logs import DEFAULT, HARD


def load(name):
    log = EventAccumulator(str(DEFAULT.parent / name), size_guidance={'scalars': 0}).Reload()
    rates = {k.split(' / ')[1]: {e.step: e.value for e in log.Scalars(k)}
             for k in log.Tags()['scalars'] if k.startswith('SuccessRate / ')}
    t = np.array(sorted(rates['total']))
    other = sorted(set(rates)-{'total'}-set(HARD))
    assert len(other) == 22
    def macro(names):
        return np.array([[rates[k][i] for k in names] for i in t]).mean(1)
    return np.stack((t, macro(['total']), macro(HARD), macro(other)), axis=1)


def plot(groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8))
    fig.subplots_adjust(top=.84, right=.97, left=.08, bottom=.14, wspace=.16, hspace=.38)
    for col, (title, off, on, maxstep) in enumerate(groups):
        for j, metric in enumerate(['全部物体', '难 8 类']):
            ax = axes[j, col]
            for arr, color, label in [(off,'#b35125','关闭塑形'),(on,'#007675','开启塑形')]:
                arr = arr[arr[:,0] <= maxstep]
                y = arr[:,j+1]*100
                x = arr[:,0]/1000
                ax.plot(x,y,color=color,alpha=.17,lw=1)
                avg = np.convolve(y,np.ones(5)/5,mode='valid')
                ax.plot(x[4:],avg,color=color,lw=2.3,label=label)
                ax.scatter(x[-1],avg[-1],color=color,s=16)
            ax.set_title(f'{title}   /   {metric}',fontproperties=font,loc='left',fontsize=12)
            ax.set_ylim(0,100 if col==0 else (65 if j==0 else 30))
            ax.set_xlim(0, maxstep/1000*1.03)
            ax.spines[['top','right','left']].set_visible(False)
            ax.grid(axis='y',alpha=.23)
            ax.tick_params(length=0,pad=6,colors='#364651')
            ax.spines['bottom'].set_color('#a5b4bd')
            if not col:
                ax.set_ylabel('稳持成功率 (%)',fontproperties=font)
    fig.text(.08,.93,'拦截时间塑形对训练的影响',fontproperties=font,fontsize=18,weight='bold')
    fig.legend(*axes[0,0].get_legend_handles_labels(),prop=font,loc='upper right',bbox_to_anchor=(.97,.984),ncol=2,frameon=False)
    fig.text(.08,.035,'横轴为训练步数（千步）。粗线为最近 5 个记录点的平均值，浅线为原始记录。各列仅展示两组共有的训练区间。训练种子 44。',fontproperties=font,color='#364651',fontsize=10)
    fig.savefig(HERE/'training.png',dpi=155)
    plt.close(fig)


def logs():
    groups=[]
    for suffix, title, ends in [('', '原配方', [6000,7440,9840,14400,20160]),
                               ('_rew', '低接近奖励，取消稳持高度奖励', [6000,7440])]:
        off=load(DEFAULT.name.replace('_compact','_noshape_compact')+suffix)
        on=load(DEFAULT.name+suffix)
        groups.append((title,off,on,ends[-1]))
        print(title,'off then on. Step, overall %, hard 8 %, remaining 22 %')
        for arr in (off,on):
            print('last',arr[-1,0],'first >=90%',next(iter(arr[arr[:,1]>=.9,0]),None))
            for end in ends:
                q=arr[(arr[:,0]<=end)&(arr[:,0]>end-1200)]
                assert len(q)==5
                print(end,(100*q[:,1:].mean(0)).round(3))
    plot(groups)


def paired(folder):
    results=[]
    for label in ['off','on']:
        with (folder/label/'episodes.csv').open() as f:
            rows=sorted(csv.DictReader(f),key=lambda r:int(r['env_id']))
        with np.load(folder/label/'trace_0.npz') as z:
            live=z['flags'][:,:,0]
            phi=z['x'][0,:,19]
            shaping=z['terms'][:,:,2]
            if label=='on':
                delta=(live*shaping*.99**np.arange(len(live))[:,None]).sum(0)+phi
                print('max discounted shaping sum error',np.abs(delta).max())
        ids=[(r['env_id'],r['object']) for r in rows]
        success=np.array([r['success']=='True' for r in rows])
        hard=np.array([r['object'] in HARD for r in rows])
        def val(k): return np.array([float(r[k] or 'nan') for r in rows])
        print(label, 'success (all/hard/rest)',[(success[q].sum(),q.sum()) for q in
              [np.ones_like(hard),hard,~hard]])
        for col in ['closure_s','closure_rel_speed_mps','tipped_before_lift','object_fell','chassis_collision']:
            if col in ('closure_s','closure_rel_speed_mps'):
                print(col,np.isfinite(val(col)).sum(),np.nanmean(val(col)))
            else:
                print(col,sum(r[col]=='True' for r in rows))
        results.append((ids,success,val('seconds'),val('closure_rel_speed_mps'),val('closure_s'),
                        val('closure_object_speed_mps'),val('base_path_m')))
    a,b=results
    assert a[0]==b[0]
    both=a[1]&b[1]
    print('off only, on only, both',(a[1]&~b[1]).sum(),(b[1]&~a[1]).sum(),both.sum())
    for obj in HARD:
        subset = np.array([o == obj for _,o in a[0]])
        print(obj, *(x[1][subset].sum() for x in results))
    near = np.isfinite(a[3]) & np.isfinite(b[3])
    for keep in (near, near & both):
        print('shared closure cases', keep.sum(), 'end s, relative m/s, close s, object m/s, base m')
        for x in results:
            print(*(v[keep].mean() for v in x[2:]))
    print('both successful, end s',*(x[2][both].mean() for x in results))


if __name__=='__main__':
    logs()
    if len(sys.argv)>1:
        paired(Path(sys.argv[1]))
