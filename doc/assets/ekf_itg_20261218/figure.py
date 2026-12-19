"""Plot paired, physical trajectories for two illustrative episodes, no image assets."""
from pathlib import Path
import sys,os
import numpy as np
import torch
from replay import load,quat_to_matrix,write_csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
regular='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
bold=regular.replace('Regular','Bold')
def font(w='normal',n=11):
    return fm.FontProperties(fname=bold if w=='bold' else regular,size=n)
NAV='#18354d';TEAL='#087a74';ORANGE='#cc542b';GRAY='#4c6172'
def speedcurve(a,idx,e):
    f=torch.as_tensor(a.low[idx,e,:7])
    ee=torch.as_tensor(a.low[idx,e,7:10])
    off=torch.as_tensor(a.grasps[e%45])
    vec=(quat_to_matrix(f[:,3:])@off.T).transpose(1,2)
    return (f[:,None,:3]+vec-ee[:,None,:]).norm(dim=-1).amin(-1).numpy()*100
def draw(p,dest):
    a=load(p/'w2-switch-38137-12-read')
    b=load(p/'w2-switch-38137-12-pause')
    d=dict(np.load(p/'w2-switch-38137-12-pause'/'effect.npz'))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':NAV,
                         'axes.edgecolor':'#ccd9dc','axes.labelcolor':GRAY,'xtick.color':GRAY,'ytick.color':GRAY})
    fig=plt.figure(figsize=(12.6,5.9),facecolor='#f7f9f9')
    data=[]
    def head(x,y,s,size=11,weight='normal',color=NAV):
        fig.text(x,y,s,fontproperties=font(weight,size),color=color,ha='left',va='center')
    head(.049,.93,'同样相距约 27 厘米，少走一拍的代价有多大？',20,'bold')
    head(.05,.86,'同一种物体 blue_moon，变速传送带。每一栏里，两次仿真从完全相同的状态出发。虚线标出 0.60 秒截止时刻。',11,color=GRAY)
    head(.05,.774,'原策略',12,'bold',TEAL)
    head(.149,.774,'一拍内底盘指令和手臂增量清零',12,'bold',ORANGE)
    head(.496,.774,'纵轴为末端到最近候选抓点的距离（厘米），进入浅绿色区域记为到位。',10,color=GRAY)
    for col,e in enumerate((377,197)):
        i=np.flatnonzero(d['e']==e)[0]
        k=d['k'][i];step=d['dt'][i]
        assert np.all(a.obj[k,e]==b.obj[k,e]) and np.all(a.ee[k,e]==b.ee[k,e])
        x=.064+col*.478
        t=np.arange(0,46)
        idx=a.ticks[k]+t-1
        orig,alt=[speedcurve(z,idx,e) for z in (a,b)]
        t0,t1=[np.flatnonzero(dist<5)[0] for dist in (orig,alt)]
        assert t0==d['cand5_t0'][i] and t1==d['cand5_t1'][i]
        margin=int(round(1000*d['m_ekf'][i,1]))
        for tick,u,v in zip(t,orig,alt):
            data.append(dict(case='w2-switch',seed=38137,env=e,object=a.names[e%45],k=k,origin_s=round(a.ticks[k]*.02,2),dt_ms=step*20,
              time_ms=tick*20,normal_cm=round(float(u),5),paused_cm=round(float(v),5),
              margin_600_ms=margin,normal_success=int(d['s0'][i]),paused_success=int(d['s1'][i])))
        head(x,.682,'回合 %d    手到物体 %.1f cm    预计余量 %d ms'%(e,100*d['distance'][i],margin),12,'bold')
        ax=fig.add_axes([x,.249,.41,.387],facecolor='white')
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.axhspan(0,5,color='#d8f1e9',zorder=0)
        ax.set_xlim(0,.9);ax.set_ylim(0,31)
        ax.set_xticks([0,.15,.30,.45,.60,.75,.90]);ax.set_yticks([0,5,10,15,20,25,30])
        ax.set_xticklabels(['0','0.15','0.30','0.45','0.60','0.75','0.90 s'])
        ax.grid(axis='y',color='#e2e9ea',linewidth=.8)
        ax.axvline(.6,ls=(0,(3,3)),color=GRAY,lw=1.4)
        for val,color,entry in [(alt,ORANGE,t1),(orig,TEAL,t0)]:
            ax.plot(t*.02,val,color=color,linewidth=2.5)
            ax.scatter([entry*.02],[val[entry]],s=50,c=color,zorder=9,edgecolors='white',linewidth=.8)
            ax.text(entry*.02,val[entry]+2.7,'%.2f s'%(entry*.02),fontsize=10,fontweight='bold',color=color,ha='center',
                    bbox=dict(boxstyle='round,pad=.14',fc='white',ec='none',alpha=.9))
        head(x,.142,'少走 %d ms，首次到位从 %.2f 秒变为 %.2f 秒。'%(step*20,t0*.02,t1*.02),11)
        head(x,.079,'错过 0.60 秒，原来抓稳，少一拍后物体掉落。' if not d['s1'][i] else '仍赶在 0.60 秒前，两次都抓稳。',11,'bold',ORANGE if not d['s1'][i] else TEAL)
    fig.savefig(dest/'examples.png',dpi=165,facecolor=fig.get_facecolor())
    plt.close(fig)
    write_csv(dest/'examples.csv',data)
if __name__=='__main__':draw(Path(sys.argv[1]),Path(sys.argv[2]))

