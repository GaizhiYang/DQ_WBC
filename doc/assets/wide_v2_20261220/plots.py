"""Figures from the per-episode measurements and logged windows, without Isaac Gym."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager

D = Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[2]/'DQ_high-level'))
from tools.visualize_d1_grasps import LABELS
mpl.rcParams.update({'font.family':font_manager.FontProperties(
    fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),
    'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.bottom':False,'axes.spines.left':False,'xtick.major.size':0,
    'ytick.major.size':0,'axes.axisbelow':True,'font.size':11,'figure.dpi':140})
base,wide,down,ink,grey='#47709d','#008477','#c15027','#123348','#50667b'
c=pd.read_csv(D/'train_curves.csv')
tab=pd.read_csv(D/'object_comparison.csv').set_index('object')


def title(f,txt,sub):
    f.text(.045,.955,txt,fontsize=19,color=ink)
    f.text(.045,.918,sub,fontsize=11,color=grey)


def training():
    fig=plt.figure(figsize=(11.5,12.0))
    title(fig,'Wide 在 15k 领先 4.34 个百分点，收益集中在少数物体',
          'Level02  ·  V2 候选库  ·  26 件等权  ·  训练种子 44。折线取最近 10 个记录点均值。')
    ax=fig.add_axes([.105,.710,.835,.168])
    for label,color,text in [('aligned',base,'Aligned'),('wide',wide,'Wide')]:
        x=c[c.model==label]
        ax.plot(x.step/1000,x.macro.rolling(10,min_periods=1).mean(),color=color,lw=2.5,label=text)
    ax.axvline(15,color='#869baa',lw=1.2,ls='--')
    ax.set(xlim=(0,30.1),ylim=(-1,91),yticks=range(0,91,20),ylabel='平均抓稳率 (%)')
    ax.grid(axis='y',color='#dbe4ec')
    ax.text(15.45,7,'共同对照点 15k',color=grey)
    ax.text(29.9,67,'Aligned 30k   82.27%',ha='right',color=base)
    ax.text(26.6,-19,'训练步数 (千步)',color=grey)
    ax.legend(loc='upper left',ncol=2,frameon=False)
    fig.text(.045,.648,'共同 15k 检查点前的 10 个记录点',fontsize=14,color=ink)
    ax=fig.add_axes([.196,.039,.60,.573])
    y=np.arange(len(tab))
    diff=tab.diff15.to_numpy()
    ax.barh(y,diff,height=.64,color=[wide if d>=0 else down for d in diff])
    ax.axvline(0,color=ink,lw=.85)
    ax.set(yticks=y,yticklabels=[LABELS[o] for o in tab.index],ylim=(len(y)-.4,-.6),xlim=(-34,60))
    ax.set_xticks([])
    for j,d in enumerate(diff):
        ax.text(d+(.9 if d>=0 else -.9),j,f'{d:+.1f}',ha='left' if d>=0 else 'right',
                color=wide if d>=0 else down,va='center',fontsize=10)
        for k,f,color in [(67,'aligned15',base),(80,'wide15',wide)]:
            ax.text(k,j,f'{tab.iloc[j][f]:.1f}',ha='right',va='center',color=color,clip_on=False)
    for i in range(1,len(tab),2):
        ax.axhspan(i-.5,i+.5,color='#f1f5f8',zorder=-1)
    for x,txt,col in [(0,'Wide − Aligned  (百分点)',grey),(67,'Aligned %',base),(80,'Wide %',wide)]:
        ax.text(x,-1.17,txt,color=col,ha='right' if x else 'center',fontsize=10,clip_on=False)
    fig.savefig(D/'training.png',bbox_inches='tight',pad_inches=.23)
    plt.close(fig)


def modules():
    methods=['nearest','current','no_pos','no_rot','no_pose','no_lock','zero_gap']
    labels=['改选最近','只选当前','去位置修正','去旋转修正','两项都去','去锁定','退距归零']
    if not all(m+'_wins' in tab for m in methods):return
    x=np.array([tab.wide_wins-tab[m+'_wins'] for m in methods]).T
    fig,ax=plt.subplots(figsize=(11.3,11.5))
    title(fig,'冻结 15k 的 Wide，逐项改变动作，哪些物体会掉分？',
          '每格 = 完整 Wide 抓稳数 − 干预后抓稳数（每件 60 次）。绿色表示原模块帮忙，橙色表示关掉后反而更好。')
    fig.subplots_adjust(left=.17,right=.96,top=.863,bottom=.08)
    cmap=LinearSegmentedColormap.from_list('change',['#a63610','#f4a77c','#f7f8fa','#7ac5bb','#006458'])
    ax.imshow(x,cmap=cmap,vmin=-20,vmax=20,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(len(methods)),labels)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(tab)),[LABELS[n] for n in tab.index])
    ax.tick_params(pad=9)
    for (j,k),v in np.ndenumerate(x):
        ax.text(k,j,f'{v:+d}' if v else '0',ha='center',va='center',
                color='white' if abs(v)>=13 else ink,fontsize=10)
    ax.set_xticks(np.arange(len(methods)-1)+.5,minor=True)
    ax.set_yticks(np.arange(len(tab)-1)+.5,minor=True)
    ax.grid(which='minor',color='white',lw=1.3)
    ax.tick_params(which='minor',length=0)
    ax.text(-.59,len(tab)+.2,'净增 / 1,560',color=ink,ha='right',va='center',clip_on=False)
    for k,v in enumerate(x.sum(0)):
        ax.text(k,len(tab)+.2,f'{v:+d}',color=wide if v>=0 else down,ha='center',va='center',clip_on=False)
    fig.text(.045,.018,'相同初始条件。每列单独改动，未重新训练。不同列的收益不能相加。颜色在 ±20 次处饱和。',color=grey,fontsize=10)
    fig.savefig(D/'modules.png',bbox_inches='tight',pad_inches=.23)
    plt.close(fig)


training()
modules()


def motion():
    data=pd.read_csv(D/'motion.csv')
    fig,axes=plt.subplots(2,2,figsize=(12,8.1))
    fig.subplots_adjust(top=.825,bottom=.122,left=.09,right=.972,hspace=.55,wspace=.26)
    fig.text(.046,.937,'闭爪前后，机械臂实际做了什么？',fontsize=19,color=ink)
    fig.text(.046,.882,'以首次近距闭爪指令开始为 0 ms，按相同初态配对。实线显示每个时刻的中位数或比例。',fontsize=11,color=grey)
    for ax,(grp,metric,label,units) in zip(axes.flat,[
        ('time','speed','只选当前抓姿时，闭爪前相对速度更高','TCP 与物体的相对速度 (m/s)'),
        ('boxes','bilateral','糖盒、立顿茶盒，闭爪后双指同时受力','双指同时受力的回合占比 (%)'),
        ('bottles','height','三种高瓶，Wide 闭爪位置更高','TCP 离带面高度 (mm)'),
        ('drill','dz','电钻，Wide 更早抬手','TCP 相对闭爪前的高度变化 (mm)')]):
        g=data[(data.group==grp)&(data.metric==metric)]
        for k,title,col in [('wide','Wide',wide),('aligned','Aligned',base),('current','仅当前',down)]:
            rows=g[g.model==k]
            if rows.empty:continue
            ax.plot(rows.ms,rows.value,color=col,lw=2.4,label=title)
        ax.set_title(label+'  ·  '+str(g.n.iloc[0])+' 对',fontsize=12,color=ink,pad=12)
        ax.set_ylabel(units,color=grey,fontsize=10)
        ax.set_xlabel('相对闭爪时刻 (ms)',fontsize=10)
        ax.grid(axis='y',color='#dbe4ec')
        ax.axvline(0,color='#8296a4',ls='--',lw=1)
        if metric=='dz':ax.axhline(0,color='#8296a4',lw=1)
        ax.legend(ncol=2,loc='best',fontsize=9,framealpha=.85,edgecolor='none')
        ax.tick_params(labelsize=9)
    fig.text(.045,.025,'按 20 ms 采样。速度由过去 100 ms 的相对位移计算。双指净接触力同时超过 0.15 N，无法区分接触对象。只纳入窗口完整的配对回合。',fontsize=10,color=grey)
    fig.savefig(D/'motion.png',bbox_inches='tight',pad_inches=.23)
    plt.close(fig)


motion()
