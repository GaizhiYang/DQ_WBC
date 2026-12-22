"""Draw all quantities from the exported data tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
root=Path(__file__).resolve().parent
font=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()
mpl.rcParams.update({'font.family':font,'font.size':11,'axes.unicode_minus':False,'pdf.fonttype':42})
ink='#142E46'; muted='#4C6175'; w='#5276B1'; f='#008571'; neg='#BE5344'; grid='#DFE8EE'
data=pd.read_csv(root/'train.csv')
group=pd.read_csv(root/'groups.csv')
batch=group.batch.iloc[-1]
base=group[group.batch.eq(batch)]
r={k:base[base.model==k].set_index('group') for k in ('W','F','Zero')}
fig=plt.figure(figsize=(13.2,8.2),facecolor='white')
def text(x,y,s,size=12,c=ink,weight='normal',align='left'):
    fig.text(x,y,s,color=c,fontsize=size,weight=weight,ha=align,va='center')
def strip(y):
    fig.add_artist(Rectangle((.036,y-.014),.005,.028,transform=fig.transFigure,color=f))
def clean(ax):
    for sp in ax.spines.values():sp.set_visible(False)
    ax.tick_params(axis='both',length=0,labelsize=10,colors=muted,pad=4)
    ax.set_axisbelow(True)
strip(.953)
text(.055,.953,"Wide V4   /   五维执行反馈的效果",19,ink,'bold')
text(.965,.952,"Level02     ·     45 种物体     ·     训练种子 44",12,muted,align='right')
text(.04,.887,"训练后半程",14,ink,'bold')
text(.165,.886,"每条曲线取最近 5 个记录点的均值，阴影标出 22,800 至 24,960 步",10.5,muted)
for x,clr,label in [(.746,w,"原版 Wide"),(.864,f,"加入反馈")]:
    fig.add_artist(Rectangle((x,.884),.024,.004,transform=fig.transFigure,color=clr))
    text(x+.031,.886,label,11,clr,'bold')
for j,(name,metric,limits,ticks) in enumerate([("等权抓稳率","macro_pct",(56,82),[60,65,70,75,80]),("机械臂贴限步占比","arm near_pct",(4.3,13.4),[5,7,9,11,13]),("闭爪时的实测俯抓率","top at close_pct",(82,97),[84,88,92,96])]):
    left=.069+.316*j
    ax=fig.add_axes([left,.615,.262,.182])
    clean(ax);ax.grid(axis='y',color=grid,lw=.85)
    ax.axvspan(22.8,24.96,color='#EDF4F6')
    for k,color in [('W',w),('F',f)]:
        curve=data[data.run.eq(k)].set_index('step').sort_index()[metric]
        ax.plot(curve.index/1000,curve.rolling(5).mean(),color=color,lw=2.4)
    ax.set_xlim(10,25.6);ax.set_ylim(*limits)
    ax.set_xticks([10,15,20,25],["10k","15k","20k","25k"])
    ax.set_yticks(ticks,[f"{v}%" for v in ticks])
    text(left,.823,name,12,ink,'bold')
fig.add_artist(Rectangle((.04,.552),.925,.0015,transform=fig.transFigure,color=grid))
strip(.515)
n=int(r['W'].loc['全部','n'])
text(.055,.515,"25k 权重同场景回放",14,ink,'bold')
text(.245,.514,f"每种物体 {n//45} 个场景，共 {n:,} 个。下表各列均为原版 → 反馈版。",11,muted)
cats=['全部','四种长盒','三种高瓶','两种盘子','三种碗','电钻','书立']
cols=[(.052,'物体'),(.18,'场景数'),(.29,'抓稳次数'),(.456,'抓稳率变化'),(.646,'平均贴限时长'),(.817,'实测俯抓率')]
for x,label in cols:text(x,.46,label,11,muted,'bold')
for i,g in enumerate(cats):
    y=.416-i*.052
    if not i%2:
        fig.add_artist(Rectangle((.04,y-.024),.925,.048,transform=fig.transFigure,facecolor='#E9F4F2' if i==0 else '#F4F7FA'))
    a,b=r['W'].loc[g],r['F'].loc[g]; diff=b.success_pct-a.success_pct
    ts='bold' if i==0 else 'normal'
    text(.052,y,g,11.5,ink,ts)
    text(.18,y,str(int(a.n)),11.5,muted,ts)
    text(.29,y,f"{a.wins:.0f} → {b.wins:.0f}",11.5,ink,ts)
    text(.456,y,f"{diff:+.2f} 个百分点",11.5,f if diff>0 else neg if diff<0 else ink,'bold')
    text(.646,y,f"{a.near_s:.2f} → {b.near_s:.2f} 秒",11.5,f if b.near_s<a.near_s else neg,ts)
    text(.817,y,f"{a.top_pct:.1f}% → {b.top_pct:.1f}%",11.5,ink,ts)
text(.04,.038,"贴限按六个臂关节中最小余量 < 5° 统计。俯抓指夹爪接近轴距竖直向下 ≤ 30°，回放取首次近距闭爪动作发出前的实测姿态。",10,muted)
fig.savefig(root/'comparison.png',dpi=145)
fig.savefig(root/'preview.png',dpi=91)
