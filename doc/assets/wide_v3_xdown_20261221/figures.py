"""Plot paired evaluations and tensorboard curves. Run after summarize.py."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

here=Path(__file__).resolve().parent
for weight in ['Regular','Bold']:
    font_manager.fontManager.addfont(f'/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc')
plt.rcParams.update({'font.sans-serif':['Noto Sans CJK JP','DejaVu Sans'],'axes.unicode_minus':False,
                     'font.size':11,'axes.labelcolor':'#52667a','text.color':'#162e46',
                     'xtick.color':'#40556b','ytick.color':'#40556b','axes.edgecolor':'#cad4df',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.titleweight':'bold','axes.titlesize':13,'axes.titlepad':12})
blue,orange,green,grid='#1765a5','#cc5527','#008275','#e5ebf2'
def output(fig,name):
    fig.savefig(here/(name+'.png'),bbox_inches='tight',pad_inches=.23,dpi=154,facecolor='white')
    plt.close(fig)
r=pd.read_csv(here/'training.csv')
v=pd.read_csv(here/'by_object.csv')
s=pd.read_csv(here/'summary.csv').set_index('model')
fig,(ax,bx)=plt.subplots(1,2,figsize=(12.5,4.35),gridspec_kw=dict(width_ratios=[1.45,1]))
fig.subplots_adjust(wspace=.24)
for key,c,n in [('w3',blue,'Wide'),('a3',orange,'Aligned')]:
    x=r[r.model==key]
    ax.plot(x.step/1000,x.macro,color=c,alpha=.2,lw=1)
    ax.plot(x.step/1000,x.macro.rolling(10,min_periods=1).mean(),color=c,lw=2.5,label=n)
ax.set(xlabel='训练步数（千步）',xticks=np.arange(0,31,5),yticks=np.arange(0,101,20),ylim=(0,100),xlim=(0,30))
ax.legend(loc='upper left',frameon=False)
ax.set_title('训练  /  45 件等权抓稳率（%），10 个记录点移动平均',loc='left')
ax.grid(axis='y',color=grid);ax.set_axisbelow(True)
for i,(key,c,n) in enumerate([('w3',blue,'Wide'),('a3',orange,'Aligned')]):
    groups=[s.loc[f'{key}_30_{t}','rate'] for t in [45,26,19]]
    for y,num in zip(np.arange(3)+i*.33,groups):
        bx.barh(y,num,height=.26,color=c)
        bx.text(num+1,y,f'{num:.2f}%',va='center',color=c,fontsize=10)
bx.set(yticks=np.arange(3)+.165,yticklabels=['全部 45 件','原 26 件','新增 19 件'],xlim=(0,105),xticks=[0,25,50,75,100],xlabel='每件 60 回合，使用相同初始场景')
bx.invert_yaxis();bx.tick_params(axis='y',length=0)
bx.grid(axis='x',color=grid);bx.set_axisbelow(True)
bx.set_title('30k 回放  /  抓稳率（%）',loc='left')
output(fig,'performance')

table=v[v.model.isin(['w3_30','a3_30'])].pivot(index=['label','subset'],columns='model',values='wins').reset_index()
table['delta']=table.w3_30-table.a3_30
fig,axes=plt.subplots(1,2,figsize=(12,9.6));fig.subplots_adjust(wspace=.46,top=.85)
for i,(ax,num) in enumerate(zip(axes,[26,19])):
    chunk=table[table.subset==num].sort_values(['delta','label'],ascending=False).reset_index(drop=True)
    y=np.arange(len(chunk))
    ax.set_xlim(-62,56)
    ax.axvline(0,color='#9aa8b5',linewidth=.8)
    ax.barh(y,chunk.delta,color=np.where(chunk.delta>0,blue,orange),height=.58)
    for j,row in chunk.iterrows():
        v0=row.delta
        ax.text(v0+(1.6 if v0>=0 else -1.6),j,'0' if not v0 else f'{v0:+d}',ha='left' if v0>=0 else 'right',va='center',fontsize=9)
        ax.text(56,j,f'{row.w3_30:2d} / {row.a3_30:2d}',ha='right',va='center',fontsize=9,color='#597083')
    ax.set(yticks=y,yticklabels=chunk.label,xticks=[-40,-20,0,20],ylim=(25.6,-1.1))
    ax.tick_params(length=0,labelsize=10)
    ax.spines['bottom'].set_visible(False)
    ax.set_title(('原 26 件' if i==0 else '新增 19 件')+f'     合计 {chunk.delta.sum():+d} 次',loc='left')
    ax.text(56,-.86,'Wide / Aligned',fontsize=9,ha='right',color='#597083')
fig.suptitle('每件各测 60 次    |    Wide 比 Aligned 多抓稳了几次？',x=.055,ha='left',y=.97,size=16,weight='bold')
fig.text(.055,.915,'蓝色为 Wide 领先，橙色为 Aligned 领先。右侧数字为各自抓稳次数。',fontsize=11,color='#51657c')
output(fig,'objects')

if 'w2_15_26' in s.index:
    fig,axes=plt.subplots(1,3,figsize=(13,4.1))
    fig.subplots_adjust(wspace=.22)
    base=s.loc[['w2_15_26','w3_15_26','w3_30_26','a3_30_26']]
    for i,(ax,(a,b,title)) in enumerate(zip(axes,[
        ('j5_close','closed','闭爪前 J5 贴限'),('j6_close','closed','闭爪前 J6 贴限'),
        ('near_1s','n','整回合任一关节累计贴限 ≥ 1 秒')])):
        value=100*base[a]/base[b]
        bars=ax.bar(range(4),value,color=['#8194a5','#80b2d7',blue,orange],width=.64)
        ax.set_xticks(range(4),['Wide V2\n15k','Wide V3\n15k','Wide V3\n30k','Aligned V3\n30k'],fontsize=9)
        ax.tick_params(length=0)
        ax.set_ylim(0,[52,12,85][i]);ax.grid(axis='y',color=grid);ax.set_axisbelow(True)
        ax.bar_label(bars,fmt='%.1f%%',padding=3,fontsize=10)
        ax.set_title(title,fontsize=12)
    fig.suptitle('相同 26 件、1,560 个初始场景    |    贴限指关节距任一限位不足 5°',x=.12,ha='left',y=1.08,size=14,weight='bold')
    output(fig,'joints')
