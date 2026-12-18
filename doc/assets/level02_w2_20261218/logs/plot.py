"""Replot saved training statistics. Needs matplotlib and Noto Sans CJK JP."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import numpy as np


P=Path(__file__).resolve().parent
navy='#18354b'
sub='#50697b'
grid='#dce7eb'
teal='#007c73'
coral='#c65b24'
blue='#416b9c'
light='#edf5f4'
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'text.color':navy,
                     'axes.labelcolor':sub,'xtick.color':sub,'ytick.color':sub,
                     'axes.unicode_minus':False,'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.spines.left':False,'axes.spines.bottom':False})


def read(d,name):
    with (d/(name+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def field(rows,k):
    return np.array([float(r[k]) for r in rows])


def decorate(ax,title,subtitle):
    ax.text(0,1.165,title,transform=ax.transAxes,fontsize=13,weight='bold')
    ax.text(0,1.058,subtitle,transform=ax.transAxes,fontsize=10.3,color=sub)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)


def training(d):
    curves=read(d,'curves')
    objects=read(d,'objects')
    windows=read(d,'windows')
    thresholds=read(d,'thresholds')
    fig=plt.figure(figsize=(13.8,6.2))
    a=fig.add_axes([.066,.21,.504,.51])
    b=fig.add_axes([.658,.21,.301,.51])
    fig.text(.043,.908,'Level02    ITG W2 更早学会稳抓，末段优势覆盖 43 种物体',size=18.3,weight='bold')
    fig.text(.044,.848,'训练种子 44    /    45 种物体    /    每 240 步读取最近 4,500 个结束回合    /    连续 10 步举起并持稳才算成功',size=10.8,color=sub)
    decorate(a,'训练成功率','保留全部记录点，虚线为 50%')
    decorate(b,'不同物体的稳抓率','末 10 个记录点均值，斜线上方代表 ITG W2 更高')
    for ax in (a,b):
        ax.grid(axis='y',color=grid,lw=.78)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    a.set(xlim=(0,33),ylim=(0,.865),xticks=[0,5,10,15,20,25,30],
          yticks=[0,.2,.4,.6,.8],xlabel='训练步数（千步）')
    a.axhline(.5,c='#8296a4',ls=(0,(4,4)),lw=1.15)
    a.axvspan(27.84,30,color=light,lw=0)
    for run,c,label in [('GFM',blue,'GFM'),('W2',teal,'ITG W2')]:
        r=[x for x in curves if x['run']==run]
        x=field(r,'step')/1000
        y=field(r,'total')
        a.plot(x,y,c=c,lw=1.9,solid_capstyle='round',zorder=3)
        end=next(x for x in windows if x['run']==run and x['start']=='27840')
        a.text(30.42,float(end['total_mean']),f"{100*float(end['total_mean']):.1f}%",color=c,fontsize=10.2,va='center',weight='bold')
        t=next(x for x in thresholds if x['run']==run and x['metric']=='total' and x['threshold']=='0.5')
        k=int(t['first_of_3'])//240-1
        a.scatter(x[k],y[k],c=c,s=45,edgecolors='white',lw=1,zorder=5)
        xoff,yoff=(-.85,.075) if run=='W2' else (.82,-.151)
        a.text(x[k]+xoff,y[k]+yoff,f"{int(t['first_of_3']):,} 步",ha='right',color=c,weight='bold')
    a.legend(handles=[Line2D([0],[0],color=c,lw=2.7,label=text)
                      for c,text in [(blue,'GFM'),(teal,'ITG W2')]],
             loc='upper left',frameon=False,fontsize=10.5,borderaxespad=.4)
    baseline=[r for r in curves if r['run']=='GFM']
    drop=np.diff(field(baseline,'total')).argmin()+1
    event=(float(baseline[drop]['step'])/1000,float(baseline[drop]['total']))
    a.scatter(*event,c=coral,s=40,zorder=6)
    a.annotate(f"{event[0]*1000:,.0f} 步跌到 {event[1]:.1%}",xy=event,xytext=(17,.092),fontsize=10.5,
               color=coral,weight='bold',ha='left',arrowprops=dict(arrowstyle='-',color=coral,lw=1.0))
    a.text(31.5,.844,'末段均值',ha='center',color=sub,size=9.1)
    b.grid(axis='x',color=grid,lw=.7)
    b.set(xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1],xlim=(-.04,1.04),ylim=(-.04,1.04),xlabel='GFM')
    b.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    b.text(-.122,1.025,'ITG W2',color=teal,weight='bold',transform=b.transAxes)
    b.plot([0,1],[0,1],ls=(0,(4,4)),lw=1,c='#8ba1ac')
    x=field(objects,'GFM_30000')
    y=field(objects,'W2_30000')
    b.scatter(x,y,s=33,alpha=.78,color=teal,edgecolors='white',lw=.65,zorder=3)
    for name,xytext in [('book_holder_3',(.045,.778)),('grey_plate',(.338,.345))]:
        k=next(k for k,r in enumerate(objects) if r['object']==name)
        b.scatter(x[k],y[k],s=50,c=teal,edgecolors='white',lw=1,zorder=4)
        b.annotate(name,xy=(x[k],y[k]),xytext=xytext,ha='left',color=teal,weight='bold',size=9.3,
                   arrowprops=dict(arrowstyle='-',color=teal,lw=1))
    b.scatter([0],[0],color=coral,s=45,edgecolors='white',zorder=4)
    b.annotate('两组均为零的 2 种物体',xy=(0,0),xytext=(.245,.052),color=coral,size=9.4,
               arrowprops=dict(arrowstyle='-',color=coral,lw=.9))
    b.text(.98,.225,'45 种等权平均',ha='right',color=sub,fontsize=10.1)
    b.text(.98,.14,f'{x.mean():.1%}   →   {y.mean():.1%}',ha='right',weight='bold',fontsize=12)
    fig.text(.044,.045,'左图标出连续 3 次达到 50% 的起始步。浅色区域为 27,840–30,000 步。右图每点代表 1 种物体，原点有重叠。',color=sub,fontsize=10.25)
    fig.savefig(d/'training.png',dpi=170,facecolor='white')
    plt.close(fig)


def timing(d):
    valid=read(d,'reach_validation')
    fig=plt.figure(figsize=(13.8,5.5))
    a=fig.add_axes([.063,.215,.483,.48])
    b=fig.add_axes([.692,.215,.254,.48])
    fig.text(.043,.894,'ITG W2    在线到达时间模型能预测什么？',size=18.3,weight='bold')
    fig.text(.044,.824,'用同一条轨迹中，末端从一个状态走到后续位置的实际耗时作为参考。验证环境不参与到达时间模型训练。',size=10.8,color=sub)
    decorate(a,'模型与解析估计的平均绝对误差','每 1,920 步验证一次，单位为秒')
    decorate(b,'按实际耗时分组','第 28,800 步的模型误差，单位为秒')
    a.grid(axis='y',color=grid,lw=.8)
    b.grid(axis='x',color=grid,lw=.8)
    t=field(valid,'step')/1000
    for method,color,label in [('analytic_mae',blue,'解析估计'),('learned_mae',teal,'在线学习')]:
        y=field(valid,method)
        a.plot(t,y,c=color,lw=2.3,marker='o',ms=4,label=label)
        a.text(t[-1]+.85,y[-1],f'{y[-1]:.3f}',weight='bold',color=color,va='center')
    a.set(ylim=(0,1.7),xlim=(0,33),xticks=[0,5,10,15,20,25,30],yticks=[0,.4,.8,1.2,1.6],xlabel='训练步数（千步）')
    a.legend(loc='center',ncol=2,frameon=False,fontsize=10.7)
    err=[float(valid[-1]['learned_mae_label_'+key+'s']) for key in ('0_0.5','0.5_1','1_2','2_3','3_inf')]
    b.set(xlim=(0,1.31),xticks=[0,.3,.6,.9,1.2],ylim=(-.61,4.61),
          yticks=[4,3,2,1,0],yticklabels=['0–0.5 秒','0.5–1 秒','1–2 秒','2–3 秒','3 秒及以上'])
    for j,y in enumerate(err):
        c=teal if j<4 else coral
        b.barh(4-j,y,height=.55,color=c)
        b.text(y+.035,4-j,f'{y:.3f}',color=c,va='center',weight='bold')
    fig.text(.044,.052,'参考耗时包含实际绕行与等待，只提供可达时间的上界。用它可以检验到达时间模型，仍需独立评估策略能否及时抓稳。',color=sub,fontsize=10.25)
    fig.savefig(d/'time_model.png',dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=P)
    root=p.parse_args().out
    training(root)
    timing(root)
