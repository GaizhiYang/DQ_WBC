"""Render training deltas separately from the paired orientation test."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

D=Path(__file__).resolve().parent
def rows(file):
    with (D/file).open() as f:return list(csv.DictReader(f))
plt.rcParams.update({'font.sans-serif':['Noto Sans CJK JP','DejaVu Sans'],'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                     'xtick.major.size':0,'ytick.major.size':0,'font.size':11,'text.color':'#182D42','xtick.color':'#405975',
                     'ytick.color':'#405975','axes.labelcolor':'#405975'})
dark='#112F46'
teal='#047A71'
rust='#BD432F'
light='#62778A'
def label(x,y,s,sz=11,c=dark,**kw):fig.text(x,y,s,fontsize=sz,color=c,**kw)
def save(name):
    fig.savefig(D/name,dpi=145,facecolor='white',bbox_inches='tight',pad_inches=.22)
    plt.close(fig)
fig=plt.figure(figsize=(10.6,10.6))
label(.04,.959,'Wide 对 26 件物体的影响',20,weight='bold')
label(.04,.924,'每件物体等权，原 T 80.05%    →    Wide 73.72%      |      同一训练阶段，差值为百分点',11,light)
table=rows('objects.csv')
ax=fig.add_axes([.04,.086,.925,.79])
ax.set(xlim=(-143,65),ylim=(25.8,-.9))
ax.set_axis_off()
cols=[-142,-93,-77,-60,-6,55]
for j,(x,title) in enumerate(zip(cols,['物体','原 T %','Wide %','','Wide 减原 T','俯抓候选'])):
    ax.text(x,-1.37,title,weight='bold',ha='left' if j==0 else 'center',va='center',fontsize=10)
for i,r in enumerate(table):
    if i%2==0:ax.axhspan(i-.5,i+.5,color='#F3F6FA',lw=0,zorder=-3)
    d=float(r['delta_pp'])
    col=teal if d>=0 else rust
    if abs(d)<3:col=light
    ax.barh(i,d,color=col,height=.54,linewidth=0)
    ax.text(d+(1.25 if d>=0 else -1.25),i,format(d,'+.1f'),ha='left' if d>=0 else 'right',va='center',fontsize=10,color=col)
    ax.text(cols[0],i,r['object'],ha='left',va='center',fontsize=10.5)
    for j,key in enumerate(['T_train_pct','W_train_pct']):
        ax.text(cols[1+j],i,format(float(r[key]),'.1f'),ha='center',va='center',weight='bold' if j else 'regular',fontsize=10.5)
    ax.text(cols[5],i,r['top_count']+'/30',color=light,fontsize=10,ha='center',va='center')
ax.axvline(0,color='#98AABC',lw=.9,zorder=-1)
label(.04,.058,'训练步 16,800 至 18,960  ·  10 个记录点均值  ·  Level02  ·  Shapes26  ·  训练种子 44',10,light)
label(.04,.035,'俯抓候选指接近方向与竖直向下相差不超过 30° 的原始候选。蓝绿色为提升，红色为下降，灰色为差值绝对值小于 3 个百分点。',9.5,light)
save('objects.png')

z=rows('rotate90.csv')
fig=plt.figure(figsize=(10.2,4.9))
label(.038,.914,'物体转 90° 后，手爪转了多少，抓稳了几次？',17,weight='bold')
label(.038,.852,'机器人初始朝向固定，每件 48 对场景。每对只改变物体摆向，A 与 B 的传送带速度、桌高相同。',10.7,light)
for x,t in zip([.04,.24,.46,.68,.865],['物体','策略','摆向 A','摆向 B','闭合轴转角']):
    label(x,.762,t,11,ha='left' if x<.3 else 'center',weight='bold')
i=0
for key,cn in [('sugar_box','糖盒'),('plastic_banana','香蕉'),('lipton_tea','立顿茶盒'),('book_holder_3','书架')]:
    for r in [x for x in z if x['object']==key]:
        y=.69-i*.079
        c=teal if r['model']=='W15' else light
        if i%2==0:label(.04,y-.04,cn,12,weight='bold')
        label(.24,y,'Wide 15k' if i%2 else '原 T 30k',10.5,c)
        for x,k in ((.46,'a'),(.68,'b')):
            val=int(r[k])
            for val2,color in ((48,'#E9EFF3'),(val,c)):
                fig.add_artist(plt.Rectangle((x-.086,y+.001),.099*val2/48,.022,color=color,lw=0,transform=fig.transFigure))
            label(x+.034,y,str(val)+'/48',10.5,c)
        label(.865,y,f"{float(r['median_jaw_turn']):.1f}°",11,c,ha='center')
        i+=1
label(.038,.054,'转角取两边均有近距闭爪指令时的中位数。此处比较动作行为，训练进度不同，训练成绩见同一步数对比。',9.8,light)
save('turn.png')

