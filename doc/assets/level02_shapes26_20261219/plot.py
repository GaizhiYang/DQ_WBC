"""Render the figures from the exported scalars and scored traces."""
from summary import HERE,E,load_csv,array
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.sans-serif':['Noto Sans CJK JP','DejaVu Sans'],'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#CBD5E1','text.color':'#192C40','xtick.color':'#486078',
                     'ytick.color':'#486078','axes.labelcolor':'#33485E','axes.titleweight':'bold',
                     'xtick.major.size':0,'ytick.major.size':0,'font.size':11})
C=dict(N='#677588',D='#16826D',T='#225BC1',I='#CC4929')
L=dict(N='关闭附加塑形',D='当前距离',T='当前到达时间',I='动态拦截时间')
def format_plot(ax):
    ax.grid(axis='y',lw=.8,color='#E5EBF2')
    ax.set_axisbelow(True)
def finish(fig,key):
    fig.savefig(HERE/(key+'.png'),dpi=170,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
def legend(f,models,y):
    f.legend([Line2D([],[],lw=3,color=C[m]) for m in models],[L[m] for m in models],
             loc='upper center',bbox_to_anchor=(.5,y),frameon=False,ncol=len(models))
r=load_csv(HERE/'curves.csv')
fig,ax=plt.subplots(1,2,figsize=(12,4.1),gridspec_kw={'width_ratios':[1.7,1]})
fig.subplots_adjust(wspace=.26)
for a in ax:format_plot(a)
for m in 'NDTI':
    group=[u for u in r if u['model']==m]
    t=array(group,'step')/1000
    y=array(group,'total')
    ax[0].plot(t,y,lw=.8,color=C[m],alpha=.24)
    ax[0].plot(t[4:],np.convolve(y,np.ones(5)/5,'valid'),lw=2.2,color=C[m])
ax[0].set(xlim=(0,30.5),ylim=(0,93),xlabel='训练步数（千步）',ylabel='训练成功率（%）')
ax[0].axvline(19.2,color='#9AABBE',ls='--',lw=1)
ax[0].text(19.85,15,'四组共同终点\n19,200 步',fontsize=10,color='#546C84')
ax[0].set_title('训练过程  ·  淡线为原始记录，粗线为近 5 点均值',loc='left',fontsize=12,pad=10)
for m in 'TI':
    group=[u for u in load_csv(HERE/'deadlines.csv') if u['model']==m+'30000']
    ax[1].step(array(group,'t'),array(group,'percent'),where='post',lw=2.4,color=C[m])
ax[1].set(xlim=(4.5,12),ylim=(0,93),xlabel='从回合开始算起的时间（秒）',ylabel='已成功回合占全部场景的比例（%）')
ax[1].set_title('30k 固定策略  ·  同一批 1,560 个起点',loc='left',fontsize=12,pad=10)
ax[1].axvline(7,color='#9AABBE',ls='--',lw=1)
for v,m,y in [(1216,'T',83),(763,'I',37)]:
    ax[1].scatter(7,v/15.6,s=36,c=C[m],zorder=3)
    ax[1].text(7.18,y,'7 秒内  %.1f%%'%(v/15.6),color=C[m],weight='bold',fontsize=10)
legend(fig,'NDTI',1.13)
finish(fig,'overview')

i,t=[load_csv(E/(m+'30000.csv.gz')) for m in 'IT']
def lag(j): return float(i[j]['first_lift_s'])-float(i[j]['first_high_near_s'])
fig,ax=plt.subplots(3,2,figsize=(11.8,6.25),sharex=True,sharey='row')
fig.subplots_adjust(hspace=.22,wspace=.13)
for col,(o,zh) in enumerate([('bowl','碗'),('plate_holder','盘架')]):
    valid=[j for j,x in enumerate(i) if x['object']==o and t[j]['success']=='True' and x['open_high_near10_s'] and x['success']=='True']
    j=sorted(valid,key=lag)[len(valid)//2]
    print(o,j)
    ax[0,col].set_title(f'{zh}    {o}     /    ID {j}     /    带速 {float(i[j]["belt_vy_mps"]):+.2f} m/s',loc='left',fontsize=11,pad=12)
    for a in ax[:,col]:
        format_plot(a)
        a.set(xlim=(2.5,10.8),xticks=range(3,11))
    ax[0,col].axhline(20,lw=1.1,c='#8396AA',ls='--')
    ax[1,col].axhline(0,lw=1.1,c='#8396AA',ls='--')
    for m in 'TI':
        z=np.load(E/(m+'30000_signals.npz'))
        ts=z['t'][:z['ends'][j]+1]
        if m=='I':
            for a in ax[:,col]:a.axvspan(float(i[j]['first_high_near_s']),float(i[j]['first_lift_s']),color='#FCE9DA',alpha=.86,zorder=-2)
        for a,k,scale in zip(ax[:,col],['dz','cmd','width'],[100,1,100]):
            v=z[k][:len(ts),j]*scale
            a.plot(ts,v,color=C[m],lw=2,drawstyle='steps-post' if k=='cmd' else 'default')
            a.scatter(ts[-1],v[-1],c=C[m],s=24,clip_on=False)
    ax[0,col].set(ylim=(-4,112),yticks=[0,20,50,80,100])
    ax[1,col].set(ylim=(-1.19,1.19),yticks=[-1,0,1])
    ax[2,col].set(ylim=(-.3,10.7),yticks=[0,5,10],xlabel='回合时间（秒）')
for a,title in zip(ax[:,0],['物体抬升（cm）','夹爪指令\n+1 张开 / −1 闭合','两指关节位置差（cm）']):a.set_ylabel(title)
legend(fig,'TI',1.045)
finish(fig,'grasp')
rows=sorted(load_csv(HERE/'geometry.csv'),key=lambda x:float(x['train_I_minus_T_30000']))
fig,ax=plt.subplots(1,2,figsize=(11,7.5),sharey=True,gridspec_kw={'width_ratios':[1.25,1]})
fig.subplots_adjust(wspace=.10)
y=np.arange(26)
ax[0].set(yticks=y,yticklabels=[x['object'] for x in rows],ylim=(25.7,-.7),xlim=(-65,20),xlabel='ITG 减去当前到达时间组（百分点）')
ax[0].set_title('30k 训练末 10 点与固定策略的成功率差',loc='left',fontsize=12,pad=12)
ax[1].set_title('30k 固定策略  ·  每种物体各 60 次',fontsize=12,pad=12)
for a in ax:
    a.tick_params(labelsize=9.6)
    a.grid(axis='x',lw=.8,color='#E5EBF2')
    a.set_axisbelow(True)
    for j,row in enumerate(rows):
        if int(row['observed_open10']):
            a.axhspan(j-.46,j+.46,color='#FCF0E4',zorder=-1)
ax[0].axvline(0,lw=1,c='#628099')
ax[0].barh(y,array(rows,'train_I_minus_T_30000'),height=.56,color='#94A8C1',label='训练日志')
ax[0].scatter(array(rows,'eval_I_minus_T_30000'),y,c='#C54127',s=30,label='同起点回放')
ax[0].legend(frameon=False,loc='center left',fontsize=10)
for m in 'TI':
    ax[1].scatter(array(rows,m+'30000_successes'),y,c=C[m],marker='o' if m=='T' else 'x',s=36,label=L[m])
ax[1].set(xlim=(-2,62),xlabel='成功次数',xticks=range(0,61,10))
ax[1].legend(loc='upper left',bbox_to_anchor=(0,.84),frameon=False,fontsize=9)
finish(fig,'objects')
