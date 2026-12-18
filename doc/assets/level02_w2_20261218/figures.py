"""Replot figures using the exported paths, outcome labels and near-contact tables."""
from paths import G,I,t,data,E,ROOT,choose
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
navy='#18354b'; muted='#50697b'; grid='#dce7eb'; obj='#364763'
cols=['#bf531c','#007c73']
mpl.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'text.color':navy,
                     'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.unicode_minus':False,
                     'xtick.labelsize':9,'ytick.labelsize':9})
def axes(a,title,sub=''):
    for s in a.spines.values():s.set_visible(False)
    a.grid(color=grid,linewidth=.65)
    a.set_axisbelow(True);a.tick_params(length=0,pad=6)
    a.text(0,1.185 if sub else 1.065,title,transform=a.transAxes,fontsize=12,fontweight='bold')
    if sub:a.text(0,1.055,sub,transform=a.transAxes,color=muted,fontsize=9.6)
def heading(f,title,note,paths=True):
    f.text(.052,.933,title,fontsize=17,weight='bold')
    f.text(.052,.884,note,fontsize=10.5,color=muted)
    handles=[Line2D([0],[0],color=c,lw=3,label=l) for c,l in zip(cols,['GFM','ITG-W2'])]
    if paths:handles.append(Line2D([0],[0],color=obj,ls='--',lw=2,label='物体'))
    f.legend(handles=handles,loc='upper right',bbox_to_anchor=(.976,.98),frameon=False,ncol=len(handles),columnspacing=1.3,handlelength=1.8)
def output(f,name):
    f.savefig(ROOT/name,dpi=170)
    plt.close(f)

def population():
    # Step 20, before most gripper commands. Each time uses the same pair mask for both runs.
    f,a=plt.subplots(2,2,figsize=(11.6,7.75),gridspec_kw={'height_ratios':[1.4,1]})
    f.subplots_adjust(left=.086,right=.955,top=.775,bottom=.146,wspace=.25,hspace=.60)
    heading(f,'两条接近路线   /   方向改变，策略的优势也会变','30k  ·  沿带方向统一向右。上图是同一时刻的坐标中位数，下图是每对各自计算的沿带落后量。')
    stats=[]
    for col,s in enumerate([-1,1]):
        mask=(data['belt']*s>0)
        top,bt=a[:,col]
        axes(top,('−Y   ·   ITG 更早向前切' if s<0 else '+Y   ·   GFM 在中途更靠前')+'     /     '+str(mask.sum())+' 对')
        axes(bt,'夹爪落后物体多少厘米')
        top.axhspan(-.15,.15,color='#e9eef2',zorder=-1)
        top.set(xlim=(-.14,1.32),ylim=(-1.61,.18),xlabel='沿带位移（米）',ylabel='X 距离（米）')
        top.set_xticks([0,.3,.6,.9,1.2])
        top.set_yticks([-1.5,-1,-.5,0])
        bt.set(xlim=(0,t[20]),ylim=(-16,74),xlabel='起步后时间（秒）',ylabel='落后量（厘米）')
        bt.axhline(0,c=muted,lw=.9)
        bt.axvline(t[10],c=muted,lw=.8,ls=':')
        bt.text(t[10]+.04,65,'%.2f s'%t[10],fontsize=9,color=muted)
        ypaths=[]
        for j,(z,c) in enumerate(zip([G,I],cols)):
            xx=[];yy=[];p=[];o=[];lag=[]
            for k in range(21):
                use=mask&np.isfinite(G[k,:,0])&np.isfinite(I[k,:,0])
                x0,y0=z[0,use,3],z[0,use,4]
                xx.append(np.median((z[k,use,1]-y0)*s))
                yy.append(np.median(z[k,use,0]-x0))
                p.append(np.median((z[k,use,4]-y0)*s))
                o.append(np.median(z[k,use,3]-x0))
                lag.append(np.percentile((z[k,use,4]-z[k,use,1])*100*s,[25,50,75]))
                stats.append([s,'GI'[j],t[k],use.sum(),xx[-1],yy[-1],p[-1],o[-1],*lag[-1]])
            top.plot(xx,yy,color=c,lw=2.6)
            top.scatter(np.array(xx)[[4,10,16,20]],np.array(yy)[[4,10,16,20]],c=c,s=26,zorder=5,edgecolors='white',linewidths=.7)
            top.plot(p,o,color=obj,lw=1.5,ls='--')
            top.scatter(np.array(p)[[4,10,16,20]],np.array(o)[[4,10,16,20]],c=obj,marker='D',s=18,zorder=4)
            for step in [10]:
                top.plot([xx[step],p[step]],[yy[step],o[step]],c=c,lw=1,ls=':',alpha=.9)
            low,mid,hi=np.array(lag).T
            bt.fill_between(t[:21],low,hi,color=c,alpha=.10)
            bt.plot(t[:21],mid,color=c,lw=2.4)
            bt.scatter(t[10],mid[10],c=c,s=32,zorder=4)
            ypaths.append(mid[10])
        top.text(.98,.06,'起点在左下方',ha='right',color=muted,transform=top.transAxes,fontsize=9)
        for j,val in enumerate(ypaths):
            direction=1 if val==max(ypaths) else -1
            bt.text(t[10]+.08,val+(4 if direction>0 else -8),'%.1f'%val,color=cols[j],weight='bold')
    f.text(.05,.05,'圆点为末端，菱形为物体，依次标出 '+ '、'.join('%.2f'%t[k] for k in [4,10,16,20])+' 秒。虚线连起 1.46 秒时的位置。下图色带覆盖中间 50% 的回合。',color=muted,fontsize=9.4)
    output(f,'motion.png')
    with (E/'path_medians.csv').open('w',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n');w.writerow('axis model seconds n hand_s hand_x object_s object_x lag25_cm lag50_cm lag75_cm'.split());w.writerows(stats)

def examples():
    ids=choose()
    f,a=plt.subplots(2,3,figsize=(12.4,7.35),gridspec_kw={'height_ratios':[1.55,1]})
    f.subplots_adjust(left=.073,right=.97,top=.755,bottom=.145,wspace=.28,hspace=.57)
    heading(f,'同一起点，夹爪和物体分别怎么走','三个真实回合。上图为俯视轨迹，末端画到 4.6 秒，沿带方向向右。下图跟随每个策略自己的物体。')
    for col,m in enumerate([0,2,4]):
        j=ids[m];r=data[j];s=np.sign(r['belt'])
        top,bt=a[:,col]
        axes(top,['仅 ITG 稳抓','双方都稳抓','仅 GFM 稳抓'][col]+f'   ·   #{j}',f"{r['object']}     {r['belt']:+.3f} m/s")
        axes(bt,'物体升高量（厘米）')
        top.axhspan(-.15,.15,color='#eaf0f3')
        top.set(xlim=(-.23,2.02),ylim=(-1.65,.24),xlabel='沿带位移（米）')
        top.set_xticks([0,.5,1,1.5,2]);top.set_yticks([-1.5,-1,-.5,0])
        if col==0:top.set_ylabel('相对传送带的 X 坐标（米）')
        bt.set(xlim=(0,7.0),ylim=(-10,53),xlabel='起步后时间（秒）')
        bt.axhline(20,color=muted,ls=':',lw=1)
        for model,z,c in zip('GI',[G,I],cols):
            p=z[:,j,:6]
            select=t<=4.6
            x=(p[:,1]-p[0,4])*s;y=p[:,0]-p[0,3]
            ox=(p[:,4]-p[0,4])*s;oy=p[:,3]-p[0,3]
            top.plot(ox[select],oy[select],c=obj,lw=1.5,ls='--')
            top.plot(x[select],y[select],c=c,lw=2.4)
            for k in [10,16]:
                top.scatter(x[k],y[k],c=c,s=32,zorder=4)
                top.scatter(ox[k],oy[k],c=obj,marker='D',s=18,zorder=4)
            bt.plot(t,(p[:,5]-p[0,5])*100,c=c,lw=2.3)
            if r[model+'_held']:
                end=np.isfinite(p[:,0]).sum()-1
                bt.scatter(t[end],(p[end,5]-p[0,5])*100,c=c,s=35,zorder=4)
    f.text(.05,.044,'上图圆点与菱形标出 1.46、2.38 秒的同步位置。下图横线表示 20 cm，圆点表示稳抓完成。按方向和结果分组后选取接近组内中位数的回合。',fontsize=9.7,color=muted)
    output(f,'cases.png')

def deadline():
    f,(a,b)=plt.subplots(1,2,figsize=(11.8,4.7))
    f.subplots_adjust(left=.125,right=.955,top=.71,bottom=.22,wspace=.37)
    heading(f,'差距主要出现在第一次举起之前','30k  ·  每组 1,800 个回合。左图各事件独立计数，右图的分母包含所有失败。',False)
    axes(a,'达到事件的回合数')
    rows={r['metric']:r for r in csv.DictReader(open(ROOT/'near/events.csv')) if r['group']=='all'}
    k=['center20','near_close','force_2_120ms','rise5','lift','held']
    a.set(yticks=range(6),yticklabels=['进入 20 cm','近场合爪指令','双指持续受力','升高 5 cm','首次举起','稳抓完成'],xlim=(0,2100),ylim=(5.65,-.65))
    a.set_xticks([0,500,1000,1500,2000])
    for i,key in enumerate(k):
        for j,c in enumerate(cols):
            x=int(rows[key]['GI'[j]]);y=i+(-.19 if j==0 else .19)
            a.barh(y,x,color=c,height=.30)
            a.text(x+25,y,str(x),va='center',color=c,fontsize=8.7)
    axes(b,'不同截止时间内的稳抓率（%）')
    for s,c in zip('GI',cols):
        time=data[s+'_duration'][data[s+'_held']==1]
        steps=np.sort(time)
        b.step(np.r_[0,steps,16],np.r_[0,100*np.arange(1,len(steps)+1)/len(data),100*len(steps)/len(data)],where='post',c=c,lw=2.3)
        b.text(8.08,100*len(steps)/len(data)+2,'%.1f%%'%(100*len(steps)/len(data)),c=c,weight='bold')
    b.set(xlim=(4.5,9.05),ylim=(0,88),xlabel='截止时间（秒）')
    f.text(.05,.043,'双指持续受力为近距离连续 6 个采样点双指净力均超过 1 N，也可能碰到桌面。右侧末端标注为完整回合稳抓率。',color=muted,fontsize=9.4)
    output(f,'stages.png')
if __name__=='__main__':population();examples();deadline()


def speed():
    r={x['metric']:x for x in csv.DictReader(open(ROOT/'near/speed_crossover.csv'))}
    f,aa=plt.subplots(1,3,figsize=(11.9,4.65))
    f.subplots_adjust(left=.073,right=.96,top=.66,bottom=.22,wspace=.43)
    heading(f,'慢带稍晚合爪，快带稍早合爪','同一批 540 个起点，各跑两种恒定带速。前两图只用四次都发出近场合爪指令的 484 组。',False)
    for ax,(k,title,sub,limits,scale) in zip(aa,[
        ('close_time','合爪指令时刻','中位数，秒',(3.4,4.79),1),
        ('pre_lag_cm','合爪前沿带落后量','正值为落后，负值为超前，厘米',(-2.73,3),1),
        ('held','最终稳抓率','每种带速各 540 对，%',(33,84),100)]):
        axes(ax,title,sub)
        if k=='pre_lag_cm':ax.axhline(0,c=navy,ls=':',lw=1)
        for j,c in enumerate(cols):
            y=[scale*float(r[k]['GI'[j]+spd+('_mean' if k=='held' else '_med')]) for spd in ['slow','fast']]
            ax.plot([0,1],y,marker='o',markersize=7,lw=2.2,c=c)
            for m,val in enumerate(y):
                above=j==1 if k=='held' or m==0 else j==0
                ax.annotate(('%.1f'%val if k=='held' else '%.2f'%val),(m,val),xytext=(0,10 if above else -17),textcoords='offset points',color=c,ha='center',weight='bold')
        ax.set(xlim=(-.23,1.23),ylim=limits,xticks=[0,1],xticklabels=['0.30 m/s','0.50 m/s'])
    f.text(.05,.052,'中图以物体原点为参照，取指令前一帧。两种带速之间的连线仅用于对比端点。',fontsize=9.5,color=muted)
    output(f,'speed.png')
if __name__=='__main__':speed()

