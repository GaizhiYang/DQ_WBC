"""Rebuild plots from the local summary tables, no simulator required."""
import csv,os
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
D=Path(__file__).resolve().parent
path=Path(os.environ.get('CJK_FONT','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'))
if path.is_file():
    fm.fontManager.addfont(str(path))
    family=fm.FontProperties(fname=str(path)).get_name()
else:family='sans-serif'
g='#43698C';i='#008369';ref='#B36A22';ink='#142F41';muted='#52697A';line='#DBE5EA'
plt.rcParams.update({'font.family':family,'axes.unicode_minus':False,'figure.facecolor':'#FFFFFF',
                     'axes.edgecolor':line,'axes.labelcolor':muted,'text.color':ink,'xtick.color':muted,
                     'ytick.color':muted,'xtick.labelsize':11,'ytick.labelsize':11,'font.size':12})
def table(name,**values):
    with open(D/(name+'.csv'),encoding='utf8') as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in values.items())]
def val(rows,k):return np.array([float(r[k]) for r in rows])
def panel(ax,label,title,sub):
    ax.text(0,1.20,label,fontsize=12,fontweight='bold',color=muted,transform=ax.transAxes)
    ax.text(.075,1.185,title,fontsize=17,fontweight='bold',color=ink,transform=ax.transAxes)
    ax.text(0,1.06,sub,fontsize=11.5,color=muted,transform=ax.transAxes)
    ax.grid(axis='y',lw=.8,color=line);ax.set_axisbelow(True)
    for s in ['left','right','top']:ax.spines[s].set_visible(False)
    ax.tick_params(axis='both',length=0,pad=6)
def frame():
    fig=plt.figure(figsize=(14.4,5.5),dpi=155)
    return fig, fig.add_axes([.058,.23,.398,.535]),fig.add_axes([.558,.23,.394,.535])
def finish(fig,name,foot):
    fig.text(.058,.043,foot,fontsize=11,color=muted)
    fig.savefig(D/(name+'.png'),facecolor='white',dpi=155)
    plt.close(fig)

def primary():
    fig,a,b=frame()
    panel(a,'A','完整方案更早达到 50% 成功率','训练日志  ·  45 件物体  ·  单个训练种子 44')
    a.set_ylim(0,86);a.set_xlim(0,22);a.set_xticks([0,5,10,15,20])
    a.set_yticks([0,20,40,60,80]);a.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:g}%'))
    a.set_xlabel('训练步数（千步）',labelpad=8)
    a.axhline(50,color=muted,lw=1,ls=(0,(3,3)))
    a.text(.45,52,'50% 成功率',fontsize=10,color=muted)
    for key,name,col in [('G','GFM + EKF',g),('I','完整 ITG',i)]:
        rows=[r for r in table('events',model=key) if int(r['step'])<=21360]
        t=val(rows,'step')/1000;y=100*val(rows,'total')
        a.plot(t,y,color=col,alpha=.30,lw=1.25)
        a.plot(t[2:],np.convolve(y,np.ones(3)/3,'valid'),color=col,lw=2.9,label=name)
        h=float(table('window',model=key)[0]['step_3x_50'])/1000
        a.scatter(h,50,s=47,color=col,zorder=10,edgecolor='white',lw=1)
        a.plot([h,h],[0,50],color=col,alpha=.48,ls=':',lw=1.35)
        a.text(h-.36 if key=='G' else h+.32,5,'%gk'%h,ha='right' if key=='G' else 'left',fontsize=11,fontweight='bold',color=col)
    a.legend(loc='upper left',bbox_to_anchor=(0,1.025),frameon=False,fontsize=11,handlelength=1.5,borderaxespad=.35)
    panel(b,'B','物体突然变速，手会跟着调整多少','和继续匀速相比的沿带位移（cm）  ·  每条曲线 900 对')
    b.set_xlim(0,1.61);b.set_ylim(-28,28);b.set_yticks([-24,-12,0,12,24])
    b.set_xticks([0,.3,.6,.9,1.22]);b.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
    b.set_xlabel('变速后经过的时间（秒）',labelpad=8)
    b.axhline(0,color=line,lw=1.2)
    b.axvline(1.22,color=muted,lw=.9,ls=(0,(3,3)))
    for switch in ('up','down'):
        for model,k,name,col in [('I','delta_object_m','物体',ref),('I','delta_hand_m','ITG',i),('G','delta_hand_m','GFM',g)]:
            rows=[r for r in table('reaction',model=model,switched=switch,no_flag=0) if int(r['tick'])<=120]
            x=val(rows,'since_s');y=val(rows,k)*100
            b.plot(x,y,c=col,lw=1.8 if col==ref else 2.9,ls='--' if col==ref else '-')
            b.scatter(x[-1],y[-1],s=37,color=col,edgecolor='white',lw=.9,zorder=9)
            b.text(1.26,y[-1],f'{name} {y[-1]:+.1f}',va='center',fontsize=11.5,fontweight='bold',color=col)
    b.text(.015,21,'加速   0.3 → 0.5 m/s',color=ink,fontsize=11.5)
    b.text(.015,-22.5,'减速   0.5 → 0.3 m/s',color=ink,fontsize=11.5)
    finish(fig,'learning_and_response','A  粗线为最近 3 次均值，圆点标出首次连续 3 次达标的起点。     B  两组在开局 1.18 秒时改变带速，正负号表示相对匀速多走或少走。')

def diagnostic():
    fig,a,b=frame()
    panel(a,'C','早期时间搜索更准，随后距离更准','到任一抓点 5 cm 内的剩余时间误差（秒，越低越好）')
    offset={'ITG':.009,'D0.80':-.012,'ONE':.014}
    for method,col,label in [('D0.80',g,'距离'),('ITG',i,'完整搜索'),('ONE',ref,'一次前瞻')]:
        rows=[r for r in table('calibration',seed=28181,case='natural',method=method) if int(r['k'])>0]
        x,y=val(rows,'elapsed'),val(rows,'scaled_mae')
        a.plot(x,y,'o-',c=col,lw=2.7,ms=6)
        a.text(x[-1]+.10,y[-1]+offset[method],label,fontsize=11.5,color=col,va='center',fontweight='bold')
    a.set_ylim(0,.82);a.set_xlim(.4,3.85);a.set_xticks(x);a.set_yticks([0,.2,.4,.6,.8])
    a.set_xlabel('开局后读出时间估计的时刻（秒）',labelpad=8)
    panel(b,'D','去掉哪段预测，影响最大','把 6 次有效预测换成当前位姿，观察成功率跌幅（百分点）')
    labels=[];data={'I':[],'G':[]}
    for mode in ('early','mid','near','grip'):
        rows=table('interventions',variant=mode,reference='natural',axis=0)
        if len(rows)!=2:return
        checks=table('checks',trial='4d6083a-I20000-28181-'+mode)[0]
        labels.append(checks['first_pose_s']+'–'+checks['last_pose_s'])
        for r in rows:data[r['model']].append(-float(r['delta_pp']))
    w=.33
    for key,name,c,bias in [('G','GFM + EKF',g,-w/2),('I','完整 ITG',i,w/2)]:
        xpos=np.arange(4)+bias
        b.bar(xpos,data[key],width=w*.93,color=c,label=name)
        for x,y in zip(xpos,data[key]):
            b.text(x,y+(1 if y>=0 else -1.5),f'{y:.1f}',color=c,fontsize=10.5,fontweight='bold',ha='center',va='bottom' if y>=0 else 'top')
    b.axhline(0,color=muted,lw=1.1);b.set_xticks(np.arange(4),labels);b.set_xlim(-.55,3.55)
    vmax=max(max(a) for a in data.values());vmin=min(min(a) for a in data.values())
    b.set_ylim(min(-1,vmin-4) if vmin<0 else 0,vmax*1.25)
    b.set_yticks(np.arange(0,40,5))
    b.legend(ncol=2,loc='upper center',frameon=False,fontsize=11,bbox_to_anchor=(.5,1.035))
    b.set_xlabel('被替换的观测时段（开局后秒数）',labelpad=8)
    finish(fig,'diagnostics','C  各方法用另一批回合分别标定一个系数，仅统计 4.5 秒内实际到达的样本。     D  固定两套 20k 权重，每种条件各 900 局。输入扰动不等于训练奖励消融。')

def geometry():
    # Normalize the horizontal direction separately for every rollout. Lines
    # are average endpoint displacements, not an example rollout or a policy.
    arr=np.genfromtxt(D/'bearing_samples.csv.gz',delimiter=',',names=True,dtype=None,encoding='utf-8')
    fig,a,b=frame()
    panel(a,'E','靠近速度相仿，横移距离不同','俯视  ·  手从左端出发  ·  虚线指向 0.60 秒时的同一抓点')
    a.set_xticks([]);a.set_yticks([]);a.spines['bottom'].set_visible(False)
    a.set_xlim(-.09,1.48);a.set_ylim(-.21,.59);a.set_aspect('equal',adjustable='box')
    panel(b,'F','手跟上了抓点横向位移的多少','各局分别算比例  ·  圆点为中位数，横线覆盖中间一半')
    b.set_xlim(-.18,1.05);b.set_ylim(-.5,2.6)
    b.set_xticks([0,.25,.5,.75,1]);b.xaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{100*y:g}%'))
    b.set_yticks([0,1,2],['反向','正向','两向合计']);b.grid(False)
    b.grid(axis='x',lw=.8,color=line)
    b.set_xlabel('沿手和抓点初始连线的垂直方向计算',labelpad=8)
    targets=[]
    a.plot([0,1.24],[0,0],color=muted,ls=(0,(3,3)),lw=1.3)
    a.scatter(0,0,s=45,color=ink,zorder=6)
    a.text(0,-.085,'手',ha='center',fontsize=12)
    for m,label,c,off in [('G','GFM',g,.17),('I','ITG',i,-.17)]:
        x=arr[(arr['seed']==26517)&(arr['k']==10)&(arr['model']==m)]
        def xy(key):return np.column_stack([x[key+'x'],x[key+'y']])
        r,h,w=map(xy,'rhg')
        def dot(px,py):return (px*py).sum(-1)
        along=r/np.linalg.norm(r,axis=1)[:,None]
        side=np.stack([-along[:,1],along[:,0]],axis=1)
        side*=np.sign(dot(w,side))[:,None]
        def center(v):return np.array([dot(v,along).mean(),dot(v,side).mean()])
        px,py=center(h);targets.append(np.stack((center(r),center(r+w))))
        a.annotate('',(px,py),(0,0),arrowprops=dict(arrowstyle='-|>',color=c,lw=2.75,
                                                      mutation_scale=16,shrinkA=0,shrinkB=0))
        a.text(px+.02,py+(.038 if m=='I' else -.011),f'{label}  横移 {py*100:.1f} cm',
               color=c,va='center',fontsize=12,fontweight='bold')
        ratio=dot(h,side)/dot(w,side)
        for y,direction in [(2,0),(1,1),(0,-1)]:
            q=ratio if not direction else ratio[np.sign(x['belt'])==direction]
            l,md,u=np.quantile(q,[.25,.5,.75])
            yy=y+off
            b.plot([l,u],[yy,yy],lw=6,solid_capstyle='round',alpha=.52,color=c)
            b.scatter(md,yy,color=c,edgecolor='white',lw=1,s=69,zorder=4)
            b.text(u+.04,yy,f'{label}   {md*100:.1f}%',color=c,va='center',fontsize=11.2,fontweight='bold')
    p0,p1=np.mean(targets,axis=0)
    a.annotate('',p1,p0,arrowprops=dict(arrowstyle='-|>',color=ref,lw=2.5,mutation_scale=16,shrinkA=1,shrinkB=0))
    a.scatter(*p0,s=48,color=ref)
    a.text(p0[0],-.085,'初始抓点',ha='center',fontsize=11,color=ref)
    a.text(p1[0]+.02,p1[1]+.05,f'抓点横移 {100*p1[1]:.1f} cm',ha='right',fontsize=12,color=ref,fontweight='bold')
    a.plot([0,.2],[.465,.465],lw=1.6,c=ink)
    a.text(.1,.493,'20 cm',ha='center',fontsize=10.8,color=muted)
    finish(fig,'bearing','新版主评估 1,800 对起点  ·  0.60 至 1.52 秒。  E  每局对齐初始连线和横向正方向，再求平均位移。  F  正反向按世界系 Y 定义。')



def limits():
    fig,a,b=frame()
    panel(a,'G','给几秒钟，结论会不一样','截止时刻前已举稳的回合比例  ·  分母始终为 1,800')
    a.set_ylim(-2,86);a.set_xlim(4.5,8.87);a.set_xticks([4.5,5,5.5,6,6.5,7,7.5,8])
    a.set_yticks([0,20,40,60,80]);a.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{y:g}%'))
    a.set_xlabel('开局以来的时间（秒）',labelpad=8)
    rows=table('deadlines',seed=26517,rev='4d6083a',step=20000)
    t=val(rows,'deadline_s')
    for m,col,label in [('G',g,'GFM'),('I',i,'ITG')]:
        y=val(rows,m)/18.
        a.step(t,y,where='post',color=col,lw=2.6)
        a.text(8.09,y[-1],f'{label} {y[-1]:.1f}%',va='center',color=col,fontsize=11.5,fontweight='bold')
    a.text(4.65,70,'5 秒时   ITG 少 33 局',color=ink,fontsize=11.5)
    a.text(4.65,58,'7 秒时   ITG 多 359 局',color=ink,fontsize=11.5)
    panel(b,'H','多估 50 毫秒，第一个交点消失','模型算出的时间余量（毫秒）  ·  大于等于 0 表示赶得上')
    import sys
    sys.path.insert(0,str(D))
    from crossings import H,cross
    import gzip
    with gzip.open(D/'grid_samples.csv.gz','rt') as f:
        r=next(z for z in csv.DictReader(f) if z['group']=='same' and z['case']=='fast_fast' and z['id']=='292')
    T=np.array([r['s'+str(j)] for j in range(16)],dtype=np.float32).astype(float)
    b.set_xlim(1.1,3.4);b.set_ylim(-165,119)
    b.set_yticks([-150,-100,-50,0,50,100]);b.set_xticks(np.arange(1.2,3.4,.3))
    b.set_xlabel('从当前状态往后看（秒）',labelpad=8)
    b.axhspan(0,119,color=i,alpha=.055)
    b.axhline(0,color=ink,lw=1.15)
    for shift,col,txt in [(0,i,'原始估计'),(.05,ref,'耗时多估 50 ms')]:
        y=(H-T-shift)*1000
        idx=slice(4,12)
        b.plot(H[idx],y[idx],'-o',color=col,lw=2.2,ms=5.4,label=txt)
        first=cross(T[None,:],shift)[0]
        b.scatter(first,0,s=47,color=col,edgecolor='white',zorder=8,lw=1)
        lab_x=first-.35 if shift else first
        b.plot([first,first,lab_x],[0,18,49],c=col,ls=':',lw=1.3)
        b.text(lab_x,58,f'{first:.2f} 秒',va='bottom',ha='center',color=col,fontweight='bold',fontsize=11.5)
    b.legend(loc='lower right',ncol=2,frameon=False,fontsize=11,handlelength=1.4,columnspacing=1.4)
    finish(fig,'deadlines_and_crossing','G  每 0.1 秒统计一次，超时与失败均未计成功。    H  取高速外推的一个反例，每个点间隔 0.3 秒。图上只显示中间几格，完整范围为 0 至 4.5 秒。')


if __name__=='__main__':
    primary();diagnostic();geometry();limits()
