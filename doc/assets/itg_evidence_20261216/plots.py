"""Generate the report's native-resolution figures with Matplotlib and Noto CJK."""
import csv,os,sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from paired import HERE,read,deadline
from heterogeneity import MODES
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
OUT.mkdir(exist_ok=True,parents=True)
FONT=os.environ.get('ITG_FONT','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
F=FontProperties(fname=FONT)
mpl.rcParams.update({'font.family':F.get_name(),'axes.unicode_minus':False,'font.size':11,'font.weight':'regular',
    'axes.labelcolor':'#253950','ytick.color':'#40566a','xtick.color':'#40566a','text.color':'#152e48',
    'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#bacad4','legend.frameon':False,'legend.fontsize':10.8,
    'axes.titlepad':11,'axes.titleweight':'bold','axes.titlesize':13,'xtick.major.size':0,'ytick.major.size':0})
INK='#142d47';TEAL='#007f7b';BLUE='#3464ab';GREY='#597084';RED='#bd5136';AMBER='#c07817';LINE='#dce6eb'
def data(name):
    with open(HERE/(name+'.csv')) as f:return list(csv.DictReader(f))
def deck(title,sub,w=13,h=7):
    fig=plt.figure(figsize=(w,h),facecolor='white')
    fig.text(.047,.95,title,fontsize=19,weight='bold',va='top',color=INK)
    fig.text(.047,.881,sub,fontsize=11.4,va='top',color=GREY)
    return fig
def plot(fig,name,foot):
    fig.text(.047,.03,foot,fontsize=9.6,color=GREY)
    fig.savefig(OUT/(name+'.png'),dpi=162,bbox_inches=None,facecolor='white')
    plt.close(fig)
def axes(fig,box,title=None,grid='y'):
    ax=fig.add_axes(box)
    if title:ax.set_title(title,loc='left')
    ax.grid(axis=grid,color=LINE,lw=.8)
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
    ax.tick_params(pad=5)
    return ax
def deadlines():
    fig=deck('整套系统更早完成，单独开启塑形后早期稳持率反而下降','曲线以全部评测回合为分母。成功时间取首次完成连续 10 步稳持的时刻，失败始终计为未完成。',13.5,7.8)
    for j,(group,A,B,title,control) in enumerate([('v1','I45','C45','45 件 · 25k · 每组 4,500 回合','GFM + EKF'),
                    ('std','I30','B30','30 件 Compact · 20k · 每组 1,020 回合','同模型关塑形')]):
        a,b=[read(group,v) for v in (A,B)]
        xx=.081+j*.487
        top=axes(fig,[xx,.413,.402,.337],title)
        bot=axes(fig,[xx,.145,.402,.188])
        cur=np.arange(3.0,9.301,.02)
        vals=[]
        for d,c,l in [(a,TEAL,('ITG 整套' if j==0 else '开塑形')),(b,BLUE,control)]:
            y=np.asarray([deadline(d['h'],t).mean()*100 for t in cur])
            vals.append(y)
            top.step(cur,y,where='post',lw=2.35,color=c,label=f'{l}   最终 {d["s"].mean()*100:.2f}%')
        top.set_ylim(-3,104)
        top.set_yticks([0,25,50,75,100])
        top.set_ylabel('已稳持回合占比（%）')
        top.legend(loc='lower right',handlelength=2,fontsize=10.4,frameon=True,facecolor='white',framealpha=.96,edgecolor='none')
        delta=vals[0]-vals[1]
        bot.fill_between(cur,0,delta,where=delta>=0,step='post',color=TEAL,alpha=.18)
        bot.fill_between(cur,0,delta,where=delta<0,step='post',color=RED,alpha=.20)
        bot.step(cur,delta,where='post',color=INK,lw=1.45)
        bot.axhline(0,lw=1.,color='#8198aa')
        bot.set_ylim((-34,35))
        bot.set_yticks([-30,-15,0,15,30])
        bot.set_xlabel('自回合开始的时限（秒）')
        bot.set_ylabel('差值（百分点）')
        for ax in top,bot:
            ax.set_xlim(3,9.3)
            ax.set_xticks([3,4,4.5,5,6,7,8,9])
        top.set_xticklabels([])
        for t in (4.5,6,8):
            diff=(deadline(a['h'],t).mean()-deadline(b['h'],t).mean())*100
            top.axvline(t,color='#abbfca',lw=.8,ls='--',zorder=0)
            bot.plot(t,diff,'o',color=TEAL if diff>0 else RED,ms=5)
            dy=6 if (t>5 or diff>0 and diff<22) else -13
            bot.annotate(f'{diff:+.1f}',(t,diff),xytext=(5,dy),textcoords='offset points',
                         fontsize=10.1,color=TEAL if diff>0 else RED,weight='bold',
                         bbox=dict(facecolor='white',edgecolor='none',pad=.45,alpha=.82))
    plot(fig,'deadlines','Level03 冻结策略  ·  训练种子 44  ·  评测从 2026 起  ·  左右面板的对照组、物体集和奖励配置不同，不能相减来拆分贡献。')
def training():
    fig=deck('训练早期与后期给出的答案不同','每 240 个高层步取一个训练日志快照。按物体等权，绘制共同训练区间内的原始点及 5 点后向均值。',13.5,6.35)
    q=data('training')
    pairs=[('45 件 · 整套方法对照','esra_itg_pos_shapes45_s44','gfm_ekf_shapes45_s44',25440),
           ('30 件 · 保留接近奖励','esra_pos_nosup_compact_multi30_s44','esra_pos_nosup_noshape_compact_multi30_s44',20160),
           ('30 件 · 接近奖励降至 0.05','esra_pos_nosup_compact_multi30_s44_rew','esra_pos_nosup_noshape_compact_multi30_s44_rew',7440)]
    for k,(label,A,B,cut) in enumerate(pairs):
        ax=axes(fig,[.073+k*.316,.207,.270,.505],label)
        for ident,c,name in [(A,TEAL,'ITG' if k==0 else '开塑形'),(B,BLUE,'GFM + EKF' if k==0 else '关塑形')]:
            r=[i for i in q if i['run']==ident and int(i['step'])<=cut]
            x=np.array([int(i['step']) for i in r])/1000.
            y=np.array([float(i['macro']) for i in r])*100
            ax.plot(x,y,color=c,alpha=.26,lw=1.05)
            ax.plot(x[4:],np.convolve(y,np.ones(5)*.2,'valid'),color=c,lw=2.5,label=name)
        ax.set_ylim(-1,101)
        ax.set_yticks([0,20,40,60,80,100])
        if k==0:ax.set_ylabel('训练窗口内物体宏平均（%）')
        ax.set_xlim(0,cut/1000.+.2)
        ax.set_xticks([0,5,10,15,20,25] if k==0 else [0,5,10,15,20] if k==1 else [0,2,4,6,7.44])
        ax.set_xlabel('高层训练步（千）')
        ax.legend(loc=('upper left' if k==2 else 'lower right'),frameon=True,facecolor='white',edgecolor='none')
    plot(fig,'training','各面板只解释组内差值。右图两组各自的 approaching 为 0.05，grasp_base_height 为 0，训练仅在 7,440 步前有共同记录。')

def replay():
    fig=deck('较准的拦截时间，未必产生较准的逐步奖励',
             '左侧用台面实际路径测外推偏差。右侧固定同一个到达模型，只改变从预测网格提取的时间评分。',13.8,6.75)
    a=axes(fig,[.087,.207,.380,.517],'开发集  ·  25k 策略，台面刚性携带的物体中心')
    b=axes(fig,[.570,.207,.390,.517],'新评测种子  ·  25k 策略，越靠左下误差越小')
    ds=[r for r in data('forecast_errors') if r['step']==r['wave']=='all']
    for scene,measure,name,c,style in [('standard','p90','原生运动  P90',RED,'--'),('standard','p50','原生运动  中位数',TEAL,'-'),
            ('cross43','p50','匀速横穿 0.43  中位数',BLUE,'-')]:
        q=[r for r in ds if r['motion']==scene]
        x=[float(r['horizon_s']) for r in q]
        y=[float(r[f'e_cv_{measure}_mm']) for r in q]
        a.plot(x,y,style,lw=2.3,label=name,color=c,marker='o',markersize=5)
        a.annotate(f'{y[-1]:.0f}',(x[-1],y[-1]),xytext=(6,1),va='center',textcoords='offset points',color=c,fontsize=10.5)
    a.set(xticks=[.3,.9,1.5,2.1,3,4.5],xlim=(.2,4.95),ylim=(-25,905),xlabel='向前预测（秒）',ylabel='中心位置偏差（毫米）')
    a.legend(loc='upper left')
    labels={'full':('原始搜索',RED,9,-1),'static':('当前 T',GREY,-10,5),'one':('单次更新',BLUE,9,0),
            'cap09':('截到 0.9 秒',GREY,9,-2),'fixed06':('固定 0.6 秒',GREY,9,0),
            'soft4':('SOFT4',TEAL,-8,6),'joint':('联合拟合',INK,-9,3),'level':('拟合时间',GREY,-6,-11),
            'step':('拟合势差',GREY,9,-4),'soft2':('SOFT2',GREY,9,0)}
    for r in data('calibration'):
        if r['split']!='fresh' or not (r['wave']==r['step']=='all') or r['model'] not in labels:continue
        x,y=1000*float(r['time_mae']),1000*float(r['F_mae'])
        label,c,ox,oy=labels[r['model']]
        b.scatter(x,y,c=c,s=69 if c!=GREY else 37,edgecolor='white',lw=.9,zorder=5)
        b.annotate(label,(x,y),xytext=(ox,oy),textcoords='offset points',color=c,fontsize=10.2,
                   weight='bold' if c!=GREY else 'regular',ha='left' if ox>0 else 'right',va='center')
    b.set(xlim=(128,558),ylim=(12.55,20.84),xticks=[150,200,250,300,350,400,450,500,550],
          xlabel='时间平均绝对误差（毫秒）',ylabel='逐步塑形平均绝对误差（× 1,000）')
    plot(fig,'replay','45 件 ITG  ·  4 / 8 / 12 步及其相邻步  ·  右图为 4,309 个状态、4,278 对相邻转移。回放参照只隔离载体外推误差，无法证明真实可达性或策略增益。')
def motion():
    stat=data('interactions')
    if not any(r['A']=='I45' for r in stat):return
    fig=deck('同一批场景，改变运动方向和速度后再比较',
             '每个点对应每组 1,440 回合。差值大于零，表示前一组在相应截止时刻的稳持率更高。横线只连接同一行的三个时间点。',13.8,7.0)
    lab=['静止','横穿 0.18','横穿 0.43','远离 0.18','远离 0.43','靠近 0.43','原生运动']
    for i,(A,label) in enumerate([('I30','30 件  ·  I30 减 B30，开关时间势'),('I45','45 件  ·  I45 减 C45，整套系统')]):
        plotdata={(r['metric'],r['test']):float(r['delta_x100']) for r in stat if r['subset']=='all' and r['A']==A}
        ax=axes(fig,[.119+i*.456,.207,.366,.515],label,'x')
        ax.axvline(0,lw=1.2,color='#7790a8')
        values=[]
        for key,c,marker,name in [('F4.5',RED,'D','4.5 秒内'),('F6',BLUE,'^','6 秒内'),('final',TEAL,'o','最终')]:
            x=np.array([plotdata[key,m] for m in MODES])
            values.append(x)
            ax.plot(x,np.arange(7),marker,ms=8.2,color=c,mec='white',mew=.7,label=name,zorder=4)
        for j,(low,high,last) in enumerate(zip(np.min(values,0),np.max(values,0),values[-1])):
            ax.hlines(j,low,high,color='#c8d4da',lw=2.2,zorder=2)
            ax.annotate(f'{last:+.1f}',(last,j),xytext=(0,10.3),textcoords='offset points',fontsize=9.6,ha='center',color=TEAL,weight='bold')
        ax.set_ylim(6.56,-.73)
        ax.set_yticks(np.arange(7))
        ax.set_yticklabels(lab)
        mn,mx=np.min(values),np.max(values)
        ax.set_xlim(min(-2.5,mn-2.2),max(3.,mx+2.8))
        ax.set_xlabel('稳持率差（百分点）')
        if i==0:
            fig.legend(*ax.get_legend_handles_labels(),ncol=3,loc='center',bbox_to_anchor=(.5,.092),columnspacing=2.6,handlelength=1.)
    plot(fig,'motion','横穿、远离和靠近按初始底盘视线定义，数字为目标速度（米/秒）。两图横轴范围不同。评测种子 7311 和 7312，训练种子都为 44。')
def tail():
    fig=deck('硬交点会放大外推误差，匀速场景更适合保留原解',
             '左图选取新原生场景中原方法误差最大 5% 的中间案例。右图仅看相邻两步中至少一端评分改变的样本。',13.8,6.8)
    a=axes(fig,[.087,.215,.39,.52],'一拍之间，首次过零从 3.37 秒变到 4.31 秒')
    b=axes(fig,[.600,.215,.345,.52],'SOFT4 改变评分后，逐步误差减小的比例','x')
    rows=data('tail_example')
    a.axhline(0,color='#73899b',lw=1.15)
    for i,c in [(12,BLUE),(13,RED)]:
        loc=[r for r in rows if int(r['step'])==i]
        x=[float(r['horizon_s']) for r in loc]
        y=[float(r['online_margin_s']) for r in loc]
        t=float(loc[0]['hard_s'])
        a.plot(x,y,'o-',lw=2.1,ms=4.5,color=c,label=f'第 {i} 步  ·  SOFT4 = {float(loc[0]["soft4_s"]):.2f} 秒')
        a.scatter([t],[0],s=90,color=c,edgecolor='white',lw=1.3,zorder=5)
        a.annotate(f'{t:.2f}',(t,0),xytext=(-15,15) if i==12 else (3,-22),
                   textcoords='offset points',color=c,fontsize=11.5,weight='bold',ha='center')
    a.legend(loc='upper left')
    a.set(xlim=(-.08,4.64),ylim=(-.48,.17),xticks=[0,.6,1.2,1.8,2.4,3.,3.6,4.2],
          xlabel='向前查询时长 h（秒）',ylabel='剩余时间裕量  h − q（秒）')
    subset={r['split']:r for r in data('tail_errors') if r['subset']=='changed'}
    for i,(key,label) in enumerate([('fresh','原生 25k'),('hard','困难 25k'),('early','原生 15k'),
                                    ('cross43','匀速横穿'),('away43','匀速远离'),('toward43','匀速靠近')]):
        r=subset[key]
        n,s=int(r['count']),int(r['improved'])
        value=100*s/n
        c=TEAL if value>50 else RED
        b.barh(i,value,.51,color=c,alpha=.95)
        b.text(value+2,i,f'{value:.1f}%   ({s}/{n})',ha='left',va='center',color=c,fontsize=10.1)
        b.text(-.037,i,label,ha='right',va='center',transform=b.get_yaxis_transform(),fontsize=10.6)
    b.set(ylim=(5.6,-.63),xlim=(0,105),yticks=[],xticks=[0,25,50,75,100],xlabel='评分变化的转移中，绝对误差减小的比例（%）')
    plot(fig,'tail','左图为场景 9473、槽位 122、suger_3。右图匀速指目标巡航速度为 0.43 米/秒。全部数据都来自冻结的 I45。分母是发生变化的转移，非完整回合。')
def trial():
    fig=deck('把第一次近距闭合请求推迟一拍，两套策略都更难抓稳',
             '同一物体在同一波内随机平分。每套策略有 2,160 次照常执行、2,160 次分配到延迟。负值表示延迟后稳持率下降。',13.8,6.7)
    a=axes(fig,[.139,.245,.34,.46],'全体回合  ·  按初始分配计算','x')
    b=axes(fig,[.633,.245,.316,.46],'仅已触发回合  ·  探索性分层','x')
    ef={(r['model'],r['outcome']):r for r in data('trial_effects') if r['subset']=='all'}
    sub={(r['model'],r['stratum']):r for r in data('trial_subgroups') if r['variable']=='trigger_relative_mps'}
    for ax in [a,b]:
        ax.axvline(0,lw=1.15,color=GREY)
        ax.set(xlim=(-11,1.5),xticks=[-10,-8,-6,-4,-2,0],xlabel='延迟减照常（百分点）')
        ax.spines['bottom'].set_color(LINE)
    a.set_ylim(2.6,-.56)
    a.set_yticks(np.arange(3),labels=['最终稳持','6 秒内稳持','4.5 秒内稳持'])
    b.set_ylim(1.58,-.6)
    b.set_yticks([0,1],labels=['相对速率较低','相对速率较高'])
    for m,caption,y,c in [('I30','加势策略  I30',-.15,TEAL),('B30','去势策略  B30',.15,BLUE)]:
        for j,key in enumerate(['final','by6','by4.5']):
            r=ef[m,key]
            x,left,right=[float(r[s]) for s in ['delta_pp','lower_pp','upper_pp']]
            a.errorbar([x],[j+y],xerr=[[x-left],[right-x]],fmt='o',ms=7.7,color=c,capsize=3.5,lw=2.,
                         label=caption if j==0 else None)
            a.annotate(f'{x:.2f}',(right,j+y),xytext=(6,0),textcoords='offset points',ha='left',
                       va='center',color=c,fontsize=10.2,weight='bold')
        for j,name in enumerate(['below','at_or_above']):
            r=sub[m,name]
            x=float(r['descriptive_pp'])
            b.barh(j+y,x,height=.23,color=c)
            b.text(x+.20 if x< -2. else x-.2,j+y,f'{x:.2f}',ha='left' if x< -2. else 'right',
                   va='center',color='white' if x< -2. else c,fontsize=10.4,weight='bold')
    fig.legend(*a.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.51,.105),ncol=2,handlelength=1.25)
    plot(fig,'trial','左图横线为分块 Neyman 近似 95% 区间。右图按触发前夹爪与最近候选的相对速率划分，低于 0.15 米/秒为较低组。只对比同一策略内的干预。')
def geometry():
    from clearance import kinematics,bank,DQ,BASE45,NAMES,Rotation
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    import yaml,json
    triangles=[]
    shapes,correction,paths=kinematics(triangles)
    obj='conditioner'
    _,rot,c,w=next(x for x in bank(correction) if x[0]==obj)
    i=2
    run=BASE45/NAMES['I45']
    config=yaml.safe_load((run/json.loads((run/'teacher_run.json').read_text())['config_file']).read_text())
    item=config['env']['asset']['asset_multi'][obj]
    mesh=(DQ/'data/asset'/item['urdf']).with_name('collision.obj')
    text=mesh.read_text().splitlines()
    vert=np.array([np.fromstring(s[2:],sep=' ') for s in text if s.startswith('v ')])
    faces=np.array([np.fromstring(s[2:],sep=' ',dtype=int)-1 for s in text if s.startswith('f ')])
    assert faces.min()==0 and faces.max()<len(vert)
    world=Rotation.from_quat(item['orientation']).apply(vert)+[0,0,item['height']]
    axis=rot[i,:,1].copy()
    axis[2]=0.
    axis=axis/np.linalg.norm(axis)
    def project(p):return np.stack([p@axis,p[...,2]],-1)*1000.
    fig=deck('抓点在桌面上方，手腕或指尖仍可能进入台体',
         'conditioner  ·  第 3 个候选  ·  名义开度 61.8 毫米。横轴为夹持轴在桌面的投影，纵轴为相对桌面的高度。',13.2,7.45)
    for j,(title,ang,offset) in enumerate([('按原候选对齐 TCP',rot[i],0.),
                 ('绕夹持轴旋转 180°',rot[i]@np.diag([-1.,1.,-1.]),0.),
                 ('旋转后将 TCP 后退 35 毫米',rot[i]@np.diag([-1.,1.,-1.]),.035)]):
        ax=fig.add_axes([.047+.319*j,.213,.308,.527])
        ax.set(aspect='equal',xlim=(-112,112),ylim=(-105,173),xticks=[],yticks=[-100,-50,0,50,100,150])
        if j:ax.set_yticklabels([])
        else:ax.set_ylabel('高度（毫米）')
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_title(title,fontsize=12.8)
        ax.axhspan(-100,0,color='#e4eaf0')
        ax.axhline(0,color='#647e92',lw=1.3)
        ax.add_collection(PolyCollection(project(world)[faces],fc='#eab650',ec='none',antialiaseds=False))
        pos=c[i]-offset*ang[:,2]
        lower=np.inf
        for m,((name,(vertices,shift)),ix) in enumerate(zip(shapes.items(),triangles)):
            v=(vertices+w[i]*shift)@ang.T+pos
            lower=min(lower,1000*v[:,2].min())
            pts=project(v)
            ax.add_collection(PolyCollection(pts[ix],fc='#507597' if m<=2 else '#237c80',ec='none',antialiaseds=False))
            inside=(np.linalg.norm(v[:,:2],axis=1)<.09)&(v[:,2]<-.002)&(v[:,2]>-.098)
            ax.scatter(*pts[inside].T,s=1.15,color=RED,lw=0.,zorder=5)
        marker=project(pos)
        ax.scatter(*project(c[i]),s=110,facecolor='white',ec='#8d5a06',lw=1.3,zorder=7)
        ax.scatter(*marker,s=35,marker='x',lw=1.8,color=INK,zorder=8)
        ax.annotate('',xy=project(pos+ang[:,2]*.027),xytext=marker,arrowprops=dict(arrowstyle='-|>',color=INK,lw=1.35),zorder=9)
        ax.text(.5,-.073,f'最低点  {lower:+.1f} 毫米',ha='center',va='top',transform=ax.transAxes,fontsize=11.2,
            color=RED if lower<0 else TEAL,weight='bold')
    fig.legend(handles=[Patch(color='#e4eaf0',label='台体高度范围'),Patch(color='#eab650',label='物体'),
        Patch(color='#507597',label='腕部与掌部'),Patch(color='#237c80',label='手指'),Patch(color=RED,label='台体内顶点'),
        Line2D([],[],marker='o',color='#8d5a06',ls='none',mfc='white',label='候选中心'),
        Line2D([],[],marker='x',color=INK,ls='none',label='TCP 和接近方向')],ncol=7,loc='center',
        bbox_to_anchor=(.5,.097),fontsize=10.0,columnspacing=1.25,handlelength=1.1)
    plot(fig,'geometry','碰撞网格的正交投影。红点按三维坐标判定。选例用于说明接近轴和 TCP 偏移的作用，未验证逆解、接触、整臂轨迹或闭环成功。')

def branch():
    fig=deck('同一步动作，载体接下来的运动决定哪种评分更准',
        '20k 冻结策略  ·  1,440 个回合，4,286 对有效端点。预测使用当时的恒定速度外推，干预只改变离线参照。',13.7,7.55)
    ax=axes(fig,[.095,.233,.373,.496],'硬搜索误差减 SOFT4 误差（×1,000）','x')
    labels=['继续运动','降至半速','减速停止','原生回放']
    tmp={r['reference']:r for r in data('branch_contrasts') if r['contrast']=='all'}
    ax.axvline(0,lw=1.,color=GREY)
    ax.axhspan(-.5,.5,fc='#f2f5f9',zorder=-2)
    for j,key in enumerate(['keep','half','stop','native']):
        r=tmp[key]
        u,v,w=[float(r[k])*1000 for k in ('mean_gain','q025','q975')]
        c=TEAL if u>0 else RED
        ax.errorbar([u],[3-j],xerr=[[u-v],[w-u]],fmt='o',color=c,elinewidth=2.6,ms=7,capsize=4.8,capthick=1.7)
        ax.text(w+(.98 if u<0 else .55),3-j,f'{u:+.2f}',color=c,va='center',weight='bold',fontsize=11.4)
    ax.set(xlim=(-5.2,16.25),ylim=(-.5,3.5),yticks=[3,2,1,0],yticklabels=labels,xticks=[-4,0,4,8,12,16])
    ax.text(.00,-.205,'负值支持硬搜索',color=RED,transform=ax.transAxes,fontsize=11)
    ax.text(1.,-.205,'正值支持 SOFT4',color=TEAL,transform=ax.transAxes,fontsize=11,ha='right')
    bx=axes(fig,[.564,.233,.39,.496],'两种假想未来的平均误差（×1,000，越低越好）')
    lines={r['model']:r for r in data('branch_limits') if r['subset']=='all'}
    pi=np.linspace(0,1,101)
    for model,c,label,ls in [('full',RED,'硬搜索','-'),('soft4',TEAL,'SOFT4','-'),('soft2',BLUE,'SOFT2','-'),('one',AMBER,'ONE','--')]:
        r=lines[model]
        u,v=1000*float(r['keep_mae']),1000*float(r['stop_mae'])
        bx.plot(pi*100,(1-pi)*u+pi*v,color=c,label=label,lw=2.25,ls=ls)
    bound=1000*float(lines['full']['bound'])
    bx.plot(pi*100,2*bound*np.minimum(1.-pi,pi),color=GREY,ls=':',lw=2.4,label='理论下界')
    x=float(lines['soft4']['crossing_with_hard'])
    y=1000*((1.-x)*float(lines['full']['keep_mae'])+x*float(lines['full']['stop_mae']))
    bx.scatter([x*100],[y],s=66,ec=INK,fc='white',lw=1.8,zorder=5)
    bx.annotate(f'硬搜索与 SOFT4\n交于 {100*x:.1f}%',xy=(100*x,y-.3),xytext=(3.8,7.85),fontsize=10.9,
                arrowprops=dict(arrowstyle='-',color=INK,lw=1.1))
    bx.set(xlim=(0,100),ylim=(0,22),yticks=[0,5,10,15,20],xticks=[0,20,40,60,80,100])
    bx.set_xlabel('减速停止的假设概率（%），其余为继续运动',labelpad=9)
    bx.legend(loc='lower center',bbox_to_anchor=(.49,-.342),ncol=5,handlelength=1.6,handletextpad=.55,columnspacing=1.15,fontsize=10.0)
    plot(fig,'branch','左图为逐步塑形 MAE 差与按回合重采样的 95% 区间。右图的概率为假设值。两图只评估训练信号，未测重训后的成功率。')

if __name__=='__main__':
    branch()
    geometry()
    trial()
    tail()
    deadlines()
    training()
    replay()
    motion()
