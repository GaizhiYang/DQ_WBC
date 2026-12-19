"""Top down geometry, outcomes and relative angles from the controlled sweep."""
from stats import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.sans-serif':['Noto Sans CJK JP','DejaVu Sans'],'axes.unicode_minus':False,
  'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
  'axes.spines.bottom':False,'text.color':'#152E41','axes.labelcolor':'#476679',
  'xtick.color':'#385565','ytick.color':'#273F54','xtick.major.size':0,'ytick.major.size':0})
def export(fig,key):
    fig.savefig(H/(key+'.png'),dpi=165,facecolor='white',bbox_inches='tight',pad_inches=.18)
    plt.close(fig)
names=['糖盒','立顿茶盒','十字螺丝刀','香蕉','电钻','水壶','小蓝茶盒','书架','透明盒']
a,b='#127675','#C34E32'
fig=plt.figure(figsize=(11.7,5.5))
gs=fig.add_gridspec(2,2,width_ratios=[1.05,2.9],hspace=.30,wspace=.29)
for j,(angle,color) in enumerate([(45,a),(-45,b)]):
    ax=fig.add_subplot(gs[j,0])
    ax.set(aspect='equal',xlim=(-1.43,1.35),ylim=(-1.05,1.05))
    ax.set_axis_off()
    ax.add_patch(Polygon([[-.98,-1],[.98,-1],[.98,1],[-.98,1]],color='#F0F4F7'))
    ax.annotate('',(-1.14,.88),(-1.14,-.85),arrowprops=dict(arrowstyle='-|>',lw=2,color='#55768B'))
    ax.text(-1.31,0,'带\n速',ha='center',va='center',fontsize=10,color='#55768B')
    c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
    rect=np.array([[-.88,-.22],[.88,-.22],[.88,.22],[-.88,.22]])@np.array([[c,s],[-s,c]])
    ax.add_patch(Polygon(rect,fc=color,alpha=.85))
    for sign in [1,-1]:
        ax.annotate('',(sign*.19,-sign*.19),(sign*.80,-sign*.80),arrowprops=dict(arrowstyle='-|>',lw=2,color='#132F43',mutation_scale=15))
    ax.set_title(('A   远端偏向带速方向' if j==0 else 'B   将物体旋转 90°'),fontsize=12,color=color,weight='bold',pad=3)
ax=fig.add_subplot(gs[:,1])
r=read(H/'rotate90.csv')
y=np.arange(7)*1.12
for mode,off,color in [('a',-.17,a),('b',.17,b)]:
    rates=np.array([100*int(x[mode])/int(x['n']) for x in r[:7]])
    ax.barh(y+off,rates,height=.29,color=color,label='摆向 '+mode.upper())
    for k,v in enumerate(rates):
        ax.text(v+1.1,y[k]+off,f'{v:.1f}%',va='center',fontsize=10,color=color,weight='bold')
ax.set(yticks=y,yticklabels=names[:7],ylim=(y[-1]+.54,-.57),xticks=[0,25,50,75,100],xlim=(0,112))
ax.set_axisbelow(True)
ax.grid(axis='x',lw=.7,color='#DDE7EB')
ax.set_title('同一物体转 90° 后的抓取成功率   /   每种摆向 216 次',loc='left',weight='bold',fontsize=14,pad=18)
ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.51,-.17))
fig.text(.10,-.045,'俯视示意 · 机器人从左侧靠近，深色箭头表示两指闭合方向。电钻按钻身轴分组，水壶按模型局部 X 轴分组。',color='#4A667A',fontsize=10)
export(fig,'turn')
r=read(H/'grid.csv')
matrix=np.array([[float(next(x['rate'] for x in r if x['object']==o and x['factor']=='relative' and float(x['level'])==k))for k in range(0,180,15)]for o in ALL])
fig,ax=plt.subplots(figsize=(11.8,5.25))
cmap=LinearSegmentedColormap.from_list('hard',['#9E3624','#EAA078','#F6F4EF','#85C5C0','#0A615F'])
ax.imshow(matrix,cmap=cmap,vmin=0,vmax=100,aspect='auto')
for (i,j),value in np.ndenumerate(matrix):
    ax.text(j,i,str(int(round(value))),ha='center',va='center',weight='bold',
            color='white' if value<17 or value>82 else '#123043')
ax.set_xticks(np.arange(12),labels=[str(k)+'°' for k in range(0,180,15)])
ax.set_yticks(np.arange(len(ALL)),labels=names)
ax.set_title('物体相对摆角与成功率（%）    /    0° 指向传送带对侧，90° 沿带速方向',loc='left',fontsize=14,pad=19,weight='bold')
ax.set_xlabel('带速反向时镜像角度。每隔 30° 的列各 72 次，中间的列各 24 次。',labelpad=10)
export(fig,'heat')
