"""A diagnostic case, never a population estimate. Uses only stored rollouts."""
from audit import D, np, tau, stdrows, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
strong=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
navy='#162E47'; orange='#BB4625'; blue='#1E6391'; teal='#007B6F'; grey='#455D71'
def label(fig,x,y,s,size=13,bold=False,color=navy):
    fig.text(x,y,s,fontproperties=strong if bold else font,fontsize=size,color=color,va='center')
folder=D/'level03'
with open(folder/'episodes.csv') as f:
    records=stdrows(csv.DictReader(f))
idx=184
z=np.load(folder/'grid_0.npz')
assert records[idx]['success']=='True' and records[idx]['object']=='plastic_banana'
k=np.where(z['flags'][:,idx,2])[0].item()
h=z['h'].astype(float); m=z['m'][k-1:k+2,idx].astype(float)
times=tau(m[:,::4],h[::4]);alt=tau(h[::4]-(h[::4]-m[1,::4]-.02).clip(0,8),h[::4])
fig=plt.figure(figsize=(13.6,6.6),facecolor='white')
label(fig,.057,.92,'一次成功抓取，为什么预计到达时间突然多了 4 秒？',22,True)
label(fig,.057,.847,'D1 + Piper-L    /    位置 ITG 25k    /    评估种子 2026    /    plastic_banana    /    环境 184    /    事后选例',12,False,grey)
axes=[fig.add_axes([.074,.258,.36,.404]),fig.add_axes([.543,.258,.41,.404])]
label(fig,.057,.75,'A    合爪前后的时间估计',15,True)
label(fig,.521,.75,'B    合爪动作前，同一状态的搜索裕度',15,True)
for ax in axes:
    ax.spines[['top','left','right']].set_visible(False)
    ax.spines['bottom'].set_color('#AABAC7')
    ax.grid(axis='y',color='#DAE3EA',lw=.8);ax.set_axisbelow(True)
    ax.tick_params(length=0,labelsize=10,pad=5,colors=grey)
ax=axes[0]
for vals,col,l in [(times,orange,'动态时间'),(-m[:,0],teal,'静态时间')]:
    ax.plot(range(3),vals,lw=2.5,color=col,marker='o',ms=6,label=l)
    for j,v in enumerate(vals):
        ax.annotate(f'{v:.2f}',(j,v),xytext=(0,10 if col==orange else -19),ha='center',color=col,
                    fontsize=11,fontweight='bold',textcoords='offset points')
ax.set_ylim(-.65,5.55);ax.set_xlim(-.2,2.2);ax.set_yticks([0,1,2,3,4,5])
ax.set_xticks([0,1,2],['再前一步','合爪动作前','动作执行后'],fontproperties=font,fontsize=11)
ax.set_ylabel('预计用时（秒）',fontproperties=font,color=grey,fontsize=11)
ax.legend(loc='upper left',frameon=False,prop=font)
ax=axes[1];ax.axhline(0,lw=1.35,color=navy)
for bump,col,name in [(0,orange,'原估计'),(.02,blue,'所有到达耗时减 20 ms')]:
    ax.plot(h,m[1]+bump,color=col,lw=1.5,alpha=.9)
    ax.plot(h[::4],m[1,::4]+bump,'o',ms=4.6,color=col,label=name)
ax.set_ylim(-.378,.061);ax.set_xlim(-.05,4.55);ax.set_yticks([-.3,-.2,-.1,0])
ax.set_xticks([0,.3,.9,1.5,2.1,2.7,3.3,3.9,4.5]); ax.set_ylabel('裕度（秒）',fontproperties=font,color=grey,fontsize=11)
ax.set_xlabel('向前外推时长（秒）',fontproperties=font,color=grey,fontsize=11)
ax.legend(loc='upper right',frameon=True,facecolor='white',edgecolor='white',framealpha=1,prop=font)
ax.annotate('最大裕度 −11.6 ms',(.3,m[1,4]),xytext=(1.66,-.085),color=orange,fontproperties=font,fontsize=11,
             arrowprops=dict(arrowstyle='->',color=orange))
label(fig,.057,.104,'原估计在 4.5 秒内没有过零，触发回退。把到达耗时统一减去 20 ms，原网格的估计从 %.2f 秒变为 %.2f 秒。'%(times[1],alt),12,True)
label(fig,.057,.047,'圆点为原 0.30 秒网格，细线连接 0.075 秒网格。扰动用于检验敏感性，未改变实际执行动作，也不代表真实模型偏差。',11,False,grey)
fig.savefig(D/'case.png',dpi=150)
