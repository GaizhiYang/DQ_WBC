"""Draw a side view in the object's coordinates and a paired preclosure retrieval comparison."""
from preclose import D
from contact import difference
import gzip,csv,numpy as np
from matplotlib import use
use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['axes.unicode_minus']=False
def words(ax,x,y,s,c='#1b3447',size=11,**opts):
    return ax.text(x,y,s,color=c,fontsize=size,fontproperties=font,**opts)
with gzip.open(D/'snapshots.csv.gz','rt') as f:
    s=next(r for r in csv.DictReader(f) if r['run']=='offset' and r['env_id']=='59' and r['lag']=='3')
assert s['object']=='lipton_tea'
g=np.load(D/'poses_tcp.npz')['lipton_tea']
p=np.array([float(s['p'+str(i)]) for i in range(3)])
R=np.array([float(s['r'+str(i)]) for i in range(9)]).reshape(3,3)
z=np.load(D/'contacts.npz')
i=np.where(z['offset_env']==59)[0][0]
q,S=z['offset_pos'][i],z['offset_rot'][i]
d,a=difference(p[None],R[None],g[:,:3,3],g[:,:3,:3])
dg,ag=difference(q[None],S[None],g[:,:3,3],g[:,:3,:3])
A,B=int(d.argmin()),int(((d/3)**2+(a/30)**2).argmin())
assert [A,B]==[2,0]
yaw=np.degrees(np.arccos(abs(g[A,:3,1]@g[B,:3,1])))
print('closing axis gap',yaw)
fig=plt.figure(figsize=(12.8,5.45),facecolor='white')
ax=fig.add_axes([.03,.16,.43,.68])
rust,green,ink,grey='#bc522b','#007966','#203d56','#496173'
ax.set_aspect('equal')
ax.set_xlim(-2.5,8);ax.set_ylim(1.3,9.25)
ax.set_xticks([-2,0,2,4,6,8]);ax.set_yticks([2,4,6,8])
ax.grid(color='#e7eef2',linewidth=.85)
ax.tick_params(length=0,labelcolor=grey,pad=7)
for sp in ax.spines.values():sp.set_visible(False)
def arrow(v,M,color,lw,ls):
    end=100*v[[0,2]]
    start=end-5.5*M[[0,2],2]
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',linewidth=lw,mutation_scale=14,linestyle=ls,
              shrinkB=2,shrinkA=0,color=color,zorder=4))
    ax.scatter(*end,s=34,color=color,zorder=5)
arrow(g[A,:3,3],g[A,:3,:3],rust,2.7,'-')
arrow(g[B,:3,3],g[B,:3,:3],green,2.7,'-')
arrow(q,S,ink,2.1,'--')
words(ax,-1.9,7.62,'按距离选  #2',rust,11)
words(ax,2.65,7.45,'联合选  #0',green,11,ha='center')
words(ax,5.52,7.84,'实际接触',ink,11,ha='center')
words(ax,7.9,1.48,'X (cm)',grey,10,ha='right')
words(ax,-2.4,8.82,'Z (cm)',grey,10)
title=fig.add_axes([0,0,1,1],frameon=False)
title.axis('off')
words(title,.043,.914,'立顿茶盒  /  同一抓取部位，两种入手方向',ink,16)
words(title,.043,.855,'物体系侧视图，箭头沿夹爪的接近方向，端点为抓取中心',grey,10)
words(title,.043,.053,'两种闭合轴相差 %.1f°。选择时距实际接触 0.32 秒。'%yaw,grey,10)
words(title,.525,.914,'提前选择一个抓法，能否对上随后实际抓姿？',ink,16)
words(title,.525,.855,'留出摆角，9 件物体，每件 8 个候选。每组同一批 647 次成功抓取。',grey,10)
b=fig.add_axes([.657,.219,.29,.558])
with open(D/'selection.csv') as f:rows=[r for r in csv.DictReader(f) if r['run']=='offset' and r['lag']=='3']
n=sum(int(r['n']) for r in rows)
assert n==647
b.set_xlim(0,80);b.set_ylim(-.55,4.55)
b.axis('off')
for j,(key,label) in enumerate([('pos','只看位置'),('rot','只看姿态'),('pos_jaw','位置 + 闭合轴'),('pos_forward','位置 + 接近轴'),('dual','位置 + 完整姿态')]):
    total=sum(int(r[key]) for r in rows)
    pct=total/n*100
    color=rust if j==0 else green if j==4 else '#96adbe'
    y=4-j
    b.barh(y,pct,color=color,height=.55)
    words(b,-2.5,y,label,ink,11,va='center',ha='right')
    words(b,pct+1.5,y,f'{pct:.1f}%',ink,11,va='center')
words(title,.525,.124,'匹配条件为同一候选位置误差 < 3 cm，完整姿态误差 < 30°。',grey,10)
words(title,.525,.053,'中位提前量 0.42 秒。完整姿态使用粗细两档评分。',grey,10)
fig.savefig(D/'choice.png',dpi=165)

