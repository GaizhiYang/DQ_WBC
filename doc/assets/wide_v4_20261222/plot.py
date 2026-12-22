from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib.ticker as mt
p=Path(__file__).resolve().parent
face=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
navy='#15324C';muted='#47647D';blue='#2361BB';teal='#007B6E';orange='#C05523';light='#E0E9F0';purple='#8253A2'
plt.rcParams.update({'font.family':face.get_name(),'text.color':navy,'axes.labelcolor':muted,'axes.titleweight':'bold','axes.titlecolor':navy,'xtick.color':muted,'ytick.color':muted,'font.size':12,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.edgecolor':light,'axes.unicode_minus':False})
df=pd.read_csv(p/'objects.csv')
ev=pd.read_csv(p/'eval.csv').set_index('run')
tr=pd.read_csv(p/'train.csv')
titles={'W':'Wide','A':'ESRA','N':'最近候选','T':'去时间塑形','P':'去位姿修正'}
colors=dict(zip('WANTP',[teal,blue,orange,purple,'#6a7884']))
def tx(x,y,t,fs=13,c=navy,bold=False,ha='left'):
 fig.text(x,y,t,fontsize=fs,color=c,fontweight=('bold' if bold else 'normal'),ha=ha,va='center')
fig=plt.figure(figsize=(14,8.5),facecolor='#F8FAFD')
tx(.046,.938,'Wide 在长盒上多抓稳 90 次，其他 41 件合计少 19 次',24,navy,True)
tx(.047,.877,'Level02 匀速传送带    /    V4 候选库    /    25,000 步固定权重    /    45 件物体各 40 次，共 1,800 个配对场景',14,muted)
tx(.061,.789,'01   同一物体，Wide 比 ESRA 多抓稳几次？',15,navy,True)
ax=fig.add_axes([.145,.134,.299,.600],facecolor='none')
objs=['lipton_tea','sugar_box','pudding_box','toothpaste_1','pitcher','plastic_banana','phillips_screwdriver','magic_clean','blue_moon','power_drill','bleach_cleanser','cleanser','poker_1','book_holder_3']
d=df.set_index('object').loc[objs];y=np.arange(len(d));v=d.W_wins-d.A_wins
ax.barh(y,v,color=[teal if n>0 else orange for n in v],height=.58)
ax.axvline(0,color=muted,lw=.8);ax.set_xlim(-24,30);ax.set_ylim(len(y)-.3,-.7);ax.set_yticks(y,labels=d.label);ax.tick_params(length=0,pad=6,labelsize=12)
ax.set_axisbelow(True);ax.grid(axis='x',color=light,linewidth=.8)
for i,n in enumerate(v): ax.text(n+(1 if n>0 else -1),i,f'{n:+}',ha='left' if n>0 else 'right',va='center',fontsize=12,fontweight='bold',color=teal if n>0 else orange)
tx(.059,.045,'选取差异明显的 14 件，单位为每 40 次中的净增减。',11,muted)
tx(.525,.789,'02   抓稳率和关节贴限要分开看',15,navy,True)
ax=fig.add_axes([.605,.494,.337,.239],facecolor='none')
keys=['W','A','T','N']
for j,k in enumerate(keys):
 x=ev.loc[k];y=j*1.07
 for yy,u,c in [(y,x.pct,blue),(y+.37,x.stable_clear/18,teal)]:
  ax.barh(yy,u,color=c,height=.29)
  ax.text(u+.7,yy,f'{u:.1f}%',va='center',color=c,fontweight='bold',fontsize=11.3)
ax.set_xlim(0,96);ax.set_ylim(3.93,-.32);ax.set_yticks(np.arange(4)*1.07+.185,labels=[titles[k] for k in keys]);ax.set_xticks([]);ax.tick_params(length=0,pad=8);ax.spines['bottom'].set_visible(False)
tx(.529,.445,'■  抓稳',12,blue,True);tx(.623,.445,'■  抓稳且累计贴限不足 1 秒',12,teal,True)
tx(.525,.353,'03   评分器能预测成功，却没选出更好的动作',15,navy,True)
tx(.527,.285,'同一场景仅改变锁定后的目标高度。1,796 组成对回放中，',12,muted)
tx(.527,.239,'只有 113 组改变成败。三次训练的 AUC 均超过 0.91。',12,muted)
for i,(v,t) in enumerate([('1,456','按原策略'),('1,429','统一降低 1 cm'),('1,446–1,452','按评分选择')]):
 x=[.574,.718,.873][i];tx(x,.146,v,20,teal if i==0 else navy,True,'center');tx(x,.089,t,11,muted,False,'center')
fig.savefig(p/'overview.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(14,5.4),facecolor='white',gridspec_kw=dict(left=.067,right=.972,bottom=.215,top=.78,wspace=.23))
tx(.05,.924,'训练过程    /    抓稳率和贴限时间占比',20,navy,True)
for i,(column,title) in enumerate([('macro_pct','45 件等权抓稳率（%）'),('Grasp geometry/arm near/all','任一臂关节距限位小于 5° 的步数占比（%）')]):
 ax=axes[i];ax.set_title(title,fontsize=13,loc='left',pad=9)
 for k in 'ANTPW':
  x=tr[tr.run==k]
  if i and k=='A':continue
  v=x[column].rolling(5,min_periods=1).mean()*(1 if i==0 else 100)
  ax.plot(x.step/1000,v,lw=2.7 if k=='W' else 2,color=colors[k],label=titles[k])
 ax.grid(axis='y',color=light,lw=.8);ax.set_xlim(0,30);ax.set_ylim(-2,84 if i==0 else 43);ax.tick_params(length=0,pad=6);ax.axvspan(22.8,24.96,alpha=.08,color=navy);ax.set_xlabel('训练步数（千步）',labelpad=5,fontsize=11)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5,bbox_to_anchor=(.5,.02),frameon=False)
fig.savefig(p/'training.png',dpi=155)
plt.close('all')
turn=pd.read_csv(p/'turn.csv')
fig,axes=plt.subplots(1,2,figsize=(14,5.25),facecolor='white',gridspec_kw=dict(left=.067,right=.972,bottom=.215,top=.78,wspace=.23))
tx(.05,.925,'闭爪前，修正目标和实际夹爪朝向相差多少？',20,navy,True)
for i,(k,title) in enumerate([('bottle','三种高瓶    /    118 次切换'),('box','四种长盒    /    159 次切换')]):
 x=turn[turn.group==k]
 ax=axes[i];ax.set_title(title,fontsize=13,loc='left',pad=8)
 for f,l,c in [('actual_down','本步动作前实测角度',teal),('target_down','本步修正目标角度',orange)]:
  ax.plot(x.step,x[f],label=l,color=c,lw=2.5,marker='o',ms=5)
  ax.text(.2,x[f].iloc[-1],f'{x[f].iloc[-1]:.1f}°',va='center',color=c,fontsize=11)
 ax.axhline(30,ls='--',lw=1,color=muted,alpha=.75)
 ax.set_xticks([-10,-8,-6,-4,-2,0]);ax.set_yticks([0,10,20,30,40,50,60],labels=[f'{j}°' for j in range(0,61,10)])
 ax.set_xlim(-10.25,1.45);ax.set_ylim(0,61);ax.grid(axis='y',color=light)
 ax.tick_params(length=0,pad=6);ax.set_xlabel('相对高层步数，0 为首次触发 POST 的动作',fontsize=11,labelpad=5)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.5,.02),frameon=False)
fig.savefig(p/'turn.png',dpi=155)
