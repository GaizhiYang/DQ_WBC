"""Build the two summary panels from measured episodes and counts."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
d=Path(__file__).resolve().parent
data=pd.read_csv(d/"results.csv")
trials=pd.read_csv(d/"episodes.csv.gz")
font="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
bold=font.replace("Regular","Bold")
fp=lambda n,b=False: FontProperties(fname=bold if b else font,size=n)
ink="#13293e"
gray="#425872"
teal="#007e79"
copper="#b95826"
fig=plt.figure(figsize=(13.8,5.25),dpi=160,facecolor="#f6f8fa")
def text(x,y,s,fs=12,b=False,c=ink):
    fig.text(x,y,s,fontproperties=fp(fs,b),color=c)
text(.032,.907,"锁定抓姿后，持续改位置和旋转都有用",20,True)
text(.032,.836,"Wide V4 双头反馈版 25k  ·  45 种物体 × 40 次  ·  同一权重，独立改变首次锁定阶段的一项输出",12,False,gray)
text(.032,.71,"A   短时夹持通过率",15,True)
text(.534,.71,"B   原策略 298 次失败，在哪一步丢失？",15,True)
ax=fig.add_axes([.157,.208,.298,.446]); ax2=fig.add_axes([.70,.208,.24,.446])
keys=["normal","position","rotation","horizon"]
rates=data[data.group=="all"].set_index("probe").loc[keys].stable.to_numpy()/18
counts=trials[trials.probe=="normal"].stage.value_counts()
ys=np.arange(4)
for a,vals,lab,colors,lim in (
    (ax,rates,["正常修正","固定位置偏移","固定旋转偏移","只用当前时刻"],[teal,gray,gray,gray],105),
    (ax2,counts.loc[["no_pair","brief","slip","after_hold"]].values,["未形成双指接触证据","接触持续太短","持续接触但相对滑动","短持通过，旧任务失败"],[copper,copper,gray,gray],147)):
    a.set_xlim(0,lim)
    a.set_ylim(3.65,-.65)
    a.barh(ys,[lim]*4,height=.54,color="#e6edf3")
    a.barh(ys,vals,height=.54,color=colors)
    for y,v,s,c in zip(ys,vals,lab,colors):
        a.text(-.04*lim,y,s,va="center",ha="right",fontproperties=fp(11),color=ink)
        label=f"{v:.1f}%" if a==ax else str(v)
        a.text(v+.02*lim,y,label,va="center",fontproperties=fp(11,True),color=c)
    a.axis("off")
text(.032,.107,"短持检查要求双指对向受力、闭合受阻，且物体相对夹爪保持稳定。",10,False,gray)
text(.534,.107,"其中 239 次（80.2%）没有形成持续双指夹持证据。",11,True,copper)
text(.032,.042,"固定偏移时，候选仍随物体运动。上述数据来自旧双头策略的推理对照，尚未比较两种单头训练。",10,False,gray)
fig.savefig(d/"summary.png",dpi=155)
