"""Plot the paired fixed-layout tests embedded in the shipped Level02 bank."""
from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
import numpy as np

HERE = Path(__file__).resolve().parent
HIGH = HERE.parents[2] / "DQ_high-level"
sys.path.insert(0, str(HIGH))
from tools.visualize_d1_grasps import LABELS

path = HIGH / 'data/asset/d1_shapes/inputs_v2.npz'
with path.with_suffix('.csv').open() as stream:
    names = [r['object'] for r in csv.DictReader(stream)]
priority = ['power_drill', 'pitcher', 'book_holder_3', 'sugar_box', 'potato_chip_1']
names = priority + [n for n in names if n not in priority]
font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
fig, axes = plt.subplots(1, 2, figsize=(12, 12))
fig.subplots_adjust(left=.15, right=.97, top=.852, bottom=.048, wspace=.085)
ink = '#112e3f'
fig.text(.04, .952, '同一摆放下，有几个候选能把物体抓稳？', fontproperties=font, size=21, color=ink)
fig.text(.04, .919, '每格试 30 个抓姿，数字是成功数。浅红色表示 0 个。固定臂座，物体放在正前方 42 cm。', fontproperties=font, size=12, color=ink)
colors = LinearSegmentedColormap.from_list('hold', ['#ecf8f6','#87d2c4','#1c817e','#064b50'])
colors.set_under('#fce6df')
with np.load(path) as bank:
    for ax, variant, title in zip(axes, ['v1','v2'], ['V1  原候选库','V2  网格生成与仿真筛选']):
        grid = np.stack([bank[f'fixed/{variant}/{n}'].sum(1) for n in names])
        ax.imshow(grid, cmap=colors, vmin=1, vmax=30, aspect='auto', interpolation='nearest')
        ax.set_xticks(range(8), [f'{a:g}°' for a in np.arange(8)*45+11.25], size=9)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(names)), [LABELS[n] for n in names] if ax is axes[0] else [], fontproperties=font)
        ax.set_title(title, fontproperties=font, size=14, color=ink, pad=13)
        ax.tick_params(length=0, pad=7, colors=ink)
        ax.set_xticks(np.arange(7)+.5, minor=True)
        ax.set_yticks(np.arange(len(names)-1)+.5, minor=True)
        ax.tick_params(which='minor',length=0)
        ax.grid(which='minor', color='white', lw=1.2)
        for s in ax.spines.values():
            s.set_visible(False)
        for (y,x), val in np.ndenumerate(grid):
            color = 'white' if val>=17 else '#a33b1b' if val==0 else ink
            ax.text(x,y,str(val),color=color,ha='center',va='center',size=10)
fig.text(.04,.015,'角度相对物体默认摆放，电钻侧卧。逆解失败计 0。这里没有传送带运动，也没有策略选姿。',fontproperties=font,size=10,color=ink)
fig.savefig(HERE/'yaw.png',dpi=140)
