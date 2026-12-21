from pathlib import Path
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

p = Path(__file__).parent
f = pd.read_csv(p / "angles.csv")
font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
bold = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
fig, ax = plt.subplots(figsize=(9.6, 4.7))
fig.subplots_adjust(top=0.8, bottom=0.17, left=0.076, right=0.82)
fig.text(0.033, 0.902, "为什么选了斜抓，闭爪时却变成了俯抓？", fontproperties=bold, fontsize=16, color="#102d45")
fig.text(
    0.034,
    0.834,
    "Wide V3 XDown    /    首次近距闭爪前的角度中位数    /    离竖直向下越近，角度越小",
    fontproperties=font,
    fontsize=10,
    color="#516577",
)
ax.axhspan(0, 30, color="#f9f3e7", lw=0)
ax.axhline(30, color="#b58946", linestyle="--", lw=1.1)
ax.text(-1.93, 28.1, "俯抓区间", color="#88642e", fontproperties=font, fontsize=10, va="top")
t = -f.time_before_close_command_s
for key, col, name, pady in [
    ("nominal", "#4b6689", "所选候选", 1.8),
    ("goal", "#bd5923", "修正后目标", -1.6),
    ("cmd", "#89589a", "已有指令", 1.5),
    ("tcp", "#017763", "实际夹爪", -1.5),
]:
    v = f[key + "_median_deg"]
    ax.plot(t, v, color=col, lw=2.5, ls="--" if key == "cmd" else "-", zorder=4 if key == "cmd" else 3)
    ax.scatter(t.iloc[-1], v.iloc[-1], color=col, s=27, clip_on=False, zorder=3)
    ax.text(
        0.043,
        v.iloc[-1] + pady,
        f"{name}  {v.iloc[-1]:.1f}°",
        fontproperties=bold,
        fontsize=10.5,
        va="center",
        color=col,
    )
ax.set_xlim(-2.7, 0.01)
ax.set_ylim(10, 48)
ax.set_yticks([10, 20, 30, 40], ["10°", "20°", "30°", "40°"])
ax.set_xticks(
    [-2.7, -2.25, -1.8, -1.35, -0.9, -0.45, 0],
    ["2.70", "2.25", "1.80", "1.35", "0.90", "0.45", "闭爪"],
    fontproperties=font,
)
ax.set_xlabel("距首次近距闭爪指令的时间（秒）", fontproperties=font, color="#324e66")
for s in ax.spines.values():
    s.set_visible(False)
ax.grid(axis="y", color="#627d96", alpha=0.15)
ax.tick_params(axis="both", length=0, pad=7, labelsize=10, colors="#42586b")
fig.savefig(p / "angles.png", dpi=140)
