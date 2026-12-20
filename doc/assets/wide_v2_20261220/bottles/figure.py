"""Compare actual Level02 collision meshes and first-close alignment."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import PolyCollection, LineCollection

D = Path(__file__).resolve().parent
HIGH = D.parents[3] / "DQ_high-level"
sys.path.insert(0, str(HIGH))
from tools.shape_pointnet import triangles

mpl.rcParams.update(
    {
        "font.family": font_manager.FontProperties(
            fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        ).get_name(),
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
navy, gray, cyan, red = "#163047", "#486278", "#007A74", "#C04D29"
mpl.rcParams.update(
    {
        "text.color": navy,
        "xtick.color": gray,
        "ytick.color": gray,
        "axes.labelcolor": gray,
        "axes.edgecolor": "#ced8df",
    }
)
# Rest heights in mm and upright yaw from the environment's init_height, init_quat.
assets = [
    ("bleach_cleanser", "漂白清洁剂", 124, 90),
    ("blue_moon", "蓝月亮", 124, 0),
    ("magic_clean", "清洁喷雾", 127, 0),
    ("potato_chip_1", "薯片筒", 86, 0),
]


def section(tri, h):
    v, w = tri.reshape(-1, 3), np.roll(tri, -1, axis=1).reshape(-1, 3)
    cross = (v[:, 2] < h) != (w[:, 2] < h)
    a, b = v[cross], w[cross]
    p = a[:, :2] + (b[:, :2] - a[:, :2]) * (h - a[:, 2:3]) / (b[:, 2:3] - a[:, 2:3])
    angles = np.deg2rad(np.arange(180))
    widths = np.ptp(p @ np.array([np.cos(angles), np.sin(angles)]), axis=0)
    return p.reshape(-1, 2, 2), widths


fig = plt.figure(figsize=(11.4, 6.2), facecolor="white")
fig.text(0.04, 0.928, "同样倾斜，薯片筒更常留在两指之间", fontsize=18, weight="bold")
fig.text(
    0.04,
    0.872,
    "Level02    /    Wide V2 15k    /    首次近距闭爪前，物体相对竖直倾斜 45°–60° 的 52 个回合",
    color=gray,
    fontsize=11,
)
fig.text(0.04, 0.792, "物体直立时的轮廓和截面", fontsize=13, weight="bold")
fig.text(0.568, 0.792, "闭爪时夹爪中心到物体长轴的距离", fontsize=13, weight="bold")
for n, (name, label, z, yaw) in enumerate(assets):
    tri = triangles(HIGH / "data/asset/obj_set" / name / "collision.obj") * 1000
    if yaw == 90:
        tri = tri[:, :, [1, 0, 2]] * [-1, 1, 1]
    tri[:, :, 2] += z
    sec, width = section(tri, 100)
    height = np.ptp(tri[:, :, 2])
    print(name, "height", round(height, 2), "width", width.min().round(2), width.max().round(2))
    if name == "magic_clean":
        for h in (180, 220):
            p, w = section(tri, h)
            print(h, w.min(), w.max(), (p.max((0, 1)) + p.min((0, 1))) / 2)
    x = 0.045 + 0.122 * n
    a = fig.add_axes([x, 0.379, 0.112, 0.322])
    color = cyan if n == 3 else "#3B6485"
    a.add_collection(
        PolyCollection(tri[:, :, [0, 2]], facecolors=color, edgecolors=color, linewidths=0.35)
    )
    a.set(xlim=(-68, 68), ylim=(-8, 267), aspect="equal")
    a.axhline(100, color="#f6b443", lw=2)
    a.axhline(-3, color="#c7d3dc", lw=1)
    a.axis("off")
    fig.text(x + 0.056, 0.727, label, ha="center", weight="bold")
    fig.text(x + 0.056, 0.348, f"{height/10:.1f} cm", ha="center", fontsize=10)
    a = fig.add_axes([x, 0.185, 0.112, 0.145])
    a.add_collection(LineCollection(sec, colors=color, linewidths=2))
    a.set(xlim=(-68, 68), ylim=(-55, 55), aspect="equal")
    a.axis("off")
    fig.text(x + 0.056, 0.16, f"{width.min():.0f}–{width.max():.0f} mm", ha="center", fontsize=10)
fig.text(0.04, 0.066, "黄线距带面 10 cm。下排是该截面沿不同夹持方向的宽度范围。", color=gray, fontsize=9.6)
data = pd.read_csv(D / "masks.csv.gz")
p = data[(data["case"] == "full") & (data.tilt_0ms > 45) & (data.tilt_0ms <= 60)]
ax = fig.add_axes([0.645, 0.285, 0.31, 0.40])
rng = np.random.default_rng(44)
for j, flag in enumerate([True, False]):
    rows = p[(p.object == "potato_chip_1") == flag]
    g = rows.radial_mm_0ms
    y = j + rng.uniform(-0.17, 0.17, len(g))
    win = rows.success.to_numpy()
    for s, c, marker in [(True, cyan, "o"), (False, red, "x")]:
        ix = win == s
        ax.scatter(g[ix], y[ix], s=33, color=c, marker=marker, lw=1.5, alpha=0.85, zorder=3)
    med = g.median()
    ax.vlines(med, j - 0.25, j + 0.25, color=navy, lw=1.6)
    ax.text(0, j + 0.33, f"中位数 {med:.1f} mm      抓稳 {win.sum()}/{len(g)}", size=10)
    print(flag, len(g), win.sum(), med, rows.both_200ms.sum())
ax.set_yticks([0, 1], ["薯片筒", "三种高瓶"])
ax.set(xlim=(0, max(80, p.radial_mm_0ms.max() + 5)), ylim=(-0.44, 1.69), xlabel="距离（mm）")
ax.grid(axis="x", color="#e1e8ec")
ax.spines["left"].set_visible(False)
ax.tick_params(length=0, pad=6)
fig.text(0.606, 0.112, "●   抓稳", color=cyan)
fig.text(0.713, 0.112, "×   失败", color=red)
fig.text(0.568, 0.066, "每个点代表一个回合。长轴取穿过物体坐标原点的局部 Z 轴。", color=gray, fontsize=9.6)
fig.savefig(D / "bottles.png", dpi=165)
