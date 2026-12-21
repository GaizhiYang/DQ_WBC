"""Same pre-closure frame. Intersect the collision hull with a plane through the pads."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import HalfspaceIntersection, ConvexHull
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle, Polygon

base = Path(__file__).resolve().parent
z = np.load(base / "planes.npz")["sugar_box"]
r = pd.read_csv(base.parent / "shapes26_joint_20261219/snapshots.csv.gz")
sel = "run=='front' and env_id==1089"
frame = r.query(sel + " and lag==1").iloc[0]
event = pd.read_csv(base / "near.csv.gz").query(sel).iloc[0]
assert frame.object == "sugar_box" and event.ok == 1
width = event.pre_jaw_cm * 10
p = frame[["p0", "p1", "p2"]].to_numpy(float)
R = frame[[f"r{i}" for i in range(9)]].to_numpy(float).reshape(3, 3)
N = z[:, :3] @ R[:, :2]
b = z[:, :3] @ (p + R[:, 2] * 0.020) + z[:, 3]
assert np.max(b) < 0
xy = HalfspaceIntersection(np.column_stack([N, b]), np.zeros(2)).intersections * 1000
poly = xy[ConvexHull(xy).vertices]
cosine = -p @ R[:, 2] / np.linalg.norm(p)
ink = "#18324a"


def font(size, bold=False):
    face = "Bold" if bold else "Regular"
    return FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-" + face + ".ttc", size=size)


fig = plt.figure(figsize=(10.2, 4.7), facecolor="#ffffff")
fig.text(0.04, 0.909, "糖盒不动，夹爪原地转 90°，哪些量会变？", fontproperties=font(17, True), color=ink)
fig.text(
    0.04,
    0.842,
    f"两图共用同一帧和同一截面    ·    末端位置不变    ·    接近轴不变    ·    指向物体的余弦均为 {cosine:.3f}",
    fontproperties=font(10.8),
    color="#465e70",
)
for i, (k, title, color) in enumerate(((1, "实测闭爪前", "#007962"), (0, "绕接近轴转 90° 的几何推算", "#bb4f24"))):
    xpos = 0.035 + 0.485 * i
    ax = fig.add_axes([xpos, 0.24, 0.443, 0.46], aspect="equal")
    ax.set_xlim(-116, 116)
    ax.set_ylim(-61, 61)
    ax.axis("off")
    fig.text(xpos + 0.222, 0.743, title, ha="center", color=ink, fontproperties=font(13, True))
    ax.add_patch(Polygon(poly, facecolor="#e3edf7", edgecolor="#6082a1", linewidth=1.6))
    t = -b / N[:, k] * 1000
    lo, hi = t[N[:, k] < 0].max(), t[N[:, k] > 0].min()
    for sign in (-1, 1):
        tip = sign * width / 2
        pos = tip if sign > 0 else tip - 9
        x, y, w, h = (-10, pos, 20, 9) if k == 1 else (pos, -10, 9, 20)
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="white", linewidth=1, zorder=4))
        q = np.eye(2)[k] * sign
        ax.annotate(
            "",
            xy=q * (width / 2 - 13),
            xytext=q * (width / 2 - 1),
            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.8},
            zorder=5,
        )
    ends = np.outer([lo, hi], np.eye(2)[k])
    ax.plot(*ends.T, ls="--", lw=1.5, color=color, zorder=3)
    ax.scatter(*ends.T, s=32, facecolor=color, edgecolor="#ffffff", linewidth=0.9, zorder=7)
    ax.plot(0, 0, marker="+", ms=10, mew=1.8, c=ink, zorder=6)
    verdict = "可以跨过" if lo >= -width / 2 and hi <= width / 2 else "张开也放不下"
    fig.text(
        xpos + 0.222,
        0.18,
        f"截面宽 {hi-lo:.1f} mm   ·   指间距 {width:.1f} mm   ·   {verdict}",
        color=color,
        ha="center",
        fontproperties=font(11, True),
    )
fig.text(
    0.04,
    0.066,
    "浅蓝为糖盒截面，色块为两指位置示意，虚线为闭合方向。截面取 TCP 沿接近轴前方 20 mm，右图未执行。",
    fontproperties=font(9.7),
    color="#50697e",
)
fig.savefig(base / "axis.png", dpi=150)
