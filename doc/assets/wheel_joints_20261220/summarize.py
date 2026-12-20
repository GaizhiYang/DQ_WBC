"""Check pairing and summarize the episode counts for the Level02 comparison."""
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt

data = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
labels = {
    "wide": "Wide V2 · 15k",
    "aligned": "Aligned V2 · 15k",
    "itg": "ITG · 30k",
    "t": "当前时间 · 30k",
    "w2": "ITG W2 · 45件 · 30k",
    "i45": "ITG · 45件 · 15k",
}
trials = {k: pd.read_csv(data / (k + ".csv.gz")) for k in labels}
wide = trials["wide"]
summary = []
for key, df in trials.items():
    pd.testing.assert_frame_equal(df[["init", "env_id", "object"]], wide[["init", "env_id", "object"]])
    assert df.init.nunique() == 1560
    df = df[df.outcome != "physics_failed"]
    summary.append(
        dict(
            model=key,
            n=len(df),
            success=df.success.sum(),
            closed=df.closure_found.sum(),
            wheel=df.wheel.sum(),
            front=df.front.sum(),
            wheel_1s=(df.wheel_ms >= 1000).sum(),
            wheel_ms=df.wheel_ms.median(),
            before_ms=df.before_ms.median(),
            percent_time=(df.wheel_ms / df.seconds / 10).median(),
            body=df.chassis_collision.sum(),
            near5_close=(df.joint5_close < 5).sum(),
            near5_ever=(df.joint5_min < 5).sum(),
            near5_1s=(df.j5_ms >= 1000).sum(),
            any_joint_close=(df[[f"joint{n}_close" for n in range(1, 7)]].min(axis=1) < 5).sum(),
            near6_ever=(df.joint6_min < 5).sum(),
            base_cm=100 * df.base_x.median(),
            wrist_x_cm=100 * df.wrist_forward_m.median(),
            arm_cm=100 * df.arm_span_m.median(),
            cases_10N=df.test_10N.sum(),
            cases_1mm=df.test_1mm.sum(),
        )
    )
tab = pd.DataFrame(summary)
print(tab.round(3).to_string(index=False))
tab.to_csv(data / "summary.csv", index=False, float_format="%.7g")
ik = pd.read_csv(data / "shift.csv.gz")
assert np.array_equal(ik.env_id, wide[wide.closure_found].env_id)
for v in ("raw", "back3", "back3out10", "back3out20"):
    assert ik[v + "_fk_mm"].max() < 0.01 and ik[v + "_fk_deg"].max() < 0.01
    print(v, ik[v + "_valid"].sum(), ik[v + "_all5"].sum(), ik[v + "_all5_near30"].sum())

mpl.rcParams.update(
    {
        "font.family": font_manager.FontProperties(
            fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        ).get_name(),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#BDCBD2",
        "axes.unicode_minus": False,
        "text.color": "#152d43",
        "xtick.color": "#415970",
        "ytick.color": "#415970",
        "axes.labelcolor": "#415970",
        "font.size": 10,
    }
)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
fig.subplots_adjust(left=0.07, right=0.965, top=0.70, bottom=0.19, wspace=0.25)
fig.text(0.05, 0.90, "Wide 更常长时间抵住桌边，闭爪时腕部余量也更小", weight="bold", size=16)
fig.text(0.05, 0.83, "Level02  /  26 件物体  /  每组同一批 1,560 个初始场景  /  5 ms 采样", color="#415970", size=10)
for key, c, style in zip(
    ("wide", "aligned", "itg", "t"), ("#B94720", "#007869", "#345a9a", "#8463a7"), ("-", "-", "--", ":")
):
    d = trials[key]
    dur = np.arange(0, 4.01, 0.005)
    axes[0].plot(
        dur,
        (d.wheel_ms.to_numpy()[:, None] > dur * 1000).mean(0) * 100,
        label=labels[key],
        lw=2,
        color=c,
        linestyle=style,
    )
    gap = np.linspace(0, 90, 451)
    axes[1].plot(
        gap,
        (d.joint5_close.dropna().to_numpy()[:, None] <= gap).mean(0) * 100,
        lw=2,
        color=c,
        linestyle=style,
    )
axes[0].legend(loc="upper right", frameon=False, fontsize=9)
for ax, xtitle, title, cut in zip(
    axes, ["每回合累计接触时长（秒）", "第 5 关节到最近限位的角度（°）"], ["轮子接触时间超过横轴数值的回合占比", "闭爪时关节余量不超过横轴数值的回合占比"], [1, 5]
):
    ax.set_title(title, fontsize=11, loc="left", pad=12, weight="bold")
    ax.set_ylim(-2, 103)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel(xtitle)
    ax.grid(axis="y", color="#e3e9ec")
    ax.axvline(cut, ls="--", color="#8498a6", lw=1, zorder=0)
    ax.margins(x=0)
fig.text(0.05, 0.035, "左图含未接触回合。右图只统计发出近距闭爪指令的回合，取指令执行前的实际关节角。", color="#415970", size=9)
fig.savefig(data / "comparison.png", dpi=153)
