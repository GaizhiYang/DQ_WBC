#!/usr/bin/env python3
"""Figures of doc/论文主线_拦截时间引导_20261213.md (the 2026-12-13 paper main line).

Standard library only (no matplotlib, no tensorboard). Writes three SVGs with a
white background and Noto Sans CJK SC first in the font list; when Google Chrome
or Chromium is installed, also a 2x PNG next to each:

  01_pursuit_vs_intercept  point-mass geometry: the greedy direction of each potential
  02_framework             the method: training-only interception time, deployable actor
  03_learning_curves       seed-44 training curves, read from the runs' tfevents files

    python3 doc/assets/paper_mainline_20261213/render_figures.py [--no-png]

Text markup: x_t and x_{t+1} are subscripts, x^{priv} and tau^* superscripts.
No combining accents: CJK fonts do not attach them.
"""
from __future__ import annotations

import glob
import html
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
RUNS = REPO / "DQ_high-level" / "DQ_teacher" / "d1-piper-pick-multi-ekf"
FONT = ("'Noto Sans CJK SC', 'Noto Sans SC', 'Source Han Sans SC', 'PingFang SC', "
        "'Microsoft YaHei', sans-serif")
INK, NOTE, MUTED, GRID, AXIS = "#233247", "#66768A", "#8A96A6", "#E6E9EE", "#9AA3AE"
PALETTE = {  # (fill, stroke), as in the other figure sets under doc/assets
    "input": ("#EAF3FF", "#3D77B1"),
    "learn": ("#E9F6EE", "#438B64"),
    "fixed": ("#F0F2F5", "#7C8795"),
    "truth": ("#FFF7CC", "#B79A35"),
    "output": ("#FFF0DF", "#C68035"),
    "loss": ("#FDEBEC", "#C2626B"),
}
LINES = {  # arrow colour, dashed
    "deploy": ("#3D77B1", False),
    "priv": ("#A8841F", False),
    "reward": ("#C68035", False),
    "value": ("#438B64", False),
    "train": ("#B35A66", True),
    "action": ("#4A5668", False),
}
# Categorical series colours: the dataviz reference palette, slots 1-5 in fixed order
# (validated: adjacent CVD dE >= 9.1, normal-vision dE >= 19.6 on the light surface).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
TITLE_SIZE, BODY_SIZE, LABEL_SIZE = 14, 12.5, 11.5
LINE_HEIGHT, PAD = 18, 10
WARNINGS = []


# ----------------------------------------------------------------------------- text
def parse(text):
    """[(chunk, mode)]: mode "n" normal, "sub" or "sup"."""
    parts, i, normal = [], 0, ""
    while i < len(text):
        ch = text[i]
        if ch in "_^" and i + 1 < len(text):
            if normal:
                parts.append((normal, "n"))
                normal = ""
            mode = "sub" if ch == "_" else "sup"
            if text[i + 1] == "{":
                end = text.index("}", i + 2)
                parts.append((text[i + 2:end], mode))
                i = end + 1
            else:
                parts.append((text[i + 1], mode))
                i += 2
            continue
        normal += ch
        i += 1
    if normal:
        parts.append((normal, "n"))
    return parts


def char_width(ch):
    """Rough advance in em; CJK fonts draw arrows and full-width punctuation 1 em wide."""
    code = ord(ch)
    if 0x2E80 <= code <= 0x9FFF or 0x3000 <= code <= 0x303F or 0xFF00 <= code <= 0xFFEF:
        return 1.0
    if ch in "→←①②③④⑤“”":
        return 1.0
    if ch == " ":
        return 0.28
    if ch in "ilIj.,:;|!'()[]{}/":
        return 0.32
    if ch.isdigit():
        return 0.56
    if ch.isupper():
        return 0.66
    if ch.islower():
        return 0.54
    return 0.62


def text_width(text, size):
    return sum(char_width(ch) * size * (0.72 if mode in ("sub", "sup") else 1.0)
               for chunk, mode in parse(text) for ch in chunk)


def tspans(text, size):
    """Sub/superscripts as tspans shifted with dy (supported by every SVG renderer)."""
    out, offset = [], 0.0
    for chunk, mode in parse(text):
        target = {"sub": 0.26 * size, "sup": -0.38 * size}.get(mode, 0.0)
        attrs = []
        if target != offset:
            attrs.append(f'dy="{target - offset:.2f}"')
            offset = target
        if mode in ("sub", "sup"):
            attrs.append(f'font-size="{0.72 * size:.2f}"')
        attr = (" " + " ".join(attrs)) if attrs else ""
        out.append(f"<tspan{attr}>{html.escape(chunk, quote=False)}</tspan>")
    return "".join(out)


def text(x, y, content, size=BODY_SIZE, anchor="start", weight="normal", color=INK, halo=False, chip=False):
    """One line of text. halo: white outline; chip: white box behind (for labels on lines)."""
    stripped = content.lstrip(" ")
    content = " " * (len(content) - len(stripped)) + stripped  # SVG collapses ordinary spaces
    out = []
    if chip:
        width = text_width(content, size) + 8
        left = {"start": x - 4, "middle": x - width / 2, "end": x - width + 4}[anchor]
        out.append(f'<rect x="{left:.1f}" y="{y - size:.1f}" width="{width:.1f}" height="{size + 5:.1f}" '
                   f'rx="3" fill="#FFFFFF"/>')
    extra = ' paint-order="stroke" stroke="#FFFFFF" stroke-width="4" stroke-linejoin="round"' if halo else ""
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
               f'fill="{color}"{extra}>{tspans(content, size)}</text>')
    return "".join(out)


# ----------------------------------------------------------------------------- shapes
def check(key, content, size, available):
    width = text_width(content, size)
    if width > available:
        WARNINGS.append(f"{key}: '{content}' needs ~{width:.0f}px of {available:.0f}px")


def box(key, x, y, w, h, kind, title, lines=(), title_size=TITLE_SIZE, size=BODY_SIZE, radius=8):
    """Rounded box: bold centred title, then left-aligned lines; ("note", s) lines are grey."""
    fill, stroke = PALETTE[kind]
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" '
           f'stroke="{stroke}" stroke-width="1.4"/>',
           text(x + w / 2, y + 22, title, title_size, "middle", "bold")]
    check(key, title, title_size, w - 2 * PAD)
    baseline = y + 22 + 20
    for line in lines:
        style, content = line if isinstance(line, tuple) else ("body", line)
        if content:
            out.append(text(x + PAD, baseline, content, size, color=NOTE if style == "note" else INK))
            check(key, content, size, w - 2 * PAD)
        baseline += LINE_HEIGHT
    if baseline - LINE_HEIGHT + 6 > y + h:
        WARNINGS.append(f"{key}: {len(lines)} lines overflow the box height")
    return "\n".join(out)


def region(x, y, w, h, fill, stroke, label, color, dash=None):
    dashes = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="1.6"{dashes}/>\n' + text(x + 14, y + 22, label, 13.5, weight="bold", color=color))


def arrow(points, kind, label=None, at=None, anchor="middle", chip=False):
    color, dashed = LINES[kind]
    path = " ".join(("M" if i == 0 else "L") + f"{x},{y}" for i, (x, y) in enumerate(points))
    dash = ' stroke-dasharray="7 5"' if dashed else ""
    out = [f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.7"{dash} '
           f'marker-end="url(#head-{kind})"/>']
    if label:
        out.append(text(at[0], at[1], label, LABEL_SIZE, anchor, color=color, halo=not chip, chip=chip))
    return "\n".join(out)


def markers():
    return "\n".join(
        f'<marker id="head-{kind}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>'
        for kind, (color, _) in LINES.items())


def svg(width, height, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="{html.escape(FONT)}">\n'
            f"<title>{html.escape(title)}</title>\n<defs>\n{markers()}\n</defs>\n"
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>\n{body}\n</svg>\n')


# ----------------------------------------------------------------------------- charts
def axes(x0, y0, w, h, xr, yr, xticks, yticks, xfmt, yfmt, xlabel, ylabel):
    """Recessive grid and axes; returns (parts, X, Y) with data-to-pixel maps."""
    (xmin, xmax), (ymin, ymax) = xr, yr
    X = lambda v: x0 + (v - xmin) / (xmax - xmin) * w
    Y = lambda v: y0 + h - (v - ymin) / (ymax - ymin) * h
    parts = []
    for v in yticks:
        parts.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x0 + w}" y2="{Y(v):.1f}" stroke="{GRID}" '
                     f'stroke-width="1"/>')
        parts.append(text(x0 - 8, Y(v) + 4, yfmt(v), 11.5, "end", color=NOTE))
    for v in xticks:
        parts.append(f'<line x1="{X(v):.1f}" y1="{y0 + h}" x2="{X(v):.1f}" y2="{y0 + h + 5}" stroke="{AXIS}" '
                     f'stroke-width="1"/>')
        parts.append(text(X(v), y0 + h + 20, xfmt(v), 11.5, "middle", color=NOTE))
    parts.append(f'<line x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" y2="{y0 + h}" stroke="{AXIS}" stroke-width="1.2"/>')
    parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + h}" stroke="{AXIS}" stroke-width="1.2"/>')
    parts.append(text(x0 + w / 2, y0 + h + 44, xlabel, 12.5, "middle", color=INK))
    parts.append(f'<text x="{x0 - 52}" y="{y0 + h / 2}" font-size="12.5" text-anchor="middle" fill="{INK}" '
                 f'transform="rotate(-90 {x0 - 52} {y0 + h / 2})">{tspans(ylabel, 12.5)}</text>')
    return parts, X, Y


def polyline(points, color, width=2.0, dash=None, clip=None):
    dashes = f' stroke-dasharray="{dash}"' if dash else ""
    clipping = f' clip-path="url(#{clip})"' if clip else ""
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return (f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linejoin="round" stroke-linecap="round"{dashes}{clipping}/>')


def clip_rect(name, x, y, w, h):
    return f'<clipPath id="{name}"><rect x="{x}" y="{y}" width="{w}" height="{h}"/></clipPath>'


def dot(x, y, color, r=4.5):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" stroke="#FFFFFF" stroke-width="2"/>'


def legend_row(x, y, items, size=12):
    """items: (colour, dash, label); a short line sample, then ink-coloured text."""
    parts = []
    for color, dash, label in items:
        parts.append(polyline([(x, y - 4), (x + 30, y - 4)], color, 2.4, dash))
        parts.append(text(x + 38, y, label, size))
        x += 62 + text_width(label, size)
    return parts, x


# ----------------------------------------------------------------------------- figure 1
def framework():
    width, height = 1400, 880
    parts = [text(width / 2, 40, "拦截时间引导：训练时用 τ^*，部署时不用", 24, "middle", "bold", "#1F2D3D"),
             text(width / 2, 66, "机器人在线学自己的到达时间 T，与物体的未来运动合成最早拦截时间 τ^*；"
                  "τ^* 只进入奖励和 critic，actor 不增加任何输入", 14, "middle", color="#5A6B7F")]

    parts.append(region(250, 86, 1130, 366, "#FFFDF4", "#D8C27D",
                        "训练期专用：只在仿真中计算，部署时全部去掉", "#8A6D1F", "7 5"))
    parts.append(region(250, 490, 1130, 228, "#F5F9FF", "#9DBBE0",
                        "可部署 actor π_θ：训练与部署是同一个网络", "#2F5F93"))
    parts.append('<line x1="250" y1="471" x2="1380" y2="471" stroke="#C2626B" stroke-width="2" '
                 'stroke-dasharray="10 6"/>')
    parts.append(text(815, 476, "信息边界：T、τ^*、特权未来和小车速度只进入奖励与 critic，不进入 actor 的输入",
                      12.5, "middle", "bold", "#A1404C", chip=True))

    parts.append(box("sim", 30, 96, 190, 520, "fixed", "仿真环境", [
        "Isaac Gym，8192 个环境",
        "D1 轮腿四足",
        "+ Piper-L 机械臂",
        "Level03 随机运动小车",
        "30 种物体，",
        "每种 30 个抓取候选",
        "",
        "完整状态 x_t",
        "s_t  本体与控制器状态",
        "X_t  物体位姿",
        "ξ_t  小车平面速度、偏航率",
        "",
        ("note", "小车 0.15–0.45 m/s，"),
        ("note", "偏航率 ≤ 0.4 rad/s"),
        ("note", "底盘指令上限 0.8 m/s"),
        ("note", "高层控制周期约 0.15 s"),
        ("note", "成功：举起 0.2 m 并保持")]))
    parts.append(box("lowlevel", 30, 640, 190, 78, "fixed", "低层执行", [
        "冻结的 ONNX 运动策略",
        "末端增量 → IK；夹爪"]))

    parts.append(box("reach", 272, 120, 300, 156, "learn", "具身到达时间 T(s, p)", [
        "后见样本：s_t 与 t+k 时刻的末端位置",
        "标签 kΔt ≥ 真实最短时间",
        "expectile 0.1 回归 → 能力的下包络",
        "T = 物理下界 + softplus(残差) ≤ 8 s",
        "每个 rollout 在线更新，用 EMA 副本查询"]))
    parts.append(box("future", 272, 292, 300, 136, "fixed", "特权未来：常速外推", [
        "按小车当前 (v_x, v_y, ω) 闭式外推",
        "候选位置 p_c(t+h)",
        "h = 0, 0.3, …, 4.5 s；c = 1…30",
        ("note", "与 EKF 预测属于同一模型类")]))
    parts.append(box("search", 604, 120, 280, 316, "fixed", "拦截搜索（16 × 30 次查询）", [
        "m(h) = h − min_c T(s, p_c(t+h))",
        "τ^*：m(h) 首次 ≥ 0 的时刻（插值）",
        "不过零时 τ^* = min_c T(s, p_c(t+4.5))",
        "c^*、h^*：最早可行的候选与时域",
        "p^* = p_{c*}(t+h^*)"]))
    parts.append(box("priv", 616, 270, 256, 154, "truth", "特权拦截量 x^{priv}（11 维）", [
        "τ^*  最早拦截时间",
        "c^*、h^*  拦截候选与时域",
        "p^*  拦截点（坐标系 A）",
        "M  剩余时间内的最大裕度",
        "小车速度；4.5 s 内是否可行"], title_size=13))
    parts.append(box("reward", 914, 120, 248, 118, "output", "奖励：拦截塑形", [
        "Φ = 1 − τ^*/8 s（举起后为 1）",
        "F_t = γΦ(x_{t+1}) − Φ(x_t)",
        ("note", "T 在线更新 → 动态势函数")]))
    parts.append(box("critic", 914, 254, 248, 118, "learn", "价值：特权 critic", [
        "V_φ(o_{t−3:t}, t, x^{priv}_t)",
        "只用于计算优势",
        ("note", "actor 看不到 x^{priv}")]))
    parts.append(box("ppo", 1190, 120, 178, 252, "loss", "PPO 更新", [
        "r_t = r_{task} + F_t",
        "GAE：γ 0.99，λ 0.95",
        "优势基于 V_φ",
        "",
        ("note", "没有辅助损失"),
        ("note", "（选择监督已去掉）")]))

    parts.append(box("obs", 268, 526, 214, 176, "input", "可部署观测 o_{t−3:t}", [
        "物体位姿（视觉估计）X_t",
        "EKF 预测 X_{t+h}，h ≤ 0.9 s",
        "30 个候选 G_c（坐标系 A）",
        "末端位姿、关节、控制器量",
        "物体点云特征；最近 4 帧"]))
    parts.append(box("tokens", 506, 526, 214, 176, "fixed", "时空候选 token", [
        "G_{h,c} = X_{t+h} X_t^{−1} G_c",
        "h ∈ {0, 0.3, 0.6, 0.9} s",
        "4 × 30 = 120 个 token",
        "末端系中的相对位姿",
        "到达所需的速度"]))
    parts.append(box("encoder", 744, 526, 200, 176, "learn", "集合编码器", [
        "token MLP → 池化 → 读出",
        "z ∈ ℝ^{32}",
        ("note", "池化权重实际近似均匀，"),
        ("note", "相当于 DeepSets 平均"),
        ("note", "（不做显式选择）")]))
    parts.append(box("policy", 968, 526, 194, 176, "learn", "策略 MLP", [
        "μ_θ(ψ(o_{t−3:t}), z)",
        "a_t：底盘 v_x、ω_z，",
        "末端位姿增量，夹爪"]))

    parts.append(box("deploy", 250, 748, 1130, 72, "input", "部署（真机）：只保留上面这条 actor 链", [
        "相机 + 6D 位姿估计 → EKF（0.3 / 0.6 / 0.9 s）+ 30 个候选 + 本体感知 → 同一个 π_θ → 低层执行"
        " → D1 + Piper-L；不需要 T、拦截搜索、特权量和 critic"], title_size=14))

    parts += [
        arrow([(220, 196), (272, 196)], "priv", "后见缓冲", (246, 188), chip=True),
        arrow([(220, 360), (272, 360)], "priv", "X_t, ξ_t", (246, 352), chip=True),
        arrow([(572, 196), (604, 196)], "priv", "T", (588, 188)),
        arrow([(572, 360), (616, 360)], "priv"),
        arrow([(884, 178), (914, 178)], "priv", "τ^*", (899, 170)),
        arrow([(872, 312), (914, 312)], "priv"),
        arrow([(1162, 178), (1190, 178)], "reward"),
        arrow([(1162, 312), (1190, 312)], "value"),
        arrow([(1279, 372), (1279, 614), (1162, 614)], "train", "更新 θ", (1288, 560), "start"),
        arrow([(220, 600), (268, 600)], "deploy", "o_t", (244, 592), chip=True),
        arrow([(482, 614), (506, 614)], "deploy"),
        arrow([(720, 614), (744, 614)], "deploy"),
        arrow([(944, 614), (968, 614)], "deploy", "z", (956, 606)),
        arrow([(1065, 702), (1065, 732), (125, 732), (125, 718)], "action",
              "a_t：底盘速度指令、末端位姿增量、夹爪开合", (640, 728), chip=True),
        arrow([(125, 640), (125, 616)], "action", "关节力矩", (133, 632), "start"),
    ]

    x = 40
    for kind, label in (("input", "可部署的观测与模块"), ("learn", "学习的网络"),
                        ("fixed", "几何计算与固定模块"), ("truth", "只在训练中使用的特权量"),
                        ("output", "奖励"), ("loss", "参数更新")):
        fill, stroke = PALETTE[kind]
        parts.append(f'<rect x="{x}" y="836" width="24" height="15" rx="3" fill="{fill}" stroke="{stroke}" '
                     f'stroke-width="1.3"/>')
        parts.append(text(x + 32, 848, label, 12))
        x += 44 + text_width(label, 12)
    x = 40
    for kind, label in (("deploy", "可部署数据流"), ("priv", "特权数据流（只在训练中）"),
                        ("reward", "塑形奖励"), ("value", "价值与优势"),
                        ("train", "梯度与参数更新（只在训练中）"), ("action", "动作与执行")):
        parts.append(arrow([(x, 868), (x + 34, 868)], kind))
        parts.append(text(x + 42, 872, label, 12))
        x += 58 + text_width(label, 12)
    if x > width:
        WARNINGS.append("figure 1 legend rows exceed the figure width")
    return width, height, "拦截时间引导：方法框架", "\n".join(parts)


# ----------------------------------------------------------------------------- figure 2
def tau_star(robot, obj, u, speed):
    """Earliest interception time of a point robot (max speed `speed`) and a target at velocity (u, 0)."""
    rx, ry = obj[0] - robot[0], obj[1] - robot[1]
    a, b, c = u * u - speed * speed, 2 * rx * u, rx * rx + ry * ry
    return (-b - math.sqrt(b * b - 4 * a * c)) / (2 * a)


def pursuit(speed, u, d0, dt=0.0005):
    robot, obj, t, path = [0.0, 0.0], [0.0, d0], 0.0, [(0.0, 0.0)]
    while t < 30:
        dx, dy = obj[0] - robot[0], obj[1] - robot[1]
        d = math.hypot(dx, dy)
        if d <= speed * dt:
            break
        robot[0] += speed * dx / d * dt
        robot[1] += speed * dy / d * dt
        obj[0] += u * dt
        t += dt
        path.append(tuple(robot))
    return path, t


def motivation():
    width, height = 1400, 720
    speed, u, d0 = 0.8, 0.45, 2.0
    parts = [text(width / 2, 40, "为什么用拦截时间而不是距离做势函数（点质量模型）", 24, "middle", "bold", "#1F2D3D"),
             text(width / 2, 66, f"机器人最快 {speed} m/s（D1 底盘指令上限），物体以 {u} m/s 横穿（Level03 小车上限），"
                  f"初始距离 {d0:.0f} m", 14, "middle", color="#5A6B7F")]

    # (a) paths
    x0, y0, w, h = 110, 120, 470, 500
    frame, X, Y = axes(x0, y0, w, h, (-0.25, 2.1), (-0.2, 2.3), [0, 0.5, 1.0, 1.5, 2.0],
                       [0, 0.5, 1.0, 1.5, 2.0], lambda v: f"{v:g}", lambda v: f"{v:g}", "x（m）", "y（m）")
    parts += frame
    parts.append(text(x0, y0 - 18, "(a) 两种追法的路径", 15, weight="bold"))
    path, t_pursuit = pursuit(speed, u, d0)
    t_intercept = d0 / math.sqrt(speed * speed - u * u)
    meet = (u * t_intercept, d0)
    parts.append(polyline([(X(-0.1), Y(d0)), (X(2.05), Y(d0))], MUTED, 1.6, "4 4"))
    for second in (1, 2, 3):
        parts.append(f'<line x1="{X(u * second):.1f}" y1="{Y(d0) - 5:.1f}" x2="{X(u * second):.1f}" '
                     f'y2="{Y(d0) + 5:.1f}" stroke="{MUTED}" stroke-width="1.6"/>')
        parts.append(text(X(u * second), Y(d0) - 10, f"{second} s", 11, "middle", color=NOTE))
    parts.append(text(X(2.05), Y(d0) + 18, "物体轨迹 →", 12, "end", color=NOTE))
    lead = math.degrees(math.asin(u / speed))
    parts.append(polyline([(X(0), Y(0)), (X(0), Y(d0))], MUTED, 1.2, "3 4"))
    parts.append(text(X(0) + 6, Y(1.25), "初始视线", 11.5, color=NOTE, halo=True))
    arc = [(X(0.42 * math.sin(math.radians(a))), Y(0.42 * math.cos(math.radians(a))))
           for a in range(0, int(round(lead)) + 1)]
    parts.append(polyline(arc, INK, 1.2))
    parts.append(polyline([(X(px), Y(py)) for px, py in path[::40]] + [(X(path[-1][0]), Y(path[-1][1]))],
                          SERIES[1], 2.4))
    parts.append(polyline([(X(0), Y(0)), (X(meet[0]), Y(meet[1]))], SERIES[0], 2.4))
    parts.append(dot(X(0), Y(0), INK))
    parts.append(text(X(0) + 10, Y(0) + 4, "机器人", 12))
    parts.append(dot(X(0), Y(d0), MUTED))
    parts.append(text(X(0) - 8, Y(d0) - 10, "物体起点", 12, "end", color=NOTE))
    parts.append(dot(X(meet[0]), Y(meet[1]), SERIES[0]))
    parts.append(dot(X(path[-1][0]), Y(path[-1][1]), SERIES[1]))
    parts.append(text(X(0.36), Y(0.24), f"提前角 {lead:.0f}°", 12, halo=True))
    items = [(SERIES[0], None, f"拦截：直奔会合点，{t_intercept:.2f} s 接住"),
             (SERIES[1], None, f"纯追踪：始终朝向物体，{t_pursuit:.2f} s 接住")]
    rows, _ = legend_row(x0 - 60, y0 + h + 72, items)
    parts += rows

    # (b) immediate shaping reward versus heading
    x1, w1 = 760, 560
    low = -1.0
    frame, X, Y = axes(x1, y0, w1, h, (-90, 90), (low, 1.1), [-90, -60, -30, 0, 30, 60, 90],
                       [-1.0, -0.5, 0, 0.5, 1.0], lambda v: f"{v:g}°", lambda v: f"{v:g}",
                       "机器人朝向偏离视线的角度 ψ（正值偏向物体运动方向）", "势函数的瞬时增长率（归一化，最大为 1）")
    parts += frame
    parts.append(clip_rect("panel-b", x1, y0, w1, h))
    parts.append(text(x1, y0 - 18, "(b) 两种势函数在起点给出的瞬时塑形奖励", 15, weight="bold"))
    delta, tau0 = 1e-6, tau_star((0.0, 0.0), (0.0, d0), u, speed)
    angles = [a / 2 for a in range(-180, 181)]
    dist_rate, tau_rate = [], []
    for angle in angles:
        psi = math.radians(angle)
        dist_rate.append(math.cos(psi))
        moved = tau_star((speed * math.sin(psi) * delta, speed * math.cos(psi) * delta), (u * delta, d0), u, speed)
        tau_rate.append(-(moved - tau0) / delta)
    parts.append(f'<line x1="{X(-90)}" y1="{Y(0):.1f}" x2="{X(90)}" y2="{Y(0):.1f}" stroke="{AXIS}" '
                 f'stroke-width="1.2"/>')
    for angle in (0.0, lead):
        parts.append(f'<line x1="{X(angle):.1f}" y1="{Y(1.1):.1f}" x2="{X(angle):.1f}" y2="{Y(low):.1f}" '
                     f'stroke="{MUTED}" stroke-width="1.2" stroke-dasharray="4 4"/>')
    parts.append(polyline([(X(a), Y(r)) for a, r in zip(angles, dist_rate)], SERIES[1], 2.4, clip="panel-b"))
    parts.append(polyline([(X(a), Y(r)) for a, r in zip(angles, tau_rate)], SERIES[0], 2.4, clip="panel-b"))
    parts.append(text(X(lead) + 8, Y(-0.62), f"arcsin(u/V) = {lead:.1f}°", 11.5, color=NOTE, halo=True))
    tau_at_zero = tau_rate[angles.index(0.0)]
    dist_at_lead = math.cos(math.radians(lead))
    parts.append(dot(X(0), Y(1.0), SERIES[1]))
    parts.append(dot(X(lead), Y(1.0), SERIES[0]))
    parts.append(dot(X(0), Y(tau_at_zero), SERIES[0], 3.5))
    parts.append(dot(X(lead), Y(dist_at_lead), SERIES[1], 3.5))
    parts.append(text(X(0) - 8, Y(1.0) - 10, "纯追踪方向", 12, "end", halo=True))
    parts.append(text(X(lead) + 8, Y(1.0) - 10, f"拦截方向（{lead:.0f}°）", 12, halo=True))
    parts.append(text(X(0) - 8, Y(tau_at_zero) + 18, f"{tau_at_zero:.2f}", 11.5, "end", color=NOTE, halo=True))
    parts.append(text(X(lead) + 8, Y(dist_at_lead) + 16, f"{dist_at_lead:.2f}", 11.5, color=NOTE, halo=True))
    items = [(SERIES[0], None, "拦截时间势 Φ = −τ^*"), (SERIES[1], None, "距离势 Φ = −‖物体 − 机器人‖")]
    rows, _ = legend_row(x1, y0 + h + 72, items)
    parts += rows
    return width, height, "追踪与拦截：两种势函数的贪心方向", "\n".join(parts)


# ----------------------------------------------------------------------------- figure 3
def _varint(buf, i):
    shift = result = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def _fields(buf):
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 1:
            value, i = buf[i:i + 8], i + 8
        elif wire == 2:
            length, i = _varint(buf, i)
            value, i = buf[i:i + length], i + length
        elif wire == 5:
            value, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"protobuf wire type {wire}")
        yield number, wire, value


def read_scalars(run_dir, wanted):
    """{tag: [(step, value)]} of simple-value scalars from every tfevents file of a run."""
    out = {tag: [] for tag in wanted}
    for path in sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*"))):
        data = Path(path).read_bytes()
        i = 0
        while i + 12 <= len(data):
            (length,) = struct.unpack("<Q", data[i:i + 8])
            record = data[i + 12:i + 12 + length]
            i += 12 + length + 4
            step, summary = 0, None
            for number, _, value in _fields(record):
                if number == 2:
                    step = value
                elif number == 5:
                    summary = value
            if summary is None:
                continue
            for number, _, value in _fields(summary):
                if number != 1:
                    continue
                tag = scalar = None
                for n2, w2, v2 in _fields(value):
                    if n2 == 1:
                        tag = v2.decode("utf8", "replace")
                    elif n2 == 2 and w2 == 5:
                        scalar = struct.unpack("<f", v2)[0]
                if tag in out and scalar is not None:
                    out[tag].append((step, scalar))
    return {tag: sorted(points) for tag, points in out.items()}


HARD8 = ("pitcher", "power_drill", "book_holder_3", "lipton_tea", "sugar_box", "plate_holder",
         "phillips_screwdriver", "plastic_banana")
CURVES = (  # run, label, colour slot, dash
    ("esra_pos_nosup_multi30_s44", "位置 T，无监督（主配置）", 0, None),
    ("ekf_gfm_multi30_s44", "C：公平基线（无 T）", 1, None),
    ("esra_6d_nosup_tcpfix_multi30_s44", "6D T，无监督（坐标修复后）", 2, None),
    ("esra_6d_nosup_multi30_s44", "6D T，无监督（旧坐标，有 bug）", 3, "7 5"),
    ("esra_full_pos_multi30_s44", "位置 T + 选择监督", 4, None),
)


def smooth(points, k=5):
    half = k // 2
    out = []
    for i in range(len(points)):
        window = points[max(0, i - half):i + half + 1]
        out.append((points[i][0], sum(v for _, v in window) / len(window)))
    return out


def learning_curves():
    width, height = 1400, 640
    tags = ["SuccessRate / total"] + [f"SuccessRate / {name}" for name in HARD8]
    series = []
    for run, label, slot, dash in CURVES:
        scalars = read_scalars(str(RUNS / run), tags)
        total = scalars["SuccessRate / total"]
        if not total:
            WARNINGS.append(f"figure 3: no scalars in {run}")
            continue
        steps = [s for s, _ in total]
        per_object = [dict(scalars[f"SuccessRate / {name}"]) for name in HARD8]
        hard = [(s, sum(obj[s] for obj in per_object) / len(per_object)) for s in steps
                if all(s in obj for obj in per_object)]
        series.append((label, SERIES[slot], dash, smooth(total), smooth(hard)))
    parts = [text(width / 2, 40, "单种子（seed 44）训练曲线：Level03，30 类物体", 24, "middle", "bold", "#1F2D3D"),
             text(width / 2, 66, "每个点是最近 3000 个回合的成功率（随机策略），按 5 个记录点（1.2k 步）滑动平均；"
                  "单种子曲线，前期差异可能是种子噪声", 14, "middle", color="#5A6B7F")]
    panels = ((110, "(a) 总成功率（30 类）", 3), (760, "(b) 难 8 类的平均成功率", 4))
    for x0, title, index in panels:
        frame, X, Y = axes(x0, 120, 560, 380, (0, 30), (0, 1.0), [0, 5, 10, 15, 20, 25, 30],
                           [0, 0.2, 0.4, 0.6, 0.8, 1.0], lambda v: f"{v:g}k", lambda v: f"{v:.1f}",
                           "训练步数（每个环境）", "成功率")
        parts += frame
        parts.append(text(x0, 102, title, 15, weight="bold"))
        gate = X(7.92)
        parts.append(f'<line x1="{gate:.1f}" y1="{Y(1.0):.1f}" x2="{gate:.1f}" y2="{Y(0):.1f}" stroke="{MUTED}" '
                     f'stroke-width="1.2" stroke-dasharray="4 4"/>')
        parts.append(text(gate + 6, Y(0.06), "选择监督开启（7.9k）", 11.5, color=NOTE, halo=True))
        for label, color, dash, total, hard in series:
            points = total if index == 3 else hard
            parts.append(polyline([(X(s / 1000), Y(v)) for s, v in points if s <= 30000], color, 2.2, dash))
    items = [(color, dash, label) for label, color, dash, _, _ in series]
    rows, end = legend_row(110, 588, items[:3])
    parts += rows
    rows, end2 = legend_row(110, 614, items[3:])
    parts += rows
    if max(end, end2) > width:
        WARNINGS.append("figure 3 legend exceeds the figure width")
    return width, height, "单种子训练曲线", "\n".join(parts)


# ----------------------------------------------------------------------------- output
def export_png(svg_path, png_path, width, height, scale=2):
    """Rasterize with headless Chrome/Chromium if one is installed; otherwise skip."""
    browser = next((shutil.which(name) for name in ("google-chrome", "chromium", "chromium-browser")
                    if shutil.which(name)), None)
    if browser is None:
        print("No Chrome/Chromium found: PNG skipped")
        return
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                        f"--user-data-dir={profile}", f"--force-device-scale-factor={scale}",
                        f"--window-size={width},{height}", f"--screenshot={png_path}", svg_path.as_uri()],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Wrote {png_path.name} ({scale}x)")


def main():
    for name, build in (("01_pursuit_vs_intercept", motivation), ("02_framework", framework),
                        ("03_learning_curves", learning_curves)):
        width, height, title, body = build()
        svg_path = ROOT / f"{name}.svg"
        svg_path.write_text(svg(width, height, title, body), encoding="utf-8")
        print(f"Wrote {svg_path.name} ({width}x{height})")
        if "--no-png" not in sys.argv:
            export_png(svg_path, ROOT / f"{name}.png", width, height)
    for warning in WARNINGS:
        print("layout warning:", warning, file=sys.stderr)


if __name__ == "__main__":
    main()
