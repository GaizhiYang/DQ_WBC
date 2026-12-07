#!/usr/bin/env python3
"""Render Figure 1 of the ESRA-v2 concept document: the overall technical architecture.

Standard library only. The layout is fixed by hand (no Graphviz) and follows
section 10 of the document (the method as implemented). Writes
01_overall_architecture.svg with a white background and Noto Sans CJK SC first
in the font list; when Google Chrome or Chromium is installed, it also writes a
2x PNG next to it.

    python3 doc/assets/esra_v2/render_overall_architecture.py

Text markup: x_t and x_{t+1} are subscripts, X^{priv} and tau^* superscripts.
A letter followed by U+0304 (as in "T̄") is set in a Latin font: CJK fonts do not
attach the combining macron, and an SVG overline sits at the CJK ascent, far above
the letter.
"""
from __future__ import annotations

import html
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "01_overall_architecture"
WIDTH, HEIGHT = 1400, 950
FONT = ("'Noto Sans CJK SC', 'Noto Sans SC', 'Source Han Sans SC', 'PingFang SC', "
        "'Microsoft YaHei', sans-serif")
MARK_FONT = "'DejaVu Sans', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"  # places U+0304
INK, NOTE = "#233247", "#66768A"
# (fill, stroke), as in the other figure sets under doc/assets.
PALETTE = {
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
TITLE_SIZE, BODY_SIZE, LABEL_SIZE = 14, 12.5, 11.5
LINE_HEIGHT, PAD = 18, 10
WARNINGS = []


# ----------------------------------------------------------------------------- text
MACRON = "̄"


def parse(text):
    """[(chunk, mode)]: mode "n" normal, "sub", "sup", or "bar" (one overlined letter)."""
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
        if text[i + 1:i + 2] == MACRON:
            if normal:
                parts.append((normal, "n"))
                normal = ""
            parts.append((ch, "bar"))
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
    if 0x0300 <= code <= 0x036F:  # combining accents take no advance
        return 0.0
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
        if mode == "bar":
            attrs.append(f'font-family="{html.escape(MARK_FONT)}"')
            chunk += MACRON
        attr = (" " + " ".join(attrs)) if attrs else ""
        out.append(f"<tspan{attr}>{html.escape(chunk, quote=False)}</tspan>")
    return "".join(out)


def text(x, y, content, size=BODY_SIZE, anchor="start", weight="normal", color=INK, halo=False, chip=False):
    """One line of text. halo: white outline; chip: white box behind (for labels on lines)."""
    stripped = content.lstrip(" ")
    content = " " * (len(content) - len(stripped)) + stripped  # SVG collapses ordinary spaces
    out = []
    if chip:
        width = text_width(content, size) + 8
        left = {"start": x - 4, "middle": x - width / 2, "end": x - width + 4}[anchor]
        out.append(f'<rect x="{left:.1f}" y="{y - size:.1f}" width="{width:.1f}" height="{size + 5:.1f}" '
                   f'rx="3" fill="#FFFFFF"/>')
    extra = ' paint-order="stroke" stroke="#FFFFFF" stroke-width="4" stroke-linejoin="round"' if halo else ""
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
               f'fill="{color}"{extra}>{tspans(content, size)}</text>')
    return "".join(out)


# ----------------------------------------------------------------------------- shapes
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


def check(key, content, size, available):
    width = text_width(content, size)
    if width > available:
        WARNINGS.append(f"{key}: '{content}' needs ~{width:.0f}px of {available:.0f}px")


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


# ----------------------------------------------------------------------------- figure
def figure():
    parts = [f'<rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="#FFFFFF"/>',
             text(WIDTH / 2, 40, "ESRA-v2 总体技术架构", 24, "middle", "bold", "#1F2D3D"),
             text(WIDTH / 2, 66, "一个拦截准则（最早可行的“抓取 × 时刻”）经三条路径进入学习；"
                  "部署时只保留 actor", 14, "middle", color="#5A6B7F")]

    # Regions and the information boundary.
    parts.append(region(250, 86, 1130, 404, "#FFFDF4", "#D8C27D",
                        "训练期专用：只在仿真中计算，部署时全部去掉", "#8A6D1F", "7 5"))
    parts.append(region(250, 522, 1130, 198, "#F5F9FF", "#9DBBE0",
                        "可部署 actor π_θ：训练与部署是同一个网络", "#2F5F93"))
    parts.append('<line x1="250" y1="506" x2="1380" y2="506" stroke="#C2626B" stroke-width="2" '
                 'stroke-dasharray="10 6"/>')
    parts.append(text(640, 510, "信息权限边界：T̄、特权拦截量和小车速度只进入奖励、critic 与损失，"
                      "不进入 actor 的输入", 12.5, "middle", "bold", "#A1404C", chip=True))

    # Environment column (shared by both bands).
    parts.append(box("sim", 30, 100, 190, 500, "fixed", "仿真环境", [
        "Isaac Gym 并行仿真",
        "D1 轮腿四足",
        "+ Piper-L 机械臂",
        "Level03 运动小车",
        "30 种物体，",
        "每种 30 个抓取候选",
        "",
        "完整状态",
        "x_t = (s_t, X_t, ξ_t)",
        "s_t  本体状态",
        "X_t  物体位姿",
        "ξ_t  小车平面速度与偏航率",
        "",
        ("note", "小车指令每 0.2–0.65 s 切换"),
        ("note", "小车最快约 0.6 m/s"),
        ("note", "D1 底盘最快 0.8 m/s"),
        ("note", "高层控制周期约 0.15 s")]))
    parts.append(box("lowlevel", 30, 630, 190, 88, "fixed", "低层执行", [
        "冻结的 ONNX 运动策略",
        "末端增量 → IK；夹爪驱动"]))

    # Training-only privileged computation.
    parts.append(box("reach", 275, 126, 285, 136, "learn", "具身到达时间 T̄(s, g)", [
        "后见标签：s_t 与 t+k 时刻的末端位姿",
        "y = 经过时间 ≥ 最短时间 T^*",
        "expectile 0.1 回归 → 能力的下包络",
        "T = min(8 s, ℓ(s, g) + softplus(f_ω))",
        "EMA 目标 T̄，训练到 50% 时冻结"]))
    parts.append(box("future", 275, 282, 285, 104, "fixed", "特权未来：常速度外推", [
        "按小车当前 (v_x, v_y, ω) 闭式外推",
        "X^{priv}(t+h)，h ≤ 4.5 s",
        "与 EKF 同一模型类 → 标签可从观测推断"]))
    parts.append(box("search", 605, 126, 270, 350, "fixed", "特权拦截搜索", [
        "时域 h_k = 0.3k s，k = 0…15",
        "候选 c = 1…30，共 16 × 30 次查询",
        "T_{k,c} = T̄(s_t, G^{priv}_{k,c})",
        "6D：夹爪绕接近轴转 π，取较小者",
        "m_k = max_c (h_k − T_{k,c})",
        "τ^*：m_k 首次过零（线性插值）",
        "c^*：首个可行时域上裕度最大者",
        "不过零时 τ^* = min_c T_{L,c}"]))
    parts.append(box("priv", 617, 318, 246, 146, "truth", "特权拦截量 x^{priv}_t（11 维）", [
        "τ^*  最早拦截时间",
        "c^*、h^*  拦截候选与所在时域",
        "p^*  拦截点（坐标系 A）",
        "M  剩余时间内的最大裕度",
        "小车速度、4.5 s 内是否可行"], title_size=13))

    # The three learning paths and the update.
    parts.append(box("reward", 915, 126, 245, 92, "output", "奖励通道：拦截塑形", [
        "Φ = 1 − τ^*/T_{max}（举起后为 1）",
        "F_t = γΦ(x_{t+1}) − Φ(x_t)",
        ("note", "2×2 因素一：塑形 开 / 关")]))
    parts.append(box("critic", 915, 232, 245, 100, "learn", "价值通道：特权 critic", [
        "V_φ(o_{t−3:t}, x^{priv}_t)",
        "有塑形时 V′ = V − Φ，降低方差",
        "观测编码沿用原 GFM"]))
    parts.append(box("supervision", 915, 346, 245, 130, "loss", "表示通道：特权拦截监督", [
        "L_{sel}：β 与 α 对 c^* 的交叉熵",
        "L_τ、L_p：τ̂、p̂ 回归 τ^*、p^*",
        "L_{cons}：β_t 贴近 sg(β_{t−1})",
        ("note", "（L_{cons} 不使用特权信息）"),
        ("note", "2×2 因素二：监督 开 / 关")]))
    parts.append(box("ppo", 1185, 126, 185, 350, "loss", "PPO 更新", [
        "r_t = r_{task} + F_t",
        "优势：GAE，基于 V_φ",
        "",
        "L = L_{PPO} + w_{cons} L_{cons}",
        "      + λ(t) w_{aux} L_{sup}",
        "L_{sup} = L_{sel} + L_τ + L_p",
        "",
        "λ(t)：T̄ 验证误差 ≤ 0.3 s",
        "后开启，0.5N→0.8N 退火到 0",
        "",
        "辅助梯度先单独裁剪到 0.5，",
        "再与 PPO 梯度一起裁剪到 1.0",
        ("note", "不开监督时与 PPO 完全相同")], size=12))

    # Deployable actor.
    parts.append(box("obs", 270, 560, 196, 150, "input", "可部署观测 o_{t−3:t}", [
        "物体位姿 X̂_t（视觉估计）",
        "相对 EKF X̂_{t+h}，h ≤ 0.9 s",
        "30 个候选 G_c(t)（坐标系 A）",
        "末端位姿、关节、控制器量",
        "点云特征；最近 4 帧"]))
    parts.append('<rect x="486" y="550" width="676" height="164" rx="10" fill="#F4FBF6" '
                 'stroke="#438B64" stroke-width="1.3" stroke-dasharray="5 4"/>')
    parts.append(text(498, 569, "ESRA 选择器（只在最新一帧上计算）", 13, weight="bold", color="#2F6B4B"))
    parts.append(box("tokens", 496, 580, 154, 126, "fixed", "① 候选推到未来", [
        "G_{h,c} = X̂(t+h)",
        "      X̂(t)^{−1} G_c(t)",
        "h ∈ {0, 0.3, 0.6, 0.9} s",
        "4 × 30 = 120 个 token"], title_size=13.5, size=12))
    parts.append(box("features", 664, 580, 154, 126, "fixed", "② 相对身体的特征", [
        "末端系中的相对位姿",
        "R_E^T(p − p_E)，R_E^T R",
        "所需速度",
        "(p − p_E) / max(h, ε)"], title_size=13.5, size=12))
    parts.append(box("attention", 832, 580, 154, 126, "learn", "③ 带身体的注意力", [
        "query：身体状态 + 物体",
        "加性打分 s_{h,c}",
        "α = softmax(s / T_{att})",
        "β(c) = Σ_h α_{h,c}"], title_size=13.5, size=12))
    parts.append(box("readout", 1000, 580, 154, 126, "learn", "④ 非线性读出", [
        "z = MLP_o(Σ α MLP_v(k))",
        "z ∈ ℝ^{32}",
        "辅助头 τ̂、p̂",
        ("note", "只用于训练损失")], title_size=13.5, size=12))
    parts.append(box("policy", 1185, 580, 185, 126, "learn", "⑤ 策略 MLP", [
        "μ_θ(ψ(o_{t−3:t}), z)",
        "a_t：底盘速度指令、",
        "末端位姿增量、夹爪"], title_size=13.5))

    # Deployment.
    parts.append(box("deploy", 250, 772, 1130, 86, "input", "部署（真机）：只保留上面这条 actor 链", [
        "相机 + 6D 位姿估计 → 相对 EKF（0.3 / 0.6 / 0.9 s）+ 30 个候选 + 本体感知 → 同一个 π_θ → "
        "低层执行 → D1 + Piper-L",
        "沿用训练时的状态标准化统计量（几何通道不截断）；不需要 T̄、特权拦截搜索与 x^{priv}、critic、"
        "小车速度、里程计、世界坐标"], title_size=14))

    # Arrows: privileged data, the three paths, the actor chain and the action loop.
    parts += [
        arrow([(220, 190), (275, 190)], "priv", "后见缓冲", (247.5, 182), chip=True),
        arrow([(220, 334), (275, 334)], "priv", "X_t, ξ_t", (247.5, 326), chip=True),
        arrow([(220, 452), (605, 452)], "priv", "s_t（查询 T̄）", (412, 444)),
        arrow([(560, 194), (605, 194)], "priv", "T̄", (582.5, 186)),
        arrow([(560, 334), (605, 334)], "priv", "X^{priv}", (582.5, 326)),
        arrow([(875, 172), (915, 172)], "priv", "τ^*", (895, 164)),
        arrow([(875, 282), (915, 282)], "priv", "x^{priv}", (895, 274)),
        arrow([(875, 410), (915, 410)], "priv", "标签", (895, 402)),
        arrow([(1160, 172), (1185, 172)], "reward"),
        arrow([(1160, 282), (1185, 282)], "value"),
        arrow([(1160, 410), (1185, 410)], "train"),
        arrow([(1277.5, 476), (1277.5, 580)], "train", "更新 θ", (1286, 552), "start"),
        arrow([(1077, 580), (1077, 476)], "train", "α、β、τ̂、p̂（训练时）", (1086, 540), "start"),
        arrow([(220, 592), (270, 592)], "deploy", "o_t", (245, 584), chip=True),
        arrow([(466, 643), (496, 643)], "deploy"),
        arrow([(650, 643), (664, 643)], "deploy"),
        arrow([(818, 643), (832, 643)], "deploy"),
        arrow([(986, 643), (1000, 643)], "deploy"),
        arrow([(1154, 643), (1185, 643)], "deploy", "z", (1169.5, 635)),
        arrow([(1277.5, 706), (1277.5, 745), (125, 745), (125, 718)], "action",
              "a_t：底盘速度指令、末端位姿增量、夹爪开合", (700, 740)),
        arrow([(125, 630), (125, 600)], "action", "关节力矩", (133, 620), "start"),
    ]

    # Legend.
    x = 40
    for kind, label in (("input", "可部署的观测与模块"), ("learn", "学习的网络"),
                        ("fixed", "几何计算与固定模块"), ("truth", "只在训练中使用的特权量"),
                        ("output", "奖励"), ("loss", "损失与参数更新")):
        fill, stroke = PALETTE[kind]
        parts.append(f'<rect x="{x}" y="882" width="24" height="15" rx="3" fill="{fill}" stroke="{stroke}" '
                     f'stroke-width="1.3"/>')
        parts.append(text(x + 32, 894, label, 12))
        x += 44 + text_width(label, 12)
    x = 40
    for kind, label in (("deploy", "可部署数据流"), ("priv", "特权数据流（只在训练中）"),
                        ("reward", "塑形奖励"), ("value", "价值与优势"),
                        ("train", "损失、梯度与参数更新（只在训练中）"), ("action", "动作与执行")):
        parts.append(arrow([(x, 920), (x + 34, 920)], kind))
        parts.append(text(x + 42, 924, label, 12))
        x += 58 + text_width(label, 12)
    if x > WIDTH:
        WARNINGS.append("legend rows exceed the figure width")

    body = "\n".join(parts)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
            f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="{html.escape(FONT)}">\n'
            f"<title>ESRA-v2 总体技术架构</title>\n<defs>\n{markers()}\n</defs>\n{body}\n</svg>\n")


def export_png(svg_path, png_path, scale=2):
    """Rasterize with headless Chrome/Chromium if one is installed; otherwise skip."""
    browser = next((shutil.which(name) for name in ("google-chrome", "chromium", "chromium-browser")
                    if shutil.which(name)), None)
    if browser is None:
        print("No Chrome/Chromium found: PNG skipped")
        return
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                        f"--user-data-dir={profile}", f"--force-device-scale-factor={scale}",
                        f"--window-size={WIDTH},{HEIGHT}", f"--screenshot={png_path}", svg_path.as_uri()],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Wrote {png_path.name} ({scale}x)")


def main():
    svg_path = ROOT / f"{NAME}.svg"
    svg_path.write_text(figure(), encoding="utf-8")
    print(f"Wrote {svg_path.name} ({WIDTH}x{HEIGHT})")
    for warning in WARNINGS:
        print("layout warning:", warning, file=sys.stderr)
    if "--no-png" not in sys.argv:
        export_png(svg_path, ROOT / f"{NAME}.png")


if __name__ == "__main__":
    main()
