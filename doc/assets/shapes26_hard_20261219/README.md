# Shapes26 难物体复核

[主报告](../../Level02_Shapes26_难物体失败原因与下一步_20261219.md) · [前一轮原始对照和训练配置](../level02_shapes26_20261219/README.md)

## 实验

代码 `ddcc997`，训练种子 44，固定当前时间组 30k 权重。仅仿真诊断。没有重训、修改任务、写入权重或控制真机。

- 复用前一轮 T30000、T25000、N20000、D15000 的自然运动轨迹。T 为当前到达时间，N 关闭额外塑形，D 用距离。T30000 和 N20000 按环境编号与初始状态哈希配对。训练步数不同，仅用于检查同起点动作与成败的关系。
- 这次运行共 9,336 个完整计分回合。`random` 是原 1,560 个 T30000 起点的 50 Hz 重放，所有成败标签一致，不能当成新增独立样本。`front`、`left`、`right`、`offset` 为 5,184 个受控回合。每批 9 件 × 12 个绕世界 Z 的转角 × 3 个带面高度（32/45/58 cm）× 4 个带速（±0.3、±0.5 m/s）。前三批机器人初始航向依次为 0°、12°、−12°，物体角以 −180° 开始每隔 30°。第四批航向 0°、物体角增加 15°。每批评估种子 33101，几何以外的随机因素沿用原评估器。`across` 与 `along` 为 2,592 个干预回合，初始状态逐回合与 `offset` 对齐。
- 取第 0 帧物体局部 X 轴在世界平面上的投影 `e`，按 `belt_vy × e_x × e_y` 正负分 A、B，轴对齐单列 `axis`。每件 A、B 各 216 个，轴对齐 144 个。按同批次、同物体、相同带速、台高、机器人朝向，A 的设定角度加 90° 后匹配 B。图中摆角按 `sign(vy) × atan2(e_y,e_x)` 折到 0–180°。横向分组是这次诊断用的测量方法，未改策略观测。手爪闭合轴取 [Piper 模型](../../../DQ_high-level/data/asset/d1_piper_l/d1_piper_l.xml#L209) 中末端局部 Y 轴，比较方向忽略正负。
- 闭爪为[仓库评估器](../../../DQ_high-level/eval_level03_multi.py#L615)定义的第一次末端与物体原点相距小于 20 cm、夹爪指令由非负变负的动作。记动作结束为 k，`pre` 为 k−1，`early` 为 k−3，`post` 为 k+2，不够两步留空。`near` 为首次进入 20 cm。`touch` 为从进入近距到 k−1 之间首次有指部净受力超过 1 N 的低层采样，不区分带面与物体。倾斜是初始向上方向相对世界竖直的变化，绕竖直轴的纯转动不会被计入。角度、距离的中位数只用有记录的回合。正式成功率分母含所有失败。
- 腕部干预在模拟器求解第六关节目标时使用第 5 次求解前的物体真值参考轴。尝试把闭合方向横跨参考轴或沿着它，后者用水平正交参考轴近似，投影到末端平面后选距离上次目标最近的可行等价角。接近闭合后锁定该目标。保留原位置限制和速度约束，其他关节和策略闭环仍会响应新状态。两组都发生了严重分布变化，不能解释成纯角度效应。
- 评估使用与上一轮一致的 PhysX 缓冲参数。只有 `offset` 电钻环境 128 在计分中有一次 `physics_failed`，已算失败。其余记录到的物理异常发生在环境已完成计分后。`along` 首次运行中途退出，完整重跑的结果已纳入，未拼接数据。

## 可复核文件

[episodes](episodes) 存的是每回合事件摘要，原始高频张量可用下方命令重建。[phases.csv](phases.csv) 为总表，[by_angle.csv](by_angle.csv) 与 [by_outcome.csv](by_outcome.csv) 按方向及成败拆分，[grid.csv](grid.csv) 看带速、台高、方向和角度，[rotate90.csv](rotate90.csv) 是配对结果，[wrist.csv](wrist.csv) 里的 a 为未干预，b 为干预，[splits.csv](splits.csv) 记录探索性阈值分组，[discordant.csv](discordant.csv) 只看 T30 和 N20 一成一败并且双方都有闭爪记录的场景。几何来自本地 VHACD 凸包缓存、静置姿态、实际指爪 STL 和前 30 个候选。整物投影宽度只适合筛查，不等同于局部可抓宽度。

从仓库根目录重算已有统计和图片，不需要 GPU。

```bash
p=/home/hehui/miniconda3/envs/dqwbc/bin/python
b=doc/assets/shapes26_hard_20261219
"$p" -B "$b/stats.py"
"$p" -B "$b/plot.py"
"$p" -B "$b/check.py"
```

如需复现仿真，使用本机 Isaac Gym、带 CUDA 的 dqwbc 环境和新临时目录。重跑可能因接触求解产生少量浮动。以下命令更新本目录的导出数据。`audit_hulls.py` 使用本机 Isaac Gym 的缓存布局。

```bash
work=$(mktemp -d /tmp/shapes26_hard_XXXXXX)
PYTHON_BIN="$p" bash "$b/run.sh" "$work"
for mode in across along; do
  PYTHON_BIN="$p" bash "$b/run.sh" "$work" "$mode" 0 15 33101
done
"$p" -B "$b/extract.py" "$work"/{random,front,left,right,offset,across,along}
"$p" -B "$b/audit_hulls.py" > "$work/hulls.csv"
```

前一轮的四份摘要已随本目录保存。如需从头重建，使用[前一轮的脚本](../level02_shapes26_20261219/README.md)生成 T30000、T25000、N20000、D15000，再把这四个输出目录传给 `extract.py`。
