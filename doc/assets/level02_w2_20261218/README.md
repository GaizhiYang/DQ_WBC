# Level02 · ITG-W2 证据与复算

[回到结论](../../Level02_W2_训练复核与末端轨迹_20261218.md)　[打开全部 1,800 对轨迹](trajectory-viewer.html)　[评估逐对数据](eval/pairs.csv)　[日志口径](logs/README.md)　[合爪口径](near/README.md)

## 1　数据从哪里来

训练目录在 `DQ_high-level/DQ_teacher/d1-piper-pick-shapes-ekf/`。G 指 `gfm_ekf_level02_shapes45_s44_new`，I 指 `esra_itg_w2_level02_shapes45_s44_1`。分析读取本地 TensorBoard、解析后的 YAML 和 teacher_run.json。训练日志没有逐帧末端路径，本文轨迹来自同一仿真版本中冻结模型的新回放。共 12 批、14,760 个回合。

| 设置 | 模型 | 评估种子 | 每组 | 用途 |
|---|---|---:|---:|---|
| natural | 双方 30k | 31001 | 1,800 | 主分析，每件 40 次 |
| natural | 双方 25k | 31002 | 900 | 训练异常附近的敏感性检查 |
| slow / fast | 双方 30k | 31003 | 每个速度 540 | 分别固定 0.30 和 0.50 m/s |
| early / near | 双方 30k | 31001 | 每个时段 1,800 | 短暂替换预测后继续自由行动 |

[评估脚本](replay.sh)在临时目录取出 `ed992c5` 的 Python 源码，读取仓库内相同资产。使用[冻结评估器](../../../DQ_high-level/eval_level03_multi.py)与[逐帧记录器](../itg_approach_20261218/trace.py)。D1 + Piper-L、45 件训练物体、位置真值及 EKF、无图像感知，动作取策略均值。带宽 0.30 m，侧桌宽 0.05 m，间隔 0.05 m，低于带面 0.05 m。统一执行底盘碰侧桌终止。训练文件未保存源码哈希，训练时的碰撞分支不能仅凭 YAML 复原。评估统一缩小两个 PhysX 缓冲参数以适应显存，未改动作和接触阈值。

[起点核验](eval/checks.csv)按 env_id 对齐后，逐批比较两组初始末端、物体、底盘、关节、带速、物体名称和时钟。固定快带与慢带之间的初始 Y 相差约 1 mm，来自复位时已走的 5 ms，比较走了多远时各减自己的起点。主评估两组正式回合都没有求解失败。[25 个警告](near/solver_audit.csv)全发生在对应回合结束后，剔除这些整对仍多成功 280/1,775。25k 的 GFM 有一次回合内求解失败，按失败计。各批 95% 区间均按 45 件物体有放回重采样 10,000 次，同物体下所有条件一起抽。它反映物体组成变化，不包含不同训练种子的波动。

## 2　怎样读轨迹

- [案例](eval/examples.csv)按双方稳抓、仅一边稳抓、双方失败，再按 ±Y 分组。只用双方都有近场数据的回合，各取离组中位数最近的一对。特征包括带速绝对值、双方横向补偿、1.46 秒落后量、首次进入 20 cm 的时刻和沿带速度误差、合爪前候选误差。各项除以组内四分位距，再求绝对差之和。全部起点都可在回放中查到。
- 原始位置在 `eval/*.paths.npz`，字段 `t` 为实测秒数，`xyz` 依次为末端 XYZ、物体原点 XYZ、底盘 XYZ，世界坐标，单位米。形状为时刻 × 起点 × 9，回合结束后填空。回放将 ±Y 映射成统一向右，位置以物体初始位置为零。高层步长 0.14 或 0.16 秒，画面按时间插值，近场分析使用 50 Hz 物理记录。俯视图中对象原点在接触前高度重合，接触后两边分别记录。总体曲线按时刻取中位数，不能当作一条真实路径。
- [配对指标](eval/paired_metrics.csv)只用两边均有效的回合。`qs4_10` 每步用夹爪指向物体的水平连线求单位法向量，物体和手速度在该方向的投影分别记作 u、z。计算 $q=\sum\Delta t\,u z / \sum\Delta t\,u^2$。忽略 $|u|<0.10$ m/s 的步，至少三步。0 表示横向补偿近零，1 表示平均补偿全部横向分量。`q_pick` 固定起步时距手最近的同一候选，比较 4–10 步内双方相对第 4 步视线的横移比例。该口径与旧报告一致。两个指标的参考方向不同，数字不能混用。
- `lag10` 取第 10 步的 `sign(带速) × (物体Y − 末端Y)`。`turn` 是第 4、10 步间水平视线方向的绝对变化角。`aim10` 是将第 8–10 步手的平均速度沿直线延长到物体当前 X，交点比物体当前 Y 多出的距离除以带速。仅限剩余 X 大于 20 cm 且沿 X 速度高于 0.15 m/s。它是瞬时指向，不代表策略内部预测时长。
- [近场](near/paired.csv)以首次进入物心 20 cm 内及首次近场合爪为时间锚点。`hires_vy` 为首次进 20 cm 前 120 ms 内沿带相对位移绝对值除以时间。合爪用 20 cm 内开度动作跨过零到负的首次指令。候选误差取前一帧到三十个当前候选位置的最小三维距离。更详见[力与稳持检查](near/README.md)。
- [预测替换](eval/mask_comparison.csv)仅将 0.3、0.6、0.9 秒三组预测都写成当下位姿。有效标志保留，EKF 正常更新，历史缓存自然滚动。每次改 6 帧有效输入，每组 10,800 帧，干预开始前状态、动作、时钟完全一致。这项测试包含输入分布变化，测的是执行时对预测输入的依赖。
- [时间检验](eval/timing_eval.csv)使用 W2 的冻结 T。第 4、8、12、16、20 步只取既未进物心 20 cm、也未进任一候选 10 cm 的远场状态。`y05` 为到首次距任一候选 5 cm 的剩余实测秒数，`step=0` 为五个时刻合并。误差只统计实际到达者，`n/eligible` 披露覆盖。`raw_mae` 是绝对误差均值。ITG 为 τ*，T0 为当前候选最短时间，ONE 用 T0 取最近预测格，FIX 固定 0.9 秒，d 用当前候选距离除以 0.5 m/s。`scaled_mae` 为每种方法在自然带速上拟合一个正比例系数，再用于固定带速。时间准确度和奖励带来的学习收益分开判断。

## 3　复算

在仓库根目录使用已有的 dqwbc 环境和 Isaac Gym。重跑前先保留这次结果，分析脚本会刷新本目录表格。只想看轨迹，直接打开上面的回放即可。

```bash
D=doc/assets/level02_w2_20261218
OUT="$(mktemp -d)"
python "$D/logs/analyze.py"
python "$D/logs/plot.py"
bash "$D/replay.sh" "$OUT"
python "$D/study.py" "$OUT"
python "$D/probes.py" "$OUT"
python "$D/near/near.py" "$OUT"
python "$D/near/near.py" "$OUT" "$D/near/check25" 25000
for v in slow fast; do python "$D/near/near.py" "$OUT" "$D/near/$v" 30000 "$v"; done
python "$D/near/speed.py" "$OUT"
python "$D/paths.py"
python "$D/figures.py"
```

## 4　后续训练命令

[run.sh](run.sh)默认只预览。用现有解析器对 7 组 × 3 个种子检查了物体数、带速任务、预算、未来预测、势函数、权重、ESRA 和 Critic 开关，运行 `python doc/assets/level02_w2_20261218/check.py` 可复查。下面每行各启动一个新实验，本次没有运行这些训练。

```bash
D=doc/assets/level02_w2_20261218
bash "$D/run.sh" B   44 --train
bash "$D/run.sh" NOW 44 --train
bash "$D/run.sh" W1  44 --train
bash "$D/run.sh" DIST 44 --train
```

同脚本还支持 `G`、`E`、`W2`，分别为 GFM、仅 ESRA、完整 W2。将 44 换成 45 或 46 即可。固定 `OBJECTS=shapes`，45 件不变。`DIST` 使用仓库现有 `current_distance`，最近候选距离除以 0.8 m/s，和时间检验里的 0.5 m/s 不同。若 DIST 较弱，应补尺度匹配的距离组以及一次前瞻。两个扩展对照可参考[现有可选补丁](../itg_approach_20261218/reward_controls.patch)，未应用。新模型评估使用预先留出的一批同起点，别用这次的分析批再挑最优模型。

