# Wide V2 回放与复核

[报告](../../Level02_WideV2_对照与模块诊断_20261220.md)使用仓库 `891cefe` 对应训练代码及本目录分析脚本。13 组新回放共 20,280 个计分回合，另复用[旧库 Wide 15k 同初态数据](../wide15_20261219/w15.csv.gz)。所有训练数据和权重都只读。

## 直接看数据

- `train_curves.csv` 是两条 TensorBoard 曲线。`train_objects.csv` 包含 15k 前 5、10、20 个采样点的对比，以及旧库对比。`object_comparison.csv` 合并各物体各条件的成功数和抬起数。`diff15` 是训练百分点差，`*_wins` 是每件 60 次里抓稳的次数，`*_wide_minus` 是完整 Wide 比该行对应条件多成功的次数。
- `summary.csv` 中的 `first_only` 只在 Wide 成功，`second_only` 只在对照成功。`diff_pp`、`low95`、`high95` 用百分点，`paired_p` 为不一致配对的双侧精确二项检验，未做多重比较校正。`groups.csv` 中 `hard6` 沿用此前的六件难物体，`seven` 按本次训练提升超过 20 个百分点筛选。各分组可重叠。
- `*.csv.gz` 每行对应一个环境的第一个回合。`init_hash` 核对初态。`pre_*` 在触发首次近距闭爪的高层控制步执行前读取，距离用 cm，角度用度。`closure_s` 是该步执行结束的时刻。`jaw3` 为该步算起第 3 步结束的手指开度，单位 mm。`dp`、`dr`、`gap` 为修正长度（mm）、修正角度（度）、接近退距（mm）。`lower` 中 `gap` 包含额外偏移。`h` 为选中的预测时间（秒），`ix` 为从 0 开始的物体抓姿编号。
- `diagnostics.csv` 包括组内结果计数和几何量中位数。`wide_ranges.csv` 只统计进入闭爪后模式之前的决策。`motion.csv` 和 `drill.csv` 是 20 ms 轨迹的摘要。两盒使用物体坐标系的 X 长轴，白糖盒短轴为 Z，立顿茶盒短轴为 Y。`angle` 是长轴在世界 XY 平面内的方位角乘以带速符号后折回到 [−90°, 90°)。`short_axis_error` 采用夹爪 Y 轴与短轴之间的锐角，忽略轴的正负。诊断用的 30° 分界只用于本报告。
- `current` 和 `fixed03` 限制闭爪前可执行的时刻，预测输入仍保留。`fixed03` 保留该步原策略选中的空间编号，预测无效时沿用当前。`lower` 在末端到物体距离小于 20 cm 且未进入闭爪后控制时，将目标沿臂座 Z 轴下移 2 cm。`pause` 将每次进入闭爪后控制的头两步正 Z 指令截为 0。二者均保留其他控制量。

## 复现

从仓库根目录执行。已有的压缩数据足以运行最后两行。要重新采集原始轨迹，先准备已有的三个检查点及旧库日志。为适应本机显存，沿用 [sweep.py](../shapes26_hard_20261219/sweep.py) 的 PhysX 缓冲设置，每组单独启动。重算会覆盖本目录的同名分析结果。

~~~bash
conda activate dqwbc
d=doc/assets/wide_v2_20261220
scratch=$(mktemp -d)
python "$d/train_stats.py"
cases=(aligned wide aligned30 nearest current fixed03 no_pos no_rot no_pose no_lock zero_gap lower pause)
bash "$d/replay.sh" "$scratch" "${cases[@]}"
p=/home/hehui/miniconda3/envs/isaac/bin/python
for key in "${cases[@]}"; do "$p" "$d/reduce.py" "$scratch/$key" || break; done
"$p" "$d/drill.py" "$scratch"
"$p" "$d/motion.py" "$scratch"
"$p" "$d/summarize.py"
"$p" "$d/plots.py"
~~~

`reduce.py` 逐组核对 V2 候选文件摘要和实际加载的 30 个候选，检查环境顺序、时间戳、异常终止和动作干预。为保证配对，各组只取每个并行环境第一次终止前的记录。原始轨迹由脚本写到临时目录。
