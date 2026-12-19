# Shapes26 消融的复现和核对

[中文报告](../../Level02_Shapes26_四组消融与抓取复核_20261219.md) · [原训练目录](../../../DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf)

## 数据

- 代码版本 `ddcc997`。N 关闭额外塑形，D 当前距离，T 当前可达时间，I 动态拦截时间。`repeat_` 前缀表示把有效的未来位姿输入换成当前位姿，保留有效位。`T30000` 等文件名中的数字是编号权重。
- [input_hashes.csv](input_hashes.csv) 记录输入摘要。[config_diff.csv](config_diff.csv) 列出保存配置差异。[curves.csv](curves.csv) 保存 429 个普通训练点及 26 件物体成功率，表内成功率为百分数。[reach.csv](reach.csv) 是每 1,920 步单独写入的到达模型验证值。每个模型用各自采集的轨迹。
- [windows.csv](windows.csv)、[deltas.csv](deltas.csv)、[objects.csv](objects.csv)、[milestones.csv](milestones.csv) 分别给窗口均值、相同预算下的差值、各物体最近 10 点、连续 3 点达标的首点。训练日志每 240 步一条。`total` 按 2,600 回合窗口内实际物体频数加权，`macro` 先算每件再对 26 件等权。没有把 10 个点当 10 个训练种子。
- [training_output.csv](training_output.csv) 用每个区间 `round(pick_up均值 × 240 × 8192 / 50)` 反推累计成功数。每个 240 步区间的取整残差小于 0.002。TSIL、HITS 都关闭，一次成功只记一次。见 [奖励事件](../../../DQ_high-level/envs/reward_vec_task.py#L37)、[加权与取均值](../../../DQ_high-level/envs/b1z1_base.py#L1764)、[记录器](../../../third_party/skrl/skrl/agents/torch/base.py#L329)。
- [eval](eval) 内的 `*.csv.gz` 为逐回合评估表，按环境编号排好。`*_check.npz` 保留步时间、结束步、种子、日志异常记录，`*_signals.npz` 为 T、I 在 30k 时的全体轨迹信号，时间在第一个维度，第二个维度是环境编号。只看 `1..ends[id]`，0 是重置状态。`d` 为末端到物体原点距离，`dz` 为抬升，`width` 为两指关节位置差，长度单位为米。`cmd` 是夹爪指令。`*_cross.npz` 为 25k 插值诊断。
- [phases.csv](phases.csv) 同时按模型、物体或组列出阶段计数及中位数。`six` 是 30k 出现张开抬升的六种物体，`rest` 是另 20 种，`open10` 是本策略出现该行为的回合。组别重叠。`geom10` 忽略夹爪指令，仍要求连续 10 步达到几何标准且不能在硬失败帧计入。`first_high_near_s` 是首个几何达标帧，`first_lift_s` 额外要求指令小于零。`closure_s` 是在 20 cm 内从开到关的指令边沿，不能当作实际接触时间。
- [pairs.csv](pairs.csv) 用 A 减 B。时间只在双方都成功的场景中比较，`paired_delta_*` 是先相减后取中位数。95% 区间在每种物体内对匹配起点有放回抽样，物体配额不变，10,000 次，随机种子 12019。N、D 相对 T 的回放步数不相等，只用于参考。[deadlines.csv](deadlines.csv) 保留失败场景作分母。[geometry.csv](geometry.csv) 与 [relations.csv](relations.csv) 使用物体系前 30 个候选的 435 个两两距离。[crossings.csv](crossings.csv) 在第 4 至 36 步、首次抬高前且存在过零区间的状态中，比较先按时刻选最优候选再插值与每个候选分别插值再取最早的差异。采样点相关，不作为独立重复实验。

## 复现命令

从仓库根目录运行。只重算统计图时直接使用附带的评估数据，不需要 GPU。

```bash
p=/home/hehui/miniconda3/envs/dqwbc/bin/python
b=doc/assets/level02_shapes26_20261219
"$p" -B "$b/logs.py"
"$p" -B "$b/summary.py"
"$p" -B "$b/plot.py"
"$p" -B "$b/check.py"
```

重跑仿真需要 Isaac Gym、CUDA 和本仓库的低层权重。使用新临时目录，避免覆盖原始文件。`extract.py` 会刷新本目录下的导出数据。GPU 物理接触可能造成少量回合差异。

```bash
work=$(mktemp -d /tmp/level26_XXXXXX)
PYTHON_BIN="$p" bash "$b/replay.sh" "$work"
PYTHON_BIN="$p" bash "$b/more.sh" "$work"
"$p" -B "$b/extract.py" "$work"
"$p" -B "$b/summary.py"
"$p" -B "$b/plot.py"
```

## 实现位置和评估核验

- [势函数和奖励](../../../DQ_high-level/utils/margin_task.py#L569)、[三种时间量](../../../DQ_high-level/utils/margin_task.py#L337)、[Critic 特权行](../../../DQ_high-level/utils/margin_task.py#L468)、[最早过零](../../../DQ_high-level/modules/reachability.py#L779)、[模型验证](../../../DQ_high-level/modules/reachability.py#L717)。
- [夹爪指令](../../../DQ_high-level/envs/d1_piper_pickmulti.py#L401)、[手指范围](../../../DQ_high-level/utils/d1_piper_robot.py#L127)、[成功条件](../../../DQ_high-level/utils/pick_success.py#L76)、[终止优先级](../../../DQ_high-level/envs/b1z1_pickmulti.py#L1313)、[高度纪录](../../../DQ_high-level/envs/b1z1_pickmulti.py#L1095)、[lifting 奖励](../../../DQ_high-level/envs/reward_vec_task.py#L27)。电钻使用 [Level02 覆盖的静置高度](../../../DQ_high-level/utils/conveyor.py#L19)。`extract.py` 按实际轨迹逐帧重建首次抬起和最终成功，与官方评估器逐回合核对。封顶对比只重算相同轨迹的奖励，未重训策略。
- [官方评估器](../../../DQ_high-level/eval_level03_multi.py#L504) 使用确定性动作，冻结归一化器，一波完成所有场景。25k 用种子 32002、每件 40 次。其余用种子 32001、每件 60 次。自然运动 8,320 回合，替换预测再跑 3,120 回合。配对检查包括初始状态摘要与共享时间前缀。结果只统计每个环境的第一回合。`paired.py` 在 3060 Ti 上缩小 PhysX 预分配缓冲，倍率 4，最大接触对 524288。未见缓冲溢出。[checks.csv](checks.csv) 中 PhysX 告警均发生在相应编号已完成计分后，计分回合的 `physics_failed` 为 0。评估器忽略仅供训练的 [esra_schedule](../../../DQ_high-level/utils/esra_ppo.py#L83)，该状态只保存辅助监督门控，四组监督都关。无新增 PPO 训练、无真机动作。

