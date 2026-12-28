## Level01 移动桌面抓取基线（D1 + Piper-L）

每回合随机选择世界坐标系的 +Y 或 −Y 方向，桌面速度从 **0.30～0.50 m/s** 均匀采样。整回合匀速直线运动，桌面不旋转。物体与桌面同速起步，之后物体运动由物理接触决定。速度配置见 [env.level01Motion](DQ_high-level/data/cfg/DQ_teacher_d1_piper.yaml)。

Level01 桌面为 20 × 20 cm，桌高 50～60 cm。物体初始偏航角相对静置姿态绕世界 Z 轴在 **−180° 到 +180°** 之间均匀采样。机器人初始距桌面中心 2 m。双指相向受力各超过 0.5 N，且物体最低点高出桌面至少 2 cm，连续满足 1.5 秒即成功。

默认使用 V4 候选库、45 件物体、单头 Wide、五维执行反馈和关节贴限惩罚 −0.1。关闭调速。Level01 没有传送带侧桌，不启用侧桌轮碰惩罚，底盘撞桌仍会终止回合。

ESRA、Wide 和各消融组共用[机械臂动作限幅](DQ_high-level/data/cfg/DQ_teacher_d1_piper.yaml)。每个高层步的平移每轴最多 **2 cm**，旋转向量每个分量最多 **0.06 rad**。评估旧模型时沿用该模型训练时保存的限幅。

TensorBoard 的 `Action saturation` 按动作绝对值达到对应上限的 99.99% 统计，包含恰好打满的指令。`ee_position_any` 和 `ee_rotation_any` 分别统计平移和旋转至少一轴打满的比例，同一组三轴同时打满也只计一次。

### Level01 对比与消融训练命令

在仓库根目录执行 `conda activate dqwbc`，每条命令独立训练到 30,000 步。所有组统一使用 V4、45 件物体、seed 44、±180° 初始偏航和 1.5 秒夹稳判据，均关闭调速。每组单独保存。

**优先跑这 5 组**，分别看完整效果、ESRA 基线、候选选择、局部修正和执行反馈。

```bash
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh wide         # 完整单头 Wide
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh esra         # ESRA 直接输出连续动作
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh nearest      # 选最近抓姿，仍学习选时
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh no_pose      # 同时关闭位置和旋转修正，保留退距
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh no_feedback  # 去掉全部五维执行反馈
```

ESRA 沿用 `aligned_t`，观测归一化统计的更新时机、训练奖励、预测时刻和 Wide 一致。单头 Wide 的修正在闭爪后继续生效，所以 `no_pose`、`no_pos`、`no_rot` 均影响整个动作过程。

**分项消融**，各组都从完整 Wide 单独改一项。

```bash
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh no_pos        # 关闭位置修正
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh no_rot        # 关闭旋转修正
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh current       # 只选当前时刻的候选，保留 EKF 预测观测
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh no_lock       # 全程允许重新选择抓姿
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh rot_feedback  # 仅保留三维旋转误差反馈
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh j5_feedback   # 仅保留两维 J5 限位反馈
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh no_margin     # 去掉 current_time 势函数奖励
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh no_limit      # 去掉关节贴限惩罚
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh dual          # 换回双头，近距闭爪后直接输出动作
```

**评估**时在 `eval` 后写组名，省略组名默认评估 `wide`。下面评估第 30,000 步的检查点，每件物体 100 回合。前面的 `SEED` 选择训练目录，末尾的 `--seed` 设置评估随机种子。

```bash
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh eval wide --seed 44
OBJECTS=shapes SEED=44 bash DQ_high-level/level01.sh eval esra --seed 44
```

在 `episodes.csv` 中，`table_vy_mps` 为带方向的桌面速度指令，`grip_best_s` 为双指夹持且物体离桌达标的最长连续时间。

## Level03 移动桌面抓取实验（D1 + Piper-L）

[Level03 入口](DQ_high-level/level03.sh)默认使用 V4、45 种物体、seed 44，训练到第 30,000 步。**双指沿夹持轴的相向力各超过 0.5 N、物体最低点离桌至少 2 cm，两项连续满足 1.5 秒即成功。** 任一项中断就重新计时。旧模型评估沿用各自保存的成功判据。

保留标准 Level03 的运动和重置。桌面从静止起步，在平面内变速、转向，单轴速度上限 0.45 m/s，偏航角速度上限 0.4 rad/s。桌面初始偏航 ±180°，物体相对自身初始姿态额外随机偏航 ±15°。机械臂每步每轴限幅 2 cm、0.06 rad，关节目标限速 1 rad/s，关闭独立调速。

在仓库根目录执行 `conda activate dqwbc`。以下训练命令每次选一条，日志名称带 `stable_grip_level03`。

**主实验、对比与核心消融**

```bash
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh wide         # 完整单头 Wide
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh esra         # ESRA 对比
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh nearest      # 改选最近抓姿，保留选时
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh no_pose      # 关闭位置和旋转修正，保留退距
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh no_feedback  # 去掉全部五维执行反馈
```

**分项消融**

```bash
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh no_pos        # 关闭位置修正
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh no_rot        # 关闭旋转修正
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh current       # 只选当前时刻，保留 EKF 预测观测
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh no_lock       # 关闭抓姿锁定
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh rot_feedback  # 仅保留旋转误差反馈
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh j5_feedback   # 仅保留关节 5 限位反馈
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh no_margin     # 去掉 current_time 势函数奖励
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh no_limit      # 去掉关节贴限惩罚，保留关节限速
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh dual          # 换回双头
```

**评估第 30,000 步的模型**，每种物体 100 回合。评估其他组时替换 `eval` 后的组名。

```bash
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh eval wide --seed 44
OBJECTS=shapes SEED=44 bash DQ_high-level/level03.sh eval esra --seed 44
```

## Level02 传送带抓取实验（D1 + Piper-L）

在仓库根目录执行 `conda activate dqwbc`。训练默认启用 W&B，如需关闭，在命令末尾加 `--no-wandb`。

### Level02 主实验与对比

新训练重置时，底盘从正对传送带的 +X 方向朝物体运动方向随机偏转 15°～30°。物体沿 +Y 运动时左转，沿 −Y 运动时右转。角度范围由 `level02Conveyor.robotYawTowardMotionDeg` 设置。旧 Level02 检查点未保存此项时，评估和续训沿用原来的 ±15° 随机朝向。

默认使用 [shapes28 物体名单](DQ_high-level/data/cfg/DQ_teacher_d1_piper_shapes28.yaml)，按列出的顺序从 45 种物体的 V4 库中加载这 28 种。日志保存在 `DQ_high-level/DQ_teacher/d1-piper-pick-shapes28-ekf/`。复现、续训或评估旧的 45 物体实验时显式传 `OBJECTS=shapes`。

所有 `level02.sh v4` 组默认使用 V4、28 件物体、seed 44、1.5 秒夹稳判据，关闭调速。训练到 30,000 步，各组目录独立。ESRA 使用 `aligned_t` 直接输出动作。Wide 使用单头和五维执行反馈。

[当前配置](DQ_high-level/data/cfg/DQ_teacher_d1_piper.yaml)的移动带面宽 **20 cm**，两侧各留 2 cm 间隙和 3 cm 固定桌体，总宽 30 cm。带速沿 ±Y 为 0.30～0.50 m/s，带面高度 0.30～0.60 m，物体初始偏航 ±180°。D1 共用底盘前后指令上限为 ±0.8 m/s，转向 ±0.6 rad/s。末端每轴平移 2 cm、旋转 0.06 rad，关节目标限速保持 1 rad/s。

```bash
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 wide                # 完整 Wide
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra                # ESRA，同一套奖励
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 no_prediction       # Wide 关闭预测惩罚
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_no_prediction  # ESRA 关闭预测惩罚
```

主实验保留关节贴限 −0.1 和实际轮碰 −0.05。新增预测惩罚只在仿真环境里计算，Actor、Critic 和历史帧都不增加桌边观测。按动作前最近轮缘到固定侧桌的净空 `g`（米）和朝桌指令分量 `v`（米/秒），每个控制步计算一次 `−0.10 × clamp((v − max(g, 0) / 0.60) / 0.12, 0, 1)`。直线外推不计转向扫掠，平行行驶和向外撤离不扣预测分。两项可以同时生效，均不强制刹车。车身碰桌仍会终止回合。

`--wheel_prediction` 开启，`--no_wheel_prediction` 关闭，仅影响预测项。原有入口默认关闭，底层启动脚本也接受 `--wheel_prediction_penalty 0.10` 自定义扣分上限。YAML 中 `reward.scales.wheel_prediction` 用负数，0 表示关闭。日志看 `wheel_prediction`、`wheel_table` 两项奖励和 `Wheel table` 下的触发步占比。

### Level02 ESRA 逐步判别与候选接近

所有命令在仓库根目录运行。每次选一条，各训练 30,000 步。先跑完整方法、仅联合接近和原版 ESRA，可以分别看出两项奖励的作用。

**完整方法**

```bash
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_step
```

**消融实验**

```bash
# 去掉判别器，只保留联合接近奖励
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_joint

# 保留逐步判别，恢复原中心接近奖励与 ee_orn
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_step_no_joint

# 保留联合接近和逐步判别，正样本只取在线成功位姿
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_step_no_backoff
```

**对比实验**。各方法都在同一组 28 种物体上重新训练。

```bash
# 原版 ESRA
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_base

# 原版 AMP、Sigmoid、姿态差分、无条件姿态差分
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_pose --pose_prior_mapping amp
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_pose_sigmoid
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_pose_delta
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_pose_delta_uncond
```

配置开关在 `env.posePrior`。默认关闭。完整组用 `jointApproach: true`、`mode: full`、`rewardMode: stepwise`、`useBackoff: true`。联合接近从重置开始，奖励同一候选的位置与旋转联合误差刷新历史最小值，外层 `approaching` 权重 0.5，关闭 `ee_orn`。判别器根据实测 TCP 到最近候选的距离，在 40 cm 内每步满权计分，首次双指夹住后停止。每步按 `clip(0.5 × (Sigmoid映射分 − 0.2), −0.3, 0.3)` 给分，每回合正分累计上限 5。

判别器按物体和距离分组。20 cm 内含边界，每 5 个正样本取 3 个在线成功、2 个 V4 原始或退距参考。20 cm 以外至 40 cm 只用在线成功。对照取所有有效回合，含成功回合。每回合每个距离组均匀保留一帧，跨 PPO 批次等待最终夹稳结果。缺少规定来源的组暂不抽样，首次有效更新前只收集样本。每 24 步更新判别器 4 次，默认每次 1,020 对。续训恢复判别器与优化器，重新收集最近 8 批的样本。

TensorBoard 优先看 `Grasp pose / sugar_box / jaw error 20cm (deg)`、`Grasp pose / sugar_box / success after 5cm` 和 `Pose prior / sugar_box / success failure score gap`。分差使用学习前记录的原始分，在同物体和同距离组内比较成功与失败。没有可比组时不报分差。另有初始偏航分组、各距离进入率、40 cm 到首次夹住的步数及首次进 20 cm 前的正分。缺少判别器奖励时先看 `Pose prior / eligible groups`。用 `Pose prior / V4 fraction within 20cm` 核对近处参考比例，完整方法为 0.4，去掉 V4 参考的消融为 0。

### Level02 ESRA 候选接近方向评分

以下命令统一使用 V4、28 种物体、seed 44、1.5 秒夹稳判据和原版 ESRA 直接动作。训练 30,000 步，关闭独立调速。建议先跑完整方法、原版 ESRA、去掉闭合方向和改回端点距离这四组。

**主实验**

```bash
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_axis
```

**消融实验**，每次只改一项。

```bash
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_axis_no_closing   # 去掉夹爪闭合方向
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_axis_endpoint     # 线段距离换成候选中心距离
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_axis_no_approach  # 去掉接近方向的夹角项
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_axis_no_lateral   # 去掉线段距离项，保留门控
```

**对比实验**。可复用上方在 28 种物体上训练的对应对比组。

```bash
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_base    # 原版 ESRA
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_geo     # 旧版固定几何评分
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_pose --pose_prior_mapping amp
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 esra_pose_sigmoid
```

**配置**。在 [env.posePrior](DQ_high-level/data/cfg/DQ_teacher_d1_piper.yaml#L232) 中，`mode: "off"` 保留原始 ESRA，`full` 启用判别器，`axis` 启用新评分。上面各组会显式指定模式。新评分沿候选接近轴向后延伸 20 cm，用线段距离（`axisSigma` 默认 5 cm）、接近方向和闭合方向计算同一个候选的得分，再取 30 个候选中的最高分。闭合轴允许双指互换。距最近候选中心 20 cm 内逐渐给分，10 cm 内满权重 0.5，每回合最多 5 分。首次双指夹住当步停止，直至重置。

**日志**。TensorBoard 查看 `Grasp pose / total` 或 `Grasp pose / sugar_box` 等物体组，和成功率使用同一批最近完成回合。只统计每回合首次进入对应范围的实测 TCP，含首次夹住当帧，未进入的回合不计角度。各组统一按线段距离与接近方向选参考，接近轴全背向时取最近中心。没有有效样本时仅写计数。

| 指标 | 含义 |
|---|---|
| `jaw error 10cm (deg)` | 首次进入 10 cm 的闭合轴误差，0°～90° |
| `jaw error 5cm (deg)` | 首次进入 5 cm 的闭合轴误差，同时看两个距离的 `entries` 样本数 |
| `success after pinch` | 曾测到双指夹持的已结束回合中，最终成功夹稳的比例。重抓成功计一次 |

**评估**。评估不启用训练奖励。下列命令读取 30,000 步模型，每种物体 100 回合，三个指标写入 `summary.json`，逐回合数据写入 `episodes.csv`。旧 AMP 模型也可以用新版评估脚本获取评估指标。自定义过 `RUN_NAME` 的组评估时需指定相同名称。

```bash
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 eval esra_axis --seed 44
```

### Level02 Wide 消融

各组在完整 Wide 基础上单独修改一项。优先比较候选选择、位姿修正、执行反馈和两种轮碰惩罚。

```bash
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 nearest       # 选最近抓姿，保留选时
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 no_pose       # 关闭局部位置和旋转修正，保留退距
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 no_feedback   # 去掉五维执行反馈
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 no_contact    # 保留预测惩罚，去掉实际轮碰扣分
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 no_pos        # 关闭位置修正
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 no_rot        # 关闭旋转修正
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 current       # 只选当前时刻的候选
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 no_lock       # 关闭抓姿锁定
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 rot_feedback  # 只用三维旋转反馈
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 j5_feedback   # 只用两维 J5 反馈
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 no_margin     # 关闭 current_time 势函数奖励
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 no_limit      # 关闭机械臂贴限奖励
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 dual          # 换成双头
```

评估第 30,000 步的检查点时，把末尾的 `wide` 换成对应组名。前面的 `SEED` 选择训练目录，评估使用固定种子 2026。

```bash
OBJECTS=shapes28 SEED=44 bash DQ_high-level/level02.sh v4 eval wide
```

### 夹稳判据

**双指持续夹持，物体最低点离带至少 2 cm，两项同时保持 1.5 秒即成功。** 第一次同时满足时从 0 开始计时，按每步实际经过的 0.14 或 0.16 秒累加。任一项中断就重新计时。

| 奖励 | 何时给分 | 每回合最多 |
| --- | --- | ---: |
| `grip` | 双指连续夹持时间刷新记录，按 1.5 秒的完成比例给增量，允许物体仍在带上 | 5 |
| `lifting` | 连续两次采样都夹住，按离带高度的新纪录给增量，2 cm 封顶 | 2 |
| `pick_up` | 达到成功判据时一次发放 | 50 |

夹持用双指净接触力在夹爪坐标系 Y 轴的分量估计，第一指小于 −0.5 N，第二指大于 +0.5 N。离带高度取物体当前姿态下碰撞网格的最低点到带面的垂直距离。阈值见 [env.stableGrip](DQ_high-level/data/cfg/DQ_teacher_d1_piper.yaml)。评估表中的 `grip_best_s` 为本回合两项同时满足的最长时间，`ever_lifted` 仍记录旧的 20 cm 抬升指标。

新入口 `level02.sh v4` 自动开启 `--stable_grip`。旧入口仍需显式加此参数，否则沿用原抬升任务。

<details>
<summary>历史实验命令（旧抬升任务，单头 Wide 调速对照）</summary>

历史设置为 30 cm 带面、40 cm 总宽。用当前配置重新训练时使用 20 cm 带面、30 cm 总宽。五组均使用五维执行反馈、关节贴限惩罚（−0.1）和轮碰惩罚（−0.05）。每组有独立的实验目录。

```bash
# 平移和旋转独立调速
OBJECTS=shapes SEED=44 bash DQ_high-level/level02.sh wide_speed_v4
# 原单头 Wide，关闭调速
OBJECTS=shapes SEED=44 bash DQ_high-level/level02.sh wide_speed_off_v4
# 共用一个速度系数
OBJECTS=shapes SEED=44 bash DQ_high-level/level02.sh wide_speed_shared_v4
# 只调平移
OBJECTS=shapes SEED=44 bash DQ_high-level/level02.sh wide_speed_pos_v4
# 只调旋转
OBJECTS=shapes SEED=44 bash DQ_high-level/level02.sh wide_speed_rot_v4
```

策略先定抓取目标，再对限幅后的平移和旋转增量分别乘以 0～1 的系数。可学习系数经 sigmoid 映射，初始无噪声值为 0.9，未调速的通道固定为 1。PPO 联合训练这些输出，环境仍接收 9 维动作。配置项 `env.hybridGrasp.speedMode` 默认 `"off"`，也可用 `--hybrid_speed_mode` 设置 `independent`、`off`、`shared`、`position` 或 `rotation`。续训和评估沿用保存的模式。

TensorBoard 的 `Hybrid grasp / policy scale gap` 记录去掉探索噪声后两个系数的平均绝对差，`pre close` 和 `post close` 分别记录闭爪指令前后的采样系数。结合 `Grasp geometry/J5 near/all` 和 `SuccessRate / total` 判断调速是否减少贴限并保住抓取表现。本节命令默认要求物体抬高至少 20 cm，并满足近距闭爪条件，连续保持 10 步。

</details>

### 原版抓姿选择与局部修正（26 件物体，双头 Wide）

以下示例使用 `OBJECTS=shapes26`，加载 [`keep` 名单](DQ_high-level/data/cfg/DQ_teacher_d1_piper_shapes.yaml)中的 26 件物体，每件保留 30 个候选和原有 PointNet 特征。使用全套 45 件物体时改为 `OBJECTS=shapes` 并另设 `RUN_NAME`。`OBJECTS=all` 对应旧版 30 件物体。

保持原 `current_time` 奖励。先从 30 个抓法和 4 个时刻中选一组，再在选中抓姿的局部坐标系内调整位置与姿态。保留原来的 9 维环境动作。训练计划仍为 120,000 步，`--stop_after 30000` 在本次运行 30,000 步后存档退出。

```bash
OBJECTS=shapes26 SEED=44 RUN_NAME=hybrid_wide_current_time_level02_shapes26_s44 \
  bash DQ_high-level/train_teacher_d1_piper_ekf.sh \
  --motion_level Level02 --stop_after 30000 \
  --esra --future_pose_horizons 0.30 0.60 0.90 \
  --reach_model new:mlp --reach_online --reach_goal position \
  --esra_privileged_critic --margin_reward --margin_potential current_time \
  --hybrid_grasp wide --esra_checkpoint_tokens
```

| 开关 | 抓姿修正上限 | 锁定距离 | 负开度指令触发抬升头的距离 | 前六维初始标准差 |
|---|---|---|---|---|
| `--hybrid_grasp wide`（推荐） | 6 cm、60° | 30 cm | 20 cm | 0.15 |
| `--hybrid_grasp on`（按 YAML） | 1 cm、10° | 20 cm | 20 cm | 0.5 |
| `--hybrid_grasp off`（默认） | 使用原策略 | — | — | — |

- [wide 参数](DQ_high-level/utils/config.py) 和 [on 的 YAML 参数](DQ_high-level/data/cfg/DQ_teacher_d1_piper.yaml) 都保留 8 cm 退距。每个高层步的位置和旋转向量各分量上限为 2 cm 和 0.06 rad。锁定后可继续选预测时刻和修正位姿。负开度指令仍直接控制夹爪，20 cm 只约束切换到抬升头的时机。
- 新配置使用独立的 `RUN_NAME` 从头训练。评估和续训从保存的 YAML 读取修正范围。保留 `--esra`，关闭 ESRA 辅助监督和特权 Actor。
- TensorBoard 的 `Hybrid grasp` 下记录锁定比例、闭爪后比例、预测时刻、平移和旋转修正、退距及探索标准差。抓取抬升成功率看 `SuccessRate`。
- **小规模检查**。默认 8,192 个环境。先在小显存设备上检查时，可在命令开头加 `NUM_ENVS=52`，改用独立的 `RUN_NAME`，把 `--stop_after` 改为 `240` 并加 `--no-wandb`。

### ITG 主实验

```bash
OBJECTS=shapes26 SEED=44 RUN_NAME=esra_itg_pos_level02_shapes26_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh --motion_level Level02 --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online --reach_goal position --esra_privileged_critic --margin_reward --margin_potential intercept --stop_after 30000
```

### GFM + EKF 对比基线

```bash
OBJECTS=shapes26 SEED=44 RUN_NAME=gfm_ekf_level02_shapes26_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh --motion_level Level02 --future_pose_horizons 0.30 0.60 0.90 --stop_after 30000
```

### B 消融，关闭拦截时间奖励，保留特权 critic 和两项追踪奖励

```bash
OBJECTS=shapes26 SEED=44 RUN_NAME=esra_no_margin_level02_shapes26_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh --motion_level Level02 --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online --reach_goal position --esra_privileged_critic --no_margin_reward --stop_after 30000
```

<details>
<summary>其他对比与消融实验（无 EKF、NS、DIST）</summary>

**DQ-Net 基线**使用 GFM，关闭 EKF。Actor 和 critic 各看 1 帧，关闭 critic 的回合进度输入。

```bash
OBJECTS=shapes26 SEED=44 RUN_NAME=dqnet_level02_shapes26_s44 bash DQ_high-level/train_teacher_d1_piper_baseline.sh --motion_level Level02 --stop_after 30000
```

**NS** 用到达当前抓点的时间计算奖励。

```bash
OBJECTS=shapes26 SEED=44 RUN_NAME=esra_current_time_level02_shapes26_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh --motion_level Level02 --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online --reach_goal position --esra_privileged_critic --margin_reward --margin_potential current_time --stop_after 30000
```

**DIST** 用到当前最近抓点的距离计算奖励。

```bash
OBJECTS=shapes26 SEED=44 RUN_NAME=esra_current_distance_level02_shapes26_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh --motion_level Level02 --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online --reach_goal position --esra_privileged_critic --margin_reward --margin_potential current_distance --stop_after 30000
```

</details>

<details>
<summary>Level02 评估命令（25k 检查点，每件物体 100 回合）</summary>

等对应训练目录生成 `checkpoints/agent_25000.pt` 后，执行该组命令。共用评估脚本通过 `--motion_level Level02` 选择传送带场景。每组共 2,600 回合，结果保存在该组的 `eval/level02_*` 目录。

**抓姿选择与局部修正**

```bash
bash DQ_high-level/eval_level03_multi.sh --run_dir DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf/hybrid_wide_current_time_level02_shapes26_s44 --motion_level Level02 --checkpoint 25000 --seed 2026 --envs_per_object 20 --episodes_per_object 100
```

**ITG**

```bash
bash DQ_high-level/eval_level03_multi.sh --run_dir DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf/esra_itg_pos_level02_shapes26_s44 --motion_level Level02 --checkpoint 25000 --seed 2026 --envs_per_object 20 --episodes_per_object 100
```

**GFM + EKF**

```bash
bash DQ_high-level/eval_level03_multi.sh --run_dir DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf/gfm_ekf_level02_shapes26_s44 --motion_level Level02 --checkpoint 25000 --seed 2026 --envs_per_object 20 --episodes_per_object 100
```

**B**

```bash
bash DQ_high-level/eval_level03_multi.sh --run_dir DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf/esra_no_margin_level02_shapes26_s44 --motion_level Level02 --checkpoint 25000 --seed 2026 --envs_per_object 20 --episodes_per_object 100
```

**DQ-Net（无 EKF）**

```bash
bash DQ_high-level/eval_level03_multi.sh --run_dir DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-dqnet/dqnet_level02_shapes26_s44 --motion_level Level02 --checkpoint 25000 --seed 2026 --envs_per_object 20 --episodes_per_object 100
```

**NS**

```bash
bash DQ_high-level/eval_level03_multi.sh --run_dir DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf/esra_current_time_level02_shapes26_s44 --motion_level Level02 --checkpoint 25000 --seed 2026 --envs_per_object 20 --episodes_per_object 100
```

**DIST**

```bash
bash DQ_high-level/eval_level03_multi.sh --run_dir DQ_high-level/DQ_teacher/d1-piper-pick-shapes26-ekf/esra_current_distance_level02_shapes26_s44 --motion_level Level02 --checkpoint 25000 --seed 2026 --envs_per_object 20 --episodes_per_object 100
```

</details>

---

git -C /home/hehui/DQ_WBC add -f DQ_high-level/DQ_teacher/d1-piper-pick-multi-dqnet/dqnet_multi30_s44_no_vel



cd /home/hehui/
conda activate dqwbc

bash DQ_high-level/play_teacher_sgs_ekf.sh \
  --run_dir DQ_high-level/DQ_teacher/d1-piper-pick-sugar-box-ekf/baseline_d1piper_1203_15 \
  --task-mode saved \
  --checkpoint latest \
  --episodes 3 \
  --seed 44 \
  --device cuda:0

r-online
SEED=44 RUN_NAME=ronline_d1piper_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh --reach_model new:mlp --reach_online --margin_reward

baseline
SEED=44 RUN_NAME=baseline_d1piper_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh 


ESRA
SEED=44 RUN_NAME=esra_full_6d_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online --reach_goal pose --esra_privileged_critic --esra_supervision --margin_reward


ESRA 多物体（30 种；OBJECTS 也可以写逗号分隔的子集，如 OBJECTS=green_bowl,potato_chip_1,plastic_banana,plastic_peach,sugar_box；输出目录默认 DQ_teacher/d1-piper-pick-multi-ekf）
OBJECTS=all SEED=44 RUN_NAME=esra_full_6d_multi30_s44 bash DQ_high-level/train_teacher_d1_piper_ekf.sh --esra --future_pose_horizons 0.30 0.60 0.90 --reach_model new:mlp --reach_online --reach_goal pose --esra_privileged_critic --esra_supervision --margin_reward


DQ-Net 教师 baseline（默认单帧、无速度观测，对应论文的 DQ-Net w/o vel.；无 EKF、无 critic 时间输入、R-online/ESRA 全关，其余设置与上面的脚本相同；上面那条 baseline 是 4+4 帧、带 EKF 和 critic 时间输入的 EKF 教师，不是 DQ-Net 教师；输出目录 DQ_teacher/d1-piper-pick-sugar-box-dqnet）
SEED=44 RUN_NAME=dqnet_d1piper_s44 bash DQ_high-level/train_teacher_d1_piper_baseline.sh

DQ-Net 教师 baseline 加速度观测（论文完整 DQ-Net 教师的输入）
SEED=44 RUN_NAME=dqnet_vel_d1piper_s44 bash DQ_high-level/train_teacher_d1_piper_baseline.sh --velocity_obs

DQ-Net 教师 baseline 多物体（输出目录 DQ_teacher/d1-piper-pick-multi-dqnet）
OBJECTS=all SEED=44 RUN_NAME=dqnet_multi30_s44 bash DQ_high-level/train_teacher_d1_piper_baseline.sh

多物体录像（每次录一种物体，--object_name 必须是该 run 训练过的物体）
bash DQ_high-level/play_teacher_sgs_ekf.sh --run_dir DQ_high-level/DQ_teacher/d1-piper-pick-multi-ekf/esra_full_6d_multi30_s44 --task-mode saved --object_name mug --checkpoint latest --episodes 3 --seed 44 --device cuda:0



**[Project Page](https://kolakivy.github.io/DQ/)** | **[arXiv](https://arxiv.org/abs/2508.08328)**

**[Qiwei Liang](https://kolakivy.github.io/)**,Boyang Cai,Rongyi He, Hui Li, Tao Teng, [Haihan Duan](https://duanhaihan.github.io/), Changxin Huang, **[Runhao Zeng](https://zengrunhao.com/)***

**Association for the Advancement of Artificial Intelligence(AAAI)  2026**

 - **We design the first benchmark for evaling the whole-body coordination of dynamic object grasping with legged manipulators.**

<p align="center">
<img src="./dq_bench.png" width="100%"/>
</p>


 - **Meanwhile, to improve the performance of grasping dynamic objects, we designed DQ-Net.**

<p align="center">
<img src="./dqnet_architecture.png" width="100%"/>
</p>

**Clarification**: Our project is highly based on work--[VBC](https://github.com/Ericonaldo/visual_wholebody)

# 💻 Installation
## Set up the environment
```bash
conda create -n dqwbc python=3.8 # isaacgym requires python <=3.8
conda activate dqwbc

git clone https://github.com/YoungYNG/DQ_WBC.git

cd DQ_WBC

pip install torch torchvision torchaudio

cd third_party/isaacgym/python && pip install -e .

cd ../..
cd rsl_rl && pip install -e .

cd ..
cd skrl && pip install -e .

cd ../..
cd DQ_low-level && pip install -e .

pip install numpy pydelatin tqdm imageio-ffmpeg opencv-python wandb scipy termcolor
```

# 🛠️ Usage
### Low-level training
This part you can totally refer to [VBC's Low-level introduction](https://github.com/Ericonaldo/visual_wholebody/tree/main/low-level), we have provided our low-level model in our github repo: [low-level model of the entity B1Z1](https://github.com/YoungYNG/DQ_WBC/tree/main/DQ_high-level/data/low_model)

**Note**:We made changes to the **low-level** part of the VBC work mainly by **expanding the value ranges** of `delta_orn_r`, `delta_orn_p`, and `delta_orn_y` in `low-level/legged_gym/envs/manip_loco/b1z1_config.py`

### High-level training and eval
1. Train DQ_teacher:
```bash
   python train_multistate_DQ_teacher.py --rl_device cuda:0 --sim_device cuda:0 --timesteps 120000  --task B1Z1PickMulti --experiment_dir DQ_teacher/b1-pick-multi-DQteacher_01 --roboinfo --observe_gait_commands --small_value_set_zero --rand_control --headless
   ```
   For a single-object experiment, add `--object_name sugar_box` (or another
   name under `env.asset.asset_multi` in `DQ_high-level/data/cfg/DQ_teacher.yaml`).
   Use a separate `--experiment_dir`, for example `DQ_teacher/sugar_box_test`.
   This selects the matching asset, feature, initial pose, and precomputed grasp
   predictions; each object still has 30 candidate grasps. Omitting the option
   uses all configured objects. Add `--num_envs 512` for a smaller parallel batch
   when testing; fewer environments also means fewer training samples per step.
   Run these commands from `DQ_high-level`. Use the same `--object_name` when
   playing the resulting checkpoint. Training saves the selected object in the
   experiment config, so `--resume` retains it.

   To train the sugar-box teacher with **both SGS and EKF**, run from the
   repository root after activating `dqwbc`:
   ```bash
   bash DQ_high-level/train_teacher_sgs_ekf.sh
   ```
   参数说明：
你标出的这些参数，控制的是**训练任务、观测内容、SGS/EKF、训练规模和日志**。

先明确“**不加**”的含义：下面说的是**从脚本中删除对应参数**。如果只是运行脚本时没有额外输入它，脚本里的参数仍然生效。具体默认值已核对[参数解析代码](/home/hehui/DQ_WBC/DQ_high-level/utils/config.py:205)和[当前 YAML 配置](/home/hehui/DQ_WBC/DQ_high-level/data/cfg/DQ_teacher.yaml:1)。

**任务和训练规模：**

| 参数 | 当前作用 | 从脚本中删除会怎样 |
|---|---|---|
| `--cfg_file data/cfg/DQ_teacher.yaml` | 选择环境、奖励、机器人等配置 | 新训练默认仍读取这个 YAML，基本相同 |
| `--task B1Z1PickMulti` | 选择抓取环境类 | 默认是空字符串，无法正常创建环境，会报错 |
| `--object_name sugar_box` | 只训练糖盒 | 普通模式会使用 YAML 中全部物体；当前 SGS 模式要求明确指定糖盒，因此会报错 |
| `--rl_device cuda:0` | 策略网络、PPO 计算使用的设备 | 默认仍为 `cuda:0` |
| `--sim_device cuda:0` | 物理仿真使用的设备 | 默认仍为 `cuda:0`；若你通过环境变量指定了其他设备，删除后就不会再跟随该设置 |
| `--num_envs 8192` | 并行运行 8192 个环境 | 使用当前 YAML 的 **4096** 个环境 |
| `--timesteps 120000` | 总共执行 120000 个高层采样步，也影响训练阶段调度 | 默认变成 **24000** 步，训练和阶段切换都会提前 |

这里的 `timesteps` 不是回合数，也不是 PPO 更新次数。当前每采集 **24 步**更新一次 PPO；8192 个环境每轮提供 `8192 × 24 = 196608` 条转移样本。

**观测和控制：**

| 参数 | 当前作用 | 从脚本中删除会怎样 |
|---|---|---|
| `--roboinfo` | 高层观测包含腿部关节位置、速度等机器人信息 | 主要去掉 12 个腿关节位置和 12 个速度，每帧观测减少 24 维，网络输入随之改变 |
| `--observe_gait_commands` | **底层控制器**额外接收步态相位和时钟，共 5 维 | 底层观测少 5 维；当前预训练底层模型按带这部分输入构建，删除可能直接导致权重维度不匹配 |
| `--small_value_set_zero` | 给底盘速度命令设置死区，帮助停止 | 小幅底盘命令仍会执行，更容易产生缓慢移动或抖动 |
| `--rand_control` | 每个高层动作随机执行 7 或 8 个底层周期，模拟控制周期波动 | 固定执行 YAML 设置的 8 个底层周期 |
| `--no_velocity_obs` | 删除高层观测中的机器人局部线速度 3 维、物体相对平面速度 2 维 | 当前 YAML 默认保留速度，因此每帧会**增加 5 维** |
| `--critic_time_obs` | 只给 Critic 添加 `当前步数 / 回合最大步数`，帮助判断剩余任务时间 | 当前 YAML 默认关闭；Critic 从 215 维回到 214 维，Actor 不受影响 |
| `--actor_history_frames 4` | Actor 使用 `[t-3,t-2,t-1,t]`，即当前帧加前 3 帧 | 当前 YAML 默认 **1 帧**，Actor 从 **856 维回到 214 维** |
| `--critic_reward_state` | 只给 Critic 加 7 维隐藏奖励状态：历史最近距离、接近差距、抬升差距、两个保持计数、是否已抬起、command_reward 当前权重 | 当前 YAML 默认关闭；Actor 不受影响 |
| `--command_reward_schedule ramp` / `constant` | `ramp`：command_reward 在前 20% 训练内线性升到全权重；`constant`：从第一步起全权重 | 默认 `step`：训练到一半时才突然打开（旧行为）；TSIL 只支持 `step` |
| `--approach_shaping potential` | 接近和抬升奖励改为势函数塑形 `γΦ(s′) − Φ(s)`，终止时 Φ = 0 | 默认 `record`：只奖励刷新历史最近距离 / 最大高度（旧行为） |
| `--no_value_clip`、`--gae_lambda 0.9` | PPO 价值损失不裁剪；GAE λ 改为 0.9（消融用） | 默认裁剪价值损失，λ = 0.95 |
| `--action_scaling normalized` | 网络输出先截断到 [-1, 1]，再乘物理上限：末端 ±0.02 m、±0.06 rad，底座 ±0.45 m/s、±0.6 rad/s；策略 std 初始为 0.5，上限为 1 | 默认 `legacy`，即旧行为：直接在物理上限截断原始输出。两种模式的 checkpoint 动作语义不同，要用不同的实验目录 |

**主线 A（时间可达性与拦截裕度，见 [`doc/主线A_实现说明.md`](doc/主线A_实现说明.md)）：** 以下参数默认全部关闭，且都需要 `--reach_model`。

| 参数 | 作用 | 不加时 |
|---|---|---|
| `--reach_model PATH` | 时间可达性模型 T(s, g)，由 `train_reachability.py` 训练；`analytic` 为解析基线 B3 | 不计算裕度，训练与旧版相同 |
| `--margin_reward` | 势函数塑形 `Φ = 1 − τ*/8 s`（τ\*：最早拦截时间），权重 1（`--margin_reward_scale`），与 `approaching` / `base_approaching` 并存；消融：`--margin_potential slack`（第一版裁剪裕度势函数）、`--no_margin_keep_tracking`（去掉二者） | 只用原来的追踪式接近奖励 |
| `--margin_tokens` | Actor/Critic 的 GFM 额外关注 16 个时空 token（每个预测时刻的最佳抓取点及其裕度，来自世界系 EKF），每帧多 194 维 | 观测与旧版相同 |
| `--margin_curriculum prior` / `frontier` | `prior`：用初态裕度 M0 给 SGS 加可行性先验；`frontier`：再把部分 full_task 重置的桌速调快到 M0 前沿 | SGS 只按成功率采样 |
| `--reach_online` | 训练中用策略自己的数据继续更新 T（EMA，50% 后冻结），随 checkpoint 保存 | T 固定 |

`small_value_set_zero` 的实际规则是：当**前进速度绝对值 ≤ 0.15 m/s，并且偏航角速度绝对值 ≤ 0.35 rad/s**时，把底盘命令整体置零；它不会把所有较小的机械臂动作清零。

当前底层周期为 `0.02 s`，所以开启 `rand_control` 后，相邻高层观测通常间隔 **0.14 或 0.16 秒**。Actor 的“前 3 帧”因此不是固定时间跨度。

**SGS 和 EKF：**

| 参数 | 当前作用 | 从脚本中删除会怎样 |
|---|---|---|
| `--sgs_mode sgs` | 从状态库中自适应采样训练起点，依据各配置的成功反馈调整采样概率 | 当前 YAML 默认 `disabled`，关闭 SGS，使用普通任务重置 |
| `--sgs_bank "$bank_path"` | 指定经过验证的 SGS 状态库；目前默认 `sugar_box_v12.pt` | 如果仍保留 SGS，YAML 的库路径为空，会报错 |
| `--success_mode hold` | 使用抓住、抬高并持续保持的成功规则 | 当前默认仍为 `hold`，行为相同；`legacy` 目前也是同一规则的兼容名称 |
| `--future_pose_obs` | 将 EKF 预测的未来物体位姿加入高层观测 | 当前 YAML 默认关闭，Actor/Critic 不再接收未来位姿 |
| `--future_pose_horizons 0.60 0.90` | 预测距离当前 **0.60 秒、0.90 秒**后的物体位姿 | 若预测仍开启，改用 YAML 的 **0.30 秒、0.60 秒** |
| `--ekf_history 5` | EKF 使用最近 5 次物体位姿测量进行估计 | YAML 默认也是 5，行为相同 |
| `--ekf_q_scale 1.0` | 缩放 EKF 的过程噪声协方差 Q，表达对运动模型误差的假设 | YAML 默认也是 1.0 |
| `--ekf_r_scale 0.01` | 缩放 EKF 的测量噪声协方差 R，表达对位姿测量噪声的假设 | YAML 默认也是 0.01 |

**`ekf_history 5` 和 `actor_history_frames 4` 是两个独立缓存。** 前者用于计算未来物体位姿；后者把完整的历史观测交给 Actor。

一般来说，Q 增大表示允许运动模型有更大误差，R 增大表示认为测量更不可靠。这里的 `0.01` 是协方差的**缩放系数**，不代表“位置误差为 1 cm”。

**输出和运行方式：**

| 参数 | 当前作用 | 从脚本中删除会怎样 |
|---|---|---|
| `--experiment_dir …` | 保存模型、配置和日志的根目录 | 默认保存到 `experiments` |
| `--wandb_project …` | W&B 项目名 | 默认 `isaacgym`，与脚本当前默认相同 |
| `--wandb_name "$run_name"` | 本次运行名称，也用于本地实验子目录命名 | 默认固定为 `isaacgym`，不再自动带时间戳 |
| `--seed 43` | 设置网络初始化、采样等随机种子 | 默认仍为 43 |
| `--headless` | 不打开仿真可视化窗口 | 尝试打开窗口，需要图形环境，并增加显示开销 |

W&B 是否启用由后面的 `--wandb` 决定，仅设置项目名和运行名不会启用上传；该脚本默认会加 `--wandb`，传 `--no-wandb` 才关闭。

如果你只是想比较“有历史”和“无历史”，保持其他参数一致，直接运行：

```bash
# 当前帧 + 前3帧：856维
bash DQ_high-level/train_teacher_sgs_ekf.sh

# 仅当前帧：214维
bash DQ_high-level/train_teacher_sgs_ekf.sh --actor_history_frames 1
```

   
   
   On the **727 server**, use the dedicated launcher to select physical GPU 2:
   ```bash
   bash DQ_high-level/train_teacher_sgs_ekf_727.sh
   ```
   It sets `CUDA_VISIBLE_DEVICES=2` before launching Python and uses logical
   `cuda:0` for both the policy and simulator. Other settings and options are
   inherited from the shared launcher, including `--dry-run`.
   The launcher enables headless training and W&B, using the validated v12
   SGS bank, 8192 environments, 120000 training steps, seed 43, and EKF
   horizons of 0.60/0.90 seconds (history 5, Q scale 1.0, R scale 0.01).
   It also passes `--critic_time_obs`: the critic (not the actor) receives the
   elapsed fraction of the 100-step limit, because a timeout ends the episode
   as a true terminal. Append `--no_critic_time_obs` for the previous baseline;
   checkpoints with and without this channel have different input sizes.
   Runs get a timestamped name under
   `DQ_high-level/DQ_teacher/b1-pick-sugar-box-sgs-ekf/`.
   Use `--dry-run` to inspect the command without starting training, or
   `--help` to see device, bank, run-name, and output-directory overrides:
   ```bash
   bash DQ_high-level/train_teacher_sgs_ekf.sh --dry-run
   NUM_ENVS=64 RUN_NAME=sgs_ekf_smoke bash DQ_high-level/train_teacher_sgs_ekf.sh --no-wandb --stop_after 48
   ```
   `--stop_after` limits this invocation while retaining the 120000-step
   reward schedule. SGS runs start from scratch and do not support resuming.

```bash
cd /home/hehui/DQ_WBC/DQ_high-level

python train_multistate_DQ_teacher.py \
  --rl_device cuda:0 \
  --sim_device cuda:0 \
  --timesteps 120000 \
  --task B1Z1PickMulti \
  --object_name sugar_box \
  --experiment_dir DQ_teacher/b1-pick-sugar-box \
  --roboinfo \
  --observe_gait_commands \
  --small_value_set_zero \
  --rand_control \
  --headless --wandb --wandb_name xxxx
```


2. Play DQ_teacher:
   ```bash
   python play_multistate_DQ_teacher.py --task B1Z1PickMulti --checkpoint "your_teacher_checkpoint_path" --roboinfo --observe_gait_commands --small_value_set_zero --rand_control --rl_device "cuda:0" --sim_device "cuda:0"  --headless
   ```
   SGS/EKF teacher 的 **full_task 回放并录制视频**（从仓库根目录运行）：
   ```bash
   conda activate dqwbc
   bash DQ_high-level/play_teacher_sgs_ekf.sh
   # 最佳 checkpoint / 指定训练步数；加 --viewer 同时显示窗口
   bash DQ_high-level/play_teacher_sgs_ekf.sh --checkpoint best --episodes 3
   bash DQ_high-level/play_teacher_sgs_ekf.sh --checkpoint 85000 --viewer
   ```
   默认加载 `r_online_s43_1123` 中步数最大的 `agent_*.pt`，运行 5 个回合。
   自动恢复该 run 保存的观测、动作缩放、EKF、归一化及在线 reach 模型；仅推理。
   `full_task` 使用原始 Level02、2 m 起点、100 步上限及 hold 成功条件，关闭 SGS 状态库采样。
   默认无窗口录制 960×640、25 FPS 的实时速度视频；每回合最后附 1 秒结果定格。
   输出位于 `<run>/videos/full_task_<checkpoint>_<timestamp>/`，包含每回合的
   `episode_001.mp4` 等视频、`summary.json` 成功统计和 `environment.yaml`。
   可用 `--run_dir /path/to/run`、`--checkpoint /path/to/agent_85000.pt` 切换训练结果，
   `--output_dir /path/to/new_directory` 指定新输出目录，`--camera close` 看抓取近景，
   `--device cuda:1` 切换 GPU，`--dry-run` 检查选中的 checkpoint 而不启动仿真。

3. Train DQ_stu:
   ```bash
python train_multi_bc_deter_DQ_stu.py \
  --task B1Z1PickMulti \
  --rl_device cuda:0 \
  --sim_device cuda:0 \
  --timesteps 240000 \
  --experiment_dir DQ_stu/b1-pick-multi-DQstu_02 \
  --teacher_ckpt_path DQ_teacher/b1-pick-multi-DQteacher_01/isaacgym/checkpoints/agent_120000.pt \
  --roboinfo \
  --observe_gait_commands \
  --small_value_set_zero \
  --rand_control \
  --headless
   ```
   For single-object distillation, add `--object_name sugar_box`, use a separate
   output such as `--experiment_dir DQ_stu/b1-pick-sugar-box`, and point
   `--teacher_ckpt_path` to
   `DQ_teacher/b1-pick-sugar-box/isaacgym/checkpoints/agent_120000.pt`.
   The student selects the object's initial pose and grasp predictions using
   its original `dict_idx`; each object still has 30 candidate grasps.
   `--num_envs` overrides the default 200 student environments. Student runs
   save the selected objects and environment count in their experiment YAML,
   so `--resume` retains the single-object selection.

   The DQ teacher and student configs use the same terrain, table motion,
   start distance (0.85–1.1 m), lifting threshold (0.2 m), and hold time
   (15 steps). `cameraVisibilityReset: False` keeps camera-only termination
   rules from changing the student's episode distribution. The student
   enables cameras for its visual observations; the teacher uses privileged
   object features and grasp poses.


```bash
python train_multi_bc_deter_DQ_stu.py \
  --task B1Z1PickMulti \
  --object_name sugar_box \
  --rl_device cuda:0 \
  --sim_device cuda:0 \
  --timesteps 240000 \
  --experiment_dir DQ_stu/b1-pick-sugar-box \
  --teacher_ckpt_path DQ_teacher/b1-pick-sugar-box/isaacgym/checkpoints/agent_120000.pt \
  --roboinfo \
  --observe_gait_commands \
  --small_value_set_zero \
  --rand_control \
  --headless
```
4. Play DQ_stu:
   ```bash
   python play_multi_bc_deter_DQ_stu.py --task B1Z1PickMulti --checkpoint your_stu_checkpoint_path --roboinfo --observe_gait_commands --small_value_set_zero --rand_control --rl_device cuda:0 --sim_device cuda:0   --headless
   ```

### Change the DQ_Bench Level:
You can easily make this by just modifying the config file:`DQ_WBC/DQ_high-level/data/cfg/DQ_stu.yaml`,`DQ_WBC/DQ_high-level/data/cfg/DQ_teacher.yaml`


# 📝 Citation

[](https://github.com/YanjieZe/3D-Diffusion-Policy/tree/master#-citation)

If you find our work useful, please consider citing:

```
@article{liang2025whole,
  title={Whole-Body Coordination for Dynamic Object Grasping with Legged Manipulators},
  author={Liang, Qiwei and Cai, Boyang and He, Rongyi and Li, Hui and Teng, Tao and Duan, Haihan and Huang, Changxin and Zeng, Runhao},
  journal={arXiv preprint arXiv:2508.08328},
  year={2025}
}
```
