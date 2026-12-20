# Level02 轮子与腕部测量

[分析报告](../../Level02_Wide与ITG_轮子碰桌和关节限位_20261220.md)使用种子 44 的冻结权重。所有策略在传送带上评估相同的 26 件物体，物体顺序取自 Wide V2 回放。每件 60 次，场景种子 32001，一波 1,560 个环境，只统计各环境的第一个回合，每 5 ms 采样。

## 数据

- [summary.csv](summary.csv) 是各策略汇总。[wide](wide.csv.gz)、[aligned](aligned.csv.gz)、[itg](itg.csv.gz)、[t](t.csv.gz)、[w2](w2.csv.gz)、[i45](i45.csv.gz) 是逐回合数据，按环境编号配对。权重完整路径在 [replay.sh](replay.sh) 中。
- wheel 表示本回合至少一次检测到轮子与近侧固定桌边接触。wheel_ms 是所有轮子合并后的累计接触毫秒数，同一时刻多轮只计一次。wheel_s 是第一次接触时刻，before_ms 是首次近距闭爪指令前的累计接触毫秒数。chassis_collision 是环境原有的车身碰撞标记。两类可同时发生。
- joint5_close 和 joint5_min 分别是首次近距闭爪指令执行前和计分全程的第 5 关节最小余量，单位为度。角度取真实关节反馈到最近物理限位的距离。j5_ms 是全程余量小于 5° 的累计毫秒数。未发出近距闭爪指令的回合不进入闭爪统计。near5_ever、near5_close 统计距上限或下限不足 5°，正负方向都算。
- base_x 是闭爪时底盘根节点到传送带中心线的横距，wrist_forward_m 是腕心到 TCP 沿世界 +X 指向传送带方向的投影，arm_span_m 是肩关节到腕心的直线距离。均为米。down 为夹爪接近轴与竖直向下的夹角。
- [shift.csv.gz](shift.csv.gz) 是 Wide 闭爪姿态的离线逆解。raw 为原始姿态，back3 指整个底盘平移离桌 3 cm，out10 指绕夹爪局部 Y 轴转 10°，取让接近轴朝机械臂外侧多伸的旋向。all5 指有一组解析逆解的六轴余量都大于 5°。all5_near30 还要求每轴相对实测值改变小于 30°。

## 轮子接触如何判断

[采集脚本](sense.py)读取四个轮体的位置、四元数、净接触力、两块固定侧桌的净接触力及实际关节读数。[复核脚本](check.py)按 [MJCF 轮胎圆柱](../../../DQ_high-level/data/asset/d1_piper_l/d1_piper_l.xml#L70)计算轮胎最靠近桌体一侧的边缘。仿真用 32 边近似。以仿真中近侧固定桌板的外表面为准，只取轮子在桌面长度和侧板高度范围内的样本，排除端角。

每帧同时满足三个条件才计入。轮缘到侧面的间隙不超过 3 mm。车轮受到背离桌体的法向力，桌体受到反向力，两边合力均超过 1 N。两边水平法向力的差小于 max(桌体法向力 × 5%, 0.1 N)。这样可以排除轮子压地的竖直力。Isaac Gym 的净接触力没有接触对编号，这是几何与受力联合判据。test_1mm、test_10N 分别单独收紧间隙和力阈值。

[复核脚本](check.py)逐项检查计分时段内的仿真异常、实际候选库、机械臂关节顺序、物理限位、时间戳和车身碰撞标记。部分并行环境在首回合结束后仍会继续仿真，日志中超出第一个回合的物理异常不参与统计。普通 ESRA 评估用 PPO，加载时会跳过训练辅助损失用的 esra_schedule，见[评估入口](../../../DQ_high-level/train_multistate_DQ_teacher.py#L800)。

## 复现

从仓库根目录运行。已有压缩数据时只需最后一条汇总命令，把参数 "$scratch" 换为 "$d"。原始轨迹临时目录需要约 9 GB。

~~~bash
conda activate dqwbc
d=doc/assets/wheel_joints_20261220
p=/home/hehui/miniconda3/envs/isaac/bin/python
scratch=$(mktemp -d)
bash "$d/replay.sh" "$scratch"
"$p" "$d/check.py" "$scratch"/{wide,aligned,itg,t,w2,i45}
"$p" "$d/arm_shift.py" "$scratch/wide" "$scratch/shift.csv.gz"
"$p" "$d/summarize.py" "$scratch"
~~~
