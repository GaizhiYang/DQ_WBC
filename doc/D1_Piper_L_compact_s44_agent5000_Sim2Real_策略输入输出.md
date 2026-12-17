# D1 + Piper-L 高层策略的 Sim2Real 输入输出 · compact s44 / agent_5000

D1 追赶移动的糖盒时，策略每步接收糖盒相对臂座的位姿、机器人反馈、过去发出的目标和动作，再给出末端目标增量、夹爪开口与底盘速度。**高层接口为 `float32[B,2172] → float32[B,9]`**。单机用 `B=1`。训练中使用仿真物体真值，真机需要另行提供带时间戳的目标位姿。

适用范围为 [agent_5000.pt](../DQ_high-level/DQ_teacher/d1-piper-pick-multi-ekf/esra_pos_nosup_compact_multi30_s44/checkpoints/agent_5000.pt)、[保存配置](../DQ_high-level/DQ_teacher/d1-piper-pick-multi-ekf/esra_pos_nosup_compact_multi30_s44/DQ_teacher_d1_piper.yaml#L86)、[训练实参](../DQ_high-level/DQ_teacher/d1-piper-pick-multi-ekf/esra_pos_nosup_compact_multi30_s44/teacher_run.json) 和代码 `9eb1935`。运行名为 `esra_pos_nosup_compact_multi30_s44`。同名系列的非 compact 版使用另一套观测切片。

## 1. 从反馈到 2172 维输入

```text
[目标特征 1024 | f(t−3) 287 | f(t−2) 287 | f(t−1) 287 | f(t) 287]
      0          1024         1311         1598        1885       2172
```

环境一次生成 `1024 + 287 = 1311` 维。[历史包装器](../DQ_high-level/utils/wrapper.py#L152) 只堆叠动态部分。切换目标或重置时用首帧填满四个槽位，此后每个高层周期移入一帧。先拼原始数值，再按整个 2172 维向量归一化。四个槽位各有自己的统计量。

**静态前缀** `obs[0:1024]` 只放当前目标的一行 `features.npy`。选定一个训练物体，就能同时查出特征和抓取模板。以糖盒为例，使用 [sugar_box 特征](../DQ_high-level/data/asset/obj_set/sugar_box/features.npy) 和 `dict_idx=1` 对应的 [候选文件](../DQ_high-level/PredictPiontTransform/transform_info/contact_grasp_info_mul/predictions_image_01.json)。30 个物体类别共用网络，每次追踪一个目标。每个目标有 30 个抓取候选。

**下表切片相对一帧 `f`**，使用 Python 左闭右开索引。最新帧为 `f = obs[1885:2172]`。位置和长度用 m，角度用 rad。

| 帧内切片 | 维度 | 内容 | 如何获得 |
|---|---:|---|---|
| `[0:6]` | 6 | 物体当前 xyz + RPY | 目标位姿转换到臂座系 A |
| `[6:15]` | 9 | 实测 TCP 的 xyz + 旋转 6D | 用实测臂角做正运动学 |
| `[15:27]` | 12 | 腿关节角 | FL、FR、RL、RR，每腿 hip、thigh、calf。直接填角度，省去轮角 |
| `[27:33]` | 6 | Piper-L 关节角 | joint1 至 joint6，直接填角度 |
| `[33:34]` | 1 | 实测夹爪总开口 | 仿真值为两指坐标之差 `q_f1 − q_f2` |
| `[34:50]` | 16 | 轮腿关节速度 × 0.05 | 四腿顺序同上，每腿 hip、thigh、calf、foot，最后一项为轮速。原单位 rad/s |
| `[50:56]` | 6 | 臂关节速度 × 0.05 | joint1 至 joint6，原单位 rad/s |
| `[56:58]` | 2 | 已生效的底盘指令 | 上一拍缩放、死区处理后的 `[vx,wz]`，m/s 与 rad/s |
| `[58:67]` | 9 | 已累积的 TCP 目标 xyz + 旋转 6D | 控制器保存的目标，与实测 TCP 分开维护 |
| `[67:78]` | 11 | ESRA 特权量 | 独立 Actor 保留槽位，填 0 |
| `[78:79]` | 1 | 回合进度 | 独立 Actor 保留槽位，填 0 |
| `[79:97]` | 18 | 未来相对物体位姿 | 依次为 0.3、0.6、0.9 s 后的 xyz + RPY |
| `[97:98]` | 1 | EKF 预测有效位 | 三个时域共用 0 或 1 |
| `[98:188]` | 90 | 30 个候选位置 | A 系 `[30,3]` 的 xyz 依次展平 |
| `[188:278]` | 90 | 30 个候选姿态 | A 系 `[30,3]` 的 RPY 按相同顺序展平 |
| `[278:287]` | 9 | 上一拍动作 | 逐维裁剪后的 `u`，保留归一化值 |

对应 [D1 观测](../DQ_high-level/envs/d1_piper_pickmulti.py#L390)、[字段拼接](../DQ_high-level/envs/b1z1_pickmulti.py#L1059) 和 [历史初始化](../DQ_high-level/utils/observation_history.py#L13)。`noVelocityObs=true` 关闭额外的底盘线速度与物体相对平面速度。上表 22 个关节速度仍须提供。高层没有独立的 IMU、里程计、RGB、深度或点云字段。

## 2. 用同一份物体位姿构造当前、预测和候选

**先对齐坐标系。** A 为 `piper_base_link`，仿真中相对 `base_link` 偏移 `[0.20, 0, 0.09]` m，轴向一致，随底盘完整的滚转、俯仰和偏航变化。O 为训练物体模型根坐标系。令 `T_XY` 将 Y 系坐标变换到 X 系。相机 C 输出 `T_CO` 时，计算 `T_AO = T_AC @ T_CO`。若用动捕，计算 `T_AO = inverse(T_WA) @ T_WO`。腕部相机外参随臂运动，要用图像采集时刻的关节角。标记点、物体几何中心与 O 之间的偏移需要标定。

1. **当前物体。** 将 `T_AO` 写成 `[x,y,z,roll,pitch,yaw]`，旋转约定为 `Rz(yaw) @ Ry(pitch) @ Rx(roll)`。训练时 `perception.enabled=false`，每步都能取到仿真真值。真机需自己处理追踪丢失，预测有效位只描述 EKF 的计算结果。
2. **预测。** [RollingSE3Predictor](../DQ_high-level/modules/pose_prediction.py#L114) 每个高层周期接收一次该时刻的 `xyz + xyzw` 相对位姿和单调递增的秒级时间戳。用最近 5 次相对测量，`q_scale=10`、`r_scale=0.0001`，输出已包含自身运动影响。样本不足或预测无效时，三个时域都重复当前位姿并置 `valid=0`。重置时独立清空 EKF，首个真实样本只记一次。见[回填逻辑](../DQ_high-level/envs/b1z1_pickmulti.py#L1027)。
3. **候选。** 用 [get_predict_point](../DQ_high-level/utils/grasp_candidates.py#L6) 和 [PredictPoint](../DQ_high-level/PredictPiontTransform/predictpoint_mul.py#L62) 将原始相机系候选转成物体系模板 `T_OG`，可离线缓存。每步计算 `T_AG = T_AO @ T_OG`。对尚未校正的模板，将旋转部分右乘 [Piper 工具修正](../DQ_high-level/utils/d1_piper_robot.py#L150) `Rz(−π/2)` 一次，位置 z 限制在 `[−0.6, 0.8]` m。先写完 30 个位置，再写 30 个姿态。

**TCP 采用另一种旋转表示。** [PiperIK.forward](../DQ_high-level/utils/d1_piper_ik.py#L112) 输出 A 系 `end_effector`，已含法兰局部 +Z 方向 0.10 m 的工具偏移。实测与目标 TCP 的 9 维都按 `[x,y,z,R00,R10,R20,R01,R11,R21]` 排列，即旋转矩阵**第一列接第二列**。实机需核实安装位置、关节零位、旋转方向及工具长度。

## 3. Actor 与归一化

[Actor 前向](../DQ_high-level/train_multistate_DQ_teacher.py#L408) 从每帧取 `67 + 19 + 9 = 95` 维。物体特征只编码一次，1024 维压成 128 维。[ESRA](../DQ_high-level/modules/esra.py#L278) 使用最新帧候选、当前位姿和预测，在内部生成当前及三个未来时刻的候选，汇总成 32 维。由此得到 `4 × 95 + 128 + 32 = 540` 维，送入 `540 → 512 → 256 → 128 → 9` 的 MLP。外部仍传 2172 维。独立 Actor 推理无需生成 Critic 标签、运行在线可达性模型或手工展开 120 个候选。

同时加载同一 checkpoint 的 `policy` 和 `state_preprocessor`。设置 [ESRAStateScaler](../DQ_high-level/utils/esra_ppo.py#L42) 的几何通道免截断，调用 `policy.attach_state_scaler(scaler)`，推理时冻结统计量。使用 `agent.act` 时内部已有归一化。直接调用 `policy.compute` 时按第 5 节做一次归一化。

## 4. 从 9 维输出到控制目标

用确定性均值 `μ`，逐维取 `u = clip(μ, −1, 1)`。此配置关闭 tanh。下表是仿真环境的映射，位置和旋转增量每个高层周期累加一次，无需再乘时间。

| 动作 | 物理意义 | 映射 |
|---|---|---|
| `u[0:3]` | A 系 TCP 目标平移增量 | `p_goal ← p_goal + 0.05 × u[0:3]` m |
| `u[3:6]` | A 系 TCP 目标旋转向量 | `R_goal ← Exp(0.1 × u[3:6]) @ R_goal`，rad，左乘 |
| `u[6]` | 夹爪总开口绝对目标 | `0.05 × (u[6]+1)` m，−1、0、1 对应 0、50、100 mm |
| `u[7]` | 底盘前向线速度 | `vx = 0.8 × u[7]` m/s |
| `u[8]` | 底盘偏航角速度 | `wz = 0.6 × u[8]` rad/s |

- **机械臂。** 更新的是上一拍的目标。位置逐轴限幅到 x `[0,0.7]`、y `[−0.7,0.7]`、z `[−0.6,0.8]` m。旋转按[旋转向量积分](../DQ_high-level/utils/d1_piper_orientation.py#L20)。仿真再解 [Piper IK](../DQ_high-level/envs/d1_piper_pickmulti.py#L287)，关节目标变化限制为 1 rad/s。真机需独立验证工作空间与执行器范围。
- **底盘。** 仅当 `abs(vx) ≤ 0.15` 且 `abs(wz) ≤ 0.35` 时，两项一起清零。下一帧 `[56:58]` 存这两个处理后的量，`[278:287]` 存裁剪后的九维 `u`。见[缩放和死区](../DQ_high-level/envs/b1z1_base.py#L2163)及 [D1 的旋转与夹爪处理](../DQ_high-level/envs/d1_piper_pickmulti.py#L337)。
- **时序。** 仿真物理步长 5 ms。[低层](../DQ_high-level/utils/d1_piper_policy.py#L24) 每 20 ms 执行一次，接收 `[vx,0,wz]`、机身角速度、投影重力、轮腿反馈和上一低层动作，接口为 57 维当前观测和 285 维历史，输出 16 维。训练[每隔 7 或 8 个低层周期](../DQ_high-level/envs/b1z1_base.py#L2052)更新一次高层，即 140 或 160 ms。
- **重置与暂停。** 仿真重置时清零上次动作和底盘命令。初始末端目标由默认臂角 `[0,1,−1.5,0,0.5,0]` rad 做 FK 得到，位置约 `[0.302,0,0.64325]` m。真机应先核实当前姿态与初始目标是否一致。**全零动作会命令夹爪开到 50 mm，机械臂仍会追赶旧目标。** 暂停和感知丢失应由独立控制逻辑处理。

## 5. 用 10 步仿真样本检查接线

[下载或打开对照数据](assets/compact_s44_agent5000_io.npz)。数据来自本权重在 Isaac Gym 的 Level03、`sugar_box`、seed 44、单环境确定性高层推理。每行对应一次决策，包含下列数组。

| 数组 | 含义 |
|---|---|
| `t_s`、`object_A_xyz_xyzw` | 仿真采样时间与臂座系物体位姿 |
| `q_leg_rad`、`q_arm_rad`、`width_m`、`dq_rad_s` | 测量侧输入，速度尚未乘 0.05 |
| `obs` | 归一化之前的 `[10,2172]`，四帧的 Critic 专用字段已清零 |
| `mu`、`u` | GPU 输出动作均值及逐维裁剪值，各 `[10,9]` |
| `goal_A_xyz_xyzw`、`width_target_m`、`base_command` | 根据本步 `u` 解码后的目标位姿、开口与底盘指令，供下一步对照 |

例如首步 `μ[0] = 1.31835`，裁剪后 x 目标从 0.302 m 增至 0.352 m。首步夹爪实测约 20.98 mm，输出目标约 64.11 mm，底盘指令约 `[0.4391, 0.3862]`。第二步进入底盘死区，底盘命令归零，动作历史仍保留该步的裁剪值。

**离线复核。** 在仓库根目录、已有的 `dqwbc` 环境下执行。这里借用训练入口中的类，导入时依赖 Isaac Gym，前向计算在 CPU，未创建仿真环境或连接真机。

```bash
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD/DQ_high-level:$PWD/third_party/isaacgym/python:$PWD/third_party/skrl:$PWD/third_party/rsl_rl:$PWD/DQ_low-level${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
from train_multistate_DQ_teacher import Policy
from utils.esra_ppo import ESRAStateScaler
from pathlib import Path
import numpy as np
import torch
import yaml

run = Path("DQ_high-level/DQ_teacher/d1-piper-pick-multi-ekf/esra_pos_nosup_compact_multi30_s44")
ck = torch.load(run / "checkpoints/agent_5000.pt", map_location="cpu", weights_only=True)
esra = yaml.safe_load((run / "DQ_teacher_d1_piper.yaml").read_text())["env"]["esra"]
esra["layout"] = dict(
    frame_width=287, object_pose=0, ee_position=6, ee_rotation=9,
    arm_joints=27, gripper=[33, 1], commands=[56, 2], future_poses=79,
    future_valid=97, horizons=[0.3, 0.6, 0.9], grasp_positions=98,
    grasp_rotations=188, num_candidates=30, last_action=[278, 9])
policy = Policy(2172, 9, "cpu", 1024, 128, None, None, None,
    static_feature_size=1024, actor_history_frames=4, critic_history_frames=4,
    num_future_pose_obs=19, critic_time_index=-209, esra_index=-220,
    esra_width=11, esra=esra, action_scaling="normalized", deterministic=True)
scaler = ESRAStateScaler(2172, unclipped=policy.stacked_geometry_channels(), device="cpu")
policy.load_state_dict(ck["policy"])
scaler.load_state_dict(ck["state_preprocessor"])
policy.attach_state_scaler(scaler)
policy.eval()
scaler.eval()
with np.load("doc/assets/compact_s44_agent5000_io.npz") as data, torch.no_grad():
    obs = torch.from_numpy(data["obs"])
    mu = policy.compute({"states": scaler(obs)}, role="policy")[0]
    u = mu.clamp(-1, 1)
    np.testing.assert_allclose(mu.numpy(), data["mu"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(u.numpy(), data["u"], atol=1e-5, rtol=1e-5)
    print(mu.shape, np.abs(mu.numpy() - data["mu"]).max())
PY
```

**验证范围。** 本次把四帧 Critic 槽清零，10 步 GPU 动作均值变化均为 0。用上面样本做 CPU 前向，与仿真 GPU 的最大绝对误差约 `2.38e−7`。另用时间戳、相对物体位姿、关节与夹爪反馈、原始物体资产和已记录的上一动作重建 FK、EKF、候选、累积目标与历史，Actor 所需输入的最大绝对误差约 `7.15e−7`，重建后的 CPU 动作均值与仿真 GPU 最大绝对误差约 `1.28e−6`。这些检查只覆盖本次样本的数值接口，未评估抓取成功率、真机感知误差、延迟或执行器跟踪。
