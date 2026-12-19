# 接入 D1/Piper Teacher 的最小原型

[先看网络方案](../../Level02_抓姿选择与局部修正_混合动作PPO方案_20261219.md) · [实测输出](smoke.txt)

适用配置为 Level02 的 `esra_current_time_level02_shapes26_s44`。使用 compact Teacher、4 帧历史、30 个候选、3 个 EKF 预测时刻、旋转 6D 观测、归一化动作。保留当前奖励、SGS 和 Critic。原型在独立进程里临时替换类，正式训练入口未改。

## 1. 复跑已通过的检查

从仓库根目录执行。CPU 检查无需 Isaac Gym。两条仿真命令需要本机 dqwbc 环境、GPU 和原实验的配置文件。第三条还会读取原 T 的 `checkpoints/agent_30000.pt`。

```bash
p=/home/hehui/miniconda3/envs/dqwbc/bin/python
b=doc/assets/hybrid_grasp_20261219
"$p" -B "$b/check_cpu.py"
PYTHON_BIN="$p" bash "$b/run_sim.sh"
WARM_STEPS=25 PYTHON_BIN="$p" bash "$b/run_sim.sh"
```

[sim_check.py](sim_check.py) 读取原实验的 `teacher_run.json` 和 YAML，缩到 52 环境并下调 PhysX 缓冲区，关闭 W&B、日志写入和存档，结果目录在 `/tmp/d1_hybrid_*`。每次只跑 48 个控制步。近距检查先让旧策略走 25 步，再启用全新策略，清空选择状态。两种检查各自独立。

- `REPLAY` 在参数更新之前，打乱本批 1,248 条记录后重算。数字是 `max |exp(logp_new − logp_old) − 1|`。后面依次为自由、锁定、闭爪后三种样本数。
- `UPDATED` 给出两层权重在完整一轮 PPO 前后的最大绝对改变量。`CHECK_OK` 表示动作范围、概率、参数和更新检查均通过。
- [check_cpu.py](check_cpu.py) 还检查了特权信息隔离、无效预测、重放时不消耗随机数、局部轴变换以及模型状态重置。

## 2. 正式接入要改的四处

| 位置 | 接法 |
|---|---|
| [构建 Actor](../../../DQ_high-level/train_multistate_DQ_teacher.py#L687) | 把 [hybrid.py](hybrid.py) 放入 `DQ_high-level/utils/` 后，在新配置开关下用 `hybrid_class(Policy)` 替换创建策略的类。训练和评估都选新类。传给 Actor、Value 和环境的动作空间仍是 9 维 |
| [观测归一化](../../../DQ_high-level/train_multistate_DQ_teacher.py#L715) | 选 [RolloutScaler](hybrid.py#L47)，保留 `stacked_geometry_channels()` 和 `attach_state_scaler`。在几何通道中加入单帧 `[58:67]` 的命令目标，保证能从标准化值还原。缓存保存原始 2,172 维状态 |
| [构建训练 Agent](../../../DQ_high-level/train_multistate_DQ_teacher.py#L741) | 仅在新方案训练分支用 [HybridPPO](hybrid.py#L186) 和 `action_space=PACK`，传入 `esra_env=env._env`。底层 [skrl](../../../third_party/skrl/skrl/agents/torch/ppo/ppo.py#L179) 会建 12 列 actions，不用改第三方代码 |
| [评估批次重置](../../../DQ_high-level/eval_level03_multi.py#L568) | 评估可以沿用普通 PPO 外壳，需加载新 Actor 和配套 scaler，设 `deterministic=True`。每次整批 `env.reset()` 后调用 `agent.policy.clear()`。按环境局部重置时传入 done 掩码。训练由 `record_transition` 清理 |

新策略多出 `correction` 和 `pre_log_std` 参数。建议首轮从头训练，保存新配置开关。旧权重不能按原有 strict 断点恢复整个新优化器。旧推理脚本和学生策略尚未接入。

## 3. 用一条记录检查 PPO

例如第 7 个抓法、0.3 秒。自由选择时保存 `[0, 36, u0, …, u9]`。下一步如果已锁定第 7 个抓法，状态码就是 7，允许的编号为 `[6, 36, 66, 96]`。若 EKF 无效，只剩 6。闭爪后状态码为 31。

[采样与重算](hybrid.py#L120) 走同一个函数，区别只在于 k 和 u 的来源。下面省略批量索引及闭爪后分支。

```python
# 给定本步观测和采样前的状态码
cat = Categorical(logits=masked_scores)
k = cat.sample() if collecting else saved_k
z = readout(value_mlp(keys[k]))
mu = correction(trunk(cat_features(history, obj_feature, z)))
normal = Normal(mu, log_std.exp())
u = normal.sample() if collecting else saved_u
logp = cat.log_prob(k) + normal.log_prob(u).sum(-1)
env_action = decode(u, pose[k], previous_command)
```

[原 PPO 更新](../../../DQ_high-level/utils/esra_ppo.py#L287) 已把 `sampled_actions` 通过 `taken_actions` 传回策略，并用一个 `next_log_prob`。原型复用这段 GAE 和损失计算，概率比为 `r`，优势为 `A`。

```text
L_actor = −mean(min(r × A, clip(r, 0.8, 1.2) × A))
L_total = L_actor + L_value
```

- A 为正、r 为 1.32 时，目标取 `1.2 × A`。A 为负、r 为 1.32 时，目标取 `1.32 × A`。这和直接把 r 强行限制在区间内有区别。
- 选择层从分类对数概率学习，修正层从连续对数概率学习，前面的候选编码器同时收到两路梯度。控制器无需反向传播。
- 原型的 Critic 沿用 580 维输入，预测选择前的状态价值，未显式读入锁定编号。若同一观测下不同锁定状态的回报差异很大，可再拼入三种阶段的独热码和锁定抓姿特征。
- 原更新会在第一轮小批次调用 `train=not epoch` 修改状态统计。原型将状态统计固定到本批 5 轮更新全部完成，再用原始状态更新一次。全程不要重建选项掩码时读取在线环境的最新锁定状态。

保留原来的 24 步采样、5 轮、6 个小批、初始学习率 4.2e-4、KL 自适应调度、γ=0.99、λ=0.95、ε=0.2。关闭旧 ESRA 辅助监督、随机起步和熵奖励。若启用熵奖励，需单独实现混合分布熵。

## 4. 哪些地方要先看数据再定

1. **是否真的在换抓法。** 记录锁定前相邻两步抓法变化率，另外记录时刻变化率。若时刻从 0 跳到 0.9 秒，带速 0.5 m/s 时目标会相差 45 cm。先看实际转腕是否跟得上，再考虑限制近距的提前量。
2. **微调有没有传到手上。** [控制器](hybrid.py#L30) 针对[上一命令目标](../../../DQ_high-level/envs/d1_piper_pickmulti.py#L386) 算增量。远处容易达到单步上限。近处记录微调前后目标差、实际执行的增量差和闭爪时跟踪误差。若关掉微调后动作几乎不变，不能把收益归给修正头。
3. **是否过早退出。** [夹爪](../../../DQ_high-level/envs/d1_piper_pickmulti.py#L401) 是绝对开度指令，负值只代表目标开度小于一半。原型当步按选中的预测时刻和退距执行，下一步才切到抬升头。与前文设想不同，本版没有在发负指令的当步强制时刻和退距归零。要观察发令时的退距、真实开度和接触，防止还没到位就切走。
4. **显存与速度。** 只测过 52 环境。[原 ESRA](../../../DQ_high-level/modules/esra.py#L247) 的候选激活重算在原型中尚未接回。恢复到原实验 8,192 环境前，先对打分和读出部分启用梯度检查点，或拆小批并累积梯度。

[smoke.txt](smoke.txt) 保留两次运行的关键输出。它能回答网络能否采样、重算和更新。能否救回糖盒难摆向，要看完整训练后的配对成功率与实际闭爪方向。
