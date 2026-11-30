# HITS：后见截获时间自模仿（Hindsight Interception-Time Self-imitation）构思方案

> **版本**：v3，2026-11-30。
> - **第一部分**：HITS-lite（只加效率奖励）的快速验证。已经实现，第 1、2 步已经跑完，结果记在 §5。
> - **第二部分**：完整 HITS 的设计。根据第一部分的结果重新设计。**已实现（§10.9），待 §11 的训练验证。**
> - **第三部分**：理论要点、论文实验、风险和写法。
>
> **前提**：
> - 设定是直接部署的 B1+Z1 高层教师，Level03 普通重置，不使用 SGS。
> - HITS 只在训练中使用：部署的 actor 结构、观测和推理流程都不变。
>
> 文中带 `file:line` 的代码事实都已核对过；标注"待核实"的条目尚未核对。

---

## 0. 一句话概括

**R-online 正向使用学到的到达时间模型 T，HITS 反向使用同一个 T。**

- **正向（R-online，已有）**：用"按当前速度外推的未来"算出 τ\*，作为势函数塑形，让策略更早学会截获。
- **反向（HITS，新增）**：每次成功之后，在**实际记录下来的物体轨迹**上重新计算每个状态"按我自己的能力最快多久能截到"（τ\*_hind），并据此算出每一步让"最早可达截获时刻"推迟了多少，即**后见遗憾**。遗憾小的成功会被存档，在自模仿回放中按逐步效率加权模仿。默认**不改任务奖励**。

---

## 1. 动机与核心思想

### 1.1 TSIL 在你的主基准上用不了（已核对代码）
TSIL（Jia & Chen，arXiv 2606.19752）的时间目标 D(φ) 是一张"配置 → 历史最快成功时间"的表，必须靠同一个配置反复出现才能定义。

在普通重置的 Level03 上，这个前提不成立：
- 打开 TSIL 时 margin 直接报错（`utils/margin_task.py:57-58`）；
- 不开 SGS 时禁止 TSIL 训练（`envs/b1z1_pickmulti.py:79-80`）；
- 非 SGS 时 `config_id = -1`（`envs/b1z1_pickmulti.py:120-121`），轨迹不会入档；
- 此时 D 不再按配置收紧，没有意义，成功奖励 `pick_up × (1 + min(D/elapsed, 1))`（`envs/reward_vec_task.py:37-46`）会退化成接近常数的 2 倍。

而 SGS + R-online 在 Level03 上 full_task 成功率为 0。所以 TSIL 和 R-online 目前无法在同一个基准上共存。

### 1.2 R-online 做不到的事
势函数塑形**不改变最优策略**，只影响学习动态。所以 R-online 不会把"更高效地截获"变成目标本身，也不会保留和复用已经出现过的高效成功。

在名义 Level03 上，R-online 的训练成功率已接近饱和：单种子，53.8k 步时为 0.987。剩下的提升空间在 0.5→0.9 的固化阶段和完成时间上。

### 1.3 两种用法的偏差正好互补（论文的核心论点）
| | 正向：R-online 的 τ\*_priv | 反向：HITS 的 τ\*_hind |
|---|---|---|
| 物体的未来从哪来 | 按当前速度外推（`planar_carrier_future`，只在下一次换向前准确） | 实际发生的轨迹 |
| 是否因果 | 是，每一步都能算 | 否，只能在成功之后补算 |
| 是否有偏差 | 小车一转向就有偏差 | 对小车怎么走没有偏差 |
| 信号的形态 | 稠密，覆盖所有回合 | 稀疏，只覆盖成功的回合 |
| 作用 | 更早学会截获 | 衡量并固化高效执行 |

**推论**：小车机动越多（转向、急停、反转），正向外推越不准，HITS 的价值应该越大。这既是论文的论点，也是选择实验场景的依据（见 §5 的分支和 §13）。

### 1.4 什么叫"运气校正"
一次成功的耗时由两部分决定：策略本身好不好，以及小车恰好怎么开（比如车朝机器人开过来就会很快）。

- **TSIL 式的"同配置或近邻取最小用时"**会挑出最走运的那一次作为目标。
- **HITS** 在这一次实际发生的小车轨迹上，按机器人自己的能力 T 记账：每一步让"最早可达截获时刻"推迟了多少。小车轨迹只决定哪一步是最优的，不进入遗憾的大小（§9.1）。
- HITS-lite 的比值 η 没有做到这一点：它除以了带运气的实际用时，第 2 步的数据显示运气的方向被反了过来（§5、§9.1）。

---

# 第一部分：快速验证 HITS-lite（已完成第 1–2 步）

## 2. 验证什么，不验证什么

**只回答一个问题：在 R-online 之上加入 HITS 的效率奖励，学习速度或完成时间有没有可测的改善。**

为了快，做了以下取舍：

| 取舍 | 原因 | 代价 |
|---|---|---|
| **只实现 HITS 的"效率奖励"**，不实现自模仿回放 | 回放要改 TSILPPO 和 GPU 回放（约 600 行），还必须加一组空跑对照，因为 TSILPPO 和普通 PPO 的流水线不同。效率奖励只改奖励函数，仍然用原来的 PPO | 只验证了 HITS 的一半。效率奖励无效时，回放仍有可能有效（§6） |
| **不做 kNN、SIL、解析 T 等对照** | 那些是写论文时用来证明"为什么是 T、为什么要运气校正"的 | 快速验证只能说明"HITS 有没有用"，不能说明"为什么有用"（§7） |
| **用种子 44 的现有曲线作参照** | 训练对同一种子是确定性的（`ronline_nosgs_1129_s44` 前 10560 步与 `ronline_nosgs_s44` 逐点一致），R 的种子 44 不用重跑 | 单种子的差异可能是偶然，所以第 3 步补跑种子 45 |
| **只训练到 16k 步** | 收益应该出现在 0.5→0.9 阶段；R-online 在约 17k 步时已到 0.9 | 不检验渐近表现 |

## 3. HITS-lite 的定义

### 3.1 符号
| 符号 | 含义 |
|---|---|
| t | 高层控制步编号。每步时长 0.14 或 0.16 s（`control_freq_low ∈ {7, 8}` 乘以 0.02 s），用 `margin_episode_time` 计时 |
| s_t | T 的输入状态，39 维（`modules/reachability.py:31-43`） |
| (o_t, ψ_t) | 第 t 步的查询坐标系（`query_frame`） |
| (p_t, q_t) | 物体的世界位姿；同时记录桌子的位姿 |
| 𝒞 | 30 个抓取候选；g_c(t) = `grasp_positions_world(p_t, q_t, c)` |
| T̂ | 在线 T 的 EMA target（`margin_task.py:147-149` 的 `_margin_query_model`） |
| h_k | 预测时距，h_k = 0.3k，k = 0…15 |
| t_succ | 成功判定的那一步（`successMode: hold`，`holdSteps = 10`） |

### 3.2 每步记录
每个环境维护一个 100 步的环形缓冲，放在 GPU 上。每一步写入：
- s_t、o_t、ψ_t、末端位置；
- 物体位姿和桌子位姿；
- `table_chassis_collision` 标志、episode 时间。

每步约 60 个 float32，8192 环境合计约 0.2 GB。

### 3.3 截断：只在物体运动与机器人无关的区间内使用记录
截断时刻 t_x 取以下三者中最早的一个：
- **截获时刻 t_c**：第一次满足 min_c ‖EE_t − g_c(t)‖ ≤ ε_c。默认 ε_c = 0.04 m。
- **物体在桌面上滑动**：物体相对桌子的位置，较第 1 步的变化超过 1.5 cm。
- **底盘碰到桌子**：`table_chassis_collision` 为真（`envs/b1z1_pickmulti.py:602-613`）。

只有 time(t) + h_k ≤ time(t_x) 的预测时距才算有效。物体在记录点之间的位置按时间戳线性插值，姿态用归一化线性插值（nlerp）。

### 3.4 后见截获时间

$$
m_t(h_k) = h_k - \min_{c} \hat T\big(s_t,\ \mathrm{query}_t(g_c^{real}(t+h_k))\big),\qquad
\tau^{hind}_t = \min\Big(\texttt{intercept\_time}(m_t),\ \mathrm{time}(t_c)-\mathrm{time}(t)\Big)
$$

- 直接复用现有函数：`_margin_times`（`margin_task.py:201-208`，它本来就接受"每个时距一组物体位姿"作为输入）、`interception_margin` 和 `intercept_time`（`modules/reachability.py:556-602`）。
- 和实际截获用时取最小值，是为了防止 T 偶尔高估（约 4% 的验证对）时，τ\*_hind 反而比实际用时还长。
- 计算时不对 T 求梯度。

### 3.5 接触起点、截获后时间、效率
- **接触起点**：t_e = 第一个满足 τ\*_hind ≤ 3.0 s 的步。
  - 取 3 s 的原因：在线 T 在标签 ≥ 3 s 的区间误差是 0.655 s，在 2–3 s 区间是 0.318 s。
  - 接触起点之前的接近阶段由 R-online 负责，HITS 不衡量这一段。
- **截获后时间 ĉ**：最近 4096 个成功回合中，d_post = time(t_succ) − time(t_c) 的 10% 分位数。它包括闭合夹爪、抬起和保持 10 步的时间。
- **回合效率**：

$$
\eta = \min\left(\frac{\tau^{hind}_{t_e} + \hat c}{\mathrm{time}(t_{succ}) - \mathrm{time}(t_e)},\ 1\right)
$$

  用接触之后的**比值**，而不是加法形式。加法形式下，接触之前磨蹭得越久，效率反而越接近 1。

  > **v3 注**：实测 t_e 几乎就是重置时刻，所以并不存在"接触之前"这一段。比值形式反而有问题：η = 1 − R/D，分母 D 是带运气的实际用时，会把运气反向地带回来。完整 HITS 改用加法形式的遗憾 R，见 §9.1。

### 3.6 奖励
`_reward_pick_up` 改为 success × (1 + λ·η)，λ = `bonusScale`，默认 1.0。这和 TSIL 的乘子范围 [1, 2] 一致。

η 只用这一回合已经发生的数据，因为 t_c ≤ t_succ，所以是因果的。

**两种模式**：
- `--hits log`：只计算和记录 η，奖励不变。用于第 1 步的诊断和回归检查。
- `--hits bonus`：启用奖励乘子。

快速验证版**不加 critic 专用块**，以减少改动。

---

## 4. 实现（约 350 行，含测试约 100 行；已提交 7a3e661）

| 文件 | 改动 | 行数 |
|---|---|---|
| **新增 `utils/hits.py`** | `HITSEvaluator`：环形缓冲的写入和清空；截断判定；对本步成功的环境批量计算 τ\*_hind（按 `chunkEnvs = 1024` 行分块）；t_c、t_e、ĉ、η；日志统计。若抬起之前末端从未进入容差，t_c 取抬起前距离最近的一步，并记入 `HITS / contact fallback fraction` | ~200 |
| `utils/margin_task.py` | 在 `_update_margins` 末尾写入环形缓冲，复用那里已经算好的 s、查询坐标系和 τ\*_priv。这一步同时覆盖重置时（记录初始状态）和每个高层步：每步由 `_margin_step_update` 调用，在终止判定和奖励之前，调用点在 `envs/b1z1_pickmulti.py:916`。`_reset_margin_state` 中先清空缓冲；新增 `_hits_pick_up_efficiency` | ~40 |
| `envs/reward_vec_task.py:37-46` | `_reward_pick_up`：对本步成功的环境调用 evaluator 得到 η。`log` 模式只记录，`bonus` 模式乘上 (1 + λη)。步骤顺序是 `check_termination` → `compute_reward`（`envs/b1z1_base.py:2308-2309`），这时 `pick_success` 已经更新 | ~15 |
| `utils/config.py` 和 `data/cfg/DQ_teacher.yaml` | `--hits {off,log,bonus}`、`--hits_bonus_scale`；参数放在 `env.margin` 中，随 run 的 YAML 一起保存：`hits: "off"`、`hitsEngageThreshold: 3.0`、`hitsContactTolerance: 0.04`、`hitsSlipTolerance: 0.015`、`hitsPostQuantile: 0.1`、`hitsPostWindow: 4096`、`hitsBonusScale: 1.0`。YAML 中 `hits` 必须加引号，未加引号的 off 会被读成 False，校验时按 off 处理。HITS 需要设置 `--reach_model`；margin 本身已与 TSIL 互斥 | ~30 |
| 新增 `tests/test_hits.py` | 恒定速度轨迹上 τ\*_hind 应等于 τ\*_priv；截断逻辑；η 的边界情况；插值 | ~100 |

**计算开销**：实测每步耗时 0.73 s，基线 0.74 s，看不出额外开销。

**新增日志（tensorboard）**：
- `HITS / eta mean`、`eta p25`、`eta p75`、`eta>=0.8 fraction`；
- `HITS / engaged only at contact fraction`、`tau_hind at engage mean`、`c_hat`；
- `HITS / luck L1 mean`：L1 = τ\*_priv(s_e) − τ\*_hind(s_e)，即小车实际运动相对外推"帮了多少忙"；
- `HITS / spearman(L1, engage to success)` 和 `spearman(L1, eta)`：每轮在当批成功回合上计算；
- `HITS / success time mean`：成功回合的总用时。

---

## 5. 验证流程（3 步，约 14 GPU 小时）

用和 `ronline_nosgs_1129_s44` 完全相同的参数（以它的 `teacher_run.json` 为准），保持计划步数 120000 不变，只用 `--stop_after` 截短训练。这样 T 的冻结点等所有按比例计算的调度都不变。

**注意**：`train_teacher_ekf.sh` 默认不带 `--critic_time_obs`，动作缩放默认是 legacy；而 Level03 的所有基线（`ronline_nosgs_s44`、`ronline_nosgs_1129_s44`、`baseline_level03_s44`、`base_level03_hard_s44`）都用了 `--critic_time_obs --action_scaling normalized`。下面每条命令都必须带上这两个参数（本文档初版漏写了，第 1 步因此跑成了另一种配置）。

### 第 1 步：log 模式（种子 44，8k 步，约 2 小时）

```bash
SEED=44 RUN_NAME=hits_log_s44 bash DQ_high-level/train_teacher_ekf.sh --critic_time_obs --action_scaling normalized --reach_model new:mlp --margin_reward --reach_online --hits log --stop_after 8000
```

**回归检查**：log 模式不改奖励，也不消耗随机数，所以成功率曲线应当和 `ronline_nosgs_1129_s44` 逐点一致。bonus 模式在出现第一个成功之前也不改变奖励，所以第 2 步在第一个成功之前也应和基线逐点一致，可以代替这项检查。

**关卡 G1**：在训练成功率 ≥ 0.3 的区间读取 HITS 日志。

| 检查项 | 通过条件 | 不通过意味着什么 |
|---|---|---|
| η 的分散度 | p75 − p25 ≥ 0.05 | η 几乎一样，没有可奖励的差异 → 停止 HITS |
| 高效成功的比例 | η ≥ 0.8 的成功占 3%–60% | 太少，奖励几乎从不生效；太多，奖励接近常数 → 调 ĉ 或阈值后重看；仍不行就停止 |
| 接触起点 | ≥ 90% 的成功回合找到了 t_e | T 在接触区间不可用 → 停止 |
| 运气校正 | \|ρ(L1, 截获后用时)\| − \|ρ(L1, η)\| ≥ 0.1 | 名义场景里运气成分太小，η 退化成"普通的时间奖励" → 改在机动场景下做第 2–3 步 |

**第 1 步实际结果（2026-11-30，`hits_log_s44`，配置误为 legacy 动作缩放且 critic 无时间观测，8k 步，成功率 0.34）**：
- 机制正常：没有报错；每步耗时 0.73 s，基线是 0.74 s，看不出额外开销。接触回退 8.5%，因滑移截断 10%，因碰撞截断 0。
- G1 前三项通过：η 的 p25/p75 为 0.71/0.81（IQR 0.10）；η ≥ 0.8 的占 24–29%；100% 的成功回合在接触前找到了 t_e。
- 运气校正不通过：ρ(L1, 截获后用时) = −0.43~−0.47，ρ(L1, η) = −0.36~−0.38，差值 0.06–0.09（配置对齐后的第 2 步通过了，见下）。两者同号，说明 η 不是去掉了运气，而是把方向反了过来：运气好的回合 η 反而更低。
  - 这个检验本身有偏：L1 和 η 都含有 τ\*_hind，T 的误差会让二者机械地负相关。要干净地检验，需要一个不经过 T 的外生运气量（§11.2 的 L_exo）。
- t_e 几乎就是重置时刻：t_e 时的 τ\*_hind 均值为 1.8 s，从 t_e 到成功的用时和成功总用时只差约 0.01 s。所以在 Level03 里，"接近段交给 R-online，HITS 只管接触段"这种分工并没有发生，η 实际衡量的是整个回合。
- 乘子混淆：η 的均值约为 0.76，所以 ×(1+η) 平均把成功奖励放大到约 1.76 倍，而回合之间的差异只有约 ±0.05×50。

### 第 2 步：bonus 模式（种子 44，18k 步，约 3.7 小时）

```bash
SEED=44 RUN_NAME=hits_bonus_s44 bash DQ_high-level/train_teacher_ekf.sh --critic_time_obs --action_scaling normalized --reach_model new:mlp --margin_reward --reach_online --hits bonus --stop_after 18000
```

和 `ronline_nosgs_1129_s44` 的前 18k 步对比。基线到达 0.9 是在 17040 步，所以要 ≤ 14484 步才算"快 ≥ 15%"。

**第 2 步实际结果（2026-11-30，`hits_bonus_s44`，配置与基线一致，原版乘子 ×(1+η)，在 13440 步停止）**：
- **回归检查通过**：所有指标在 1440 步之前和基线逐点一致。1680 步两边同时出现第一个成功（最大即时奖励：基线 49.49，HITS 99.49），从这一步起才开始分叉。
- **训练更快**：用 3 点平滑后的成功率，到达 0.1–0.85 各阈值的步数比基线少 3–15%，多数在 10–15%。4k–13.4k 步之间成功率平均高 7.4 个点。13440 步时成功率 0.88，基线到 0.88 用了 15600 步。0.9 是否 ≤ 14484 步未知，因为训练停在 13440 步。
- **但看不出效率提升**：在相同成功率下比较，回合平均长度基本一样（0.85–0.9 区间：37.3 vs 37.4 步），中段的 HITS 反而略长（0.6–0.7 区间：42.4 vs 39.6）。也就是说，加速体现在"更早学会成功"，而不是"成功得更快"。
- **乘子混淆成了主要嫌疑**：按成功回合数加权，η 的均值是 0.793，所以成功奖励平均被放大到 1.79 倍（pick_up 分量 2.12 vs 1.09）。而回合之间 η 的差异只有约 ±0.05，相当于 ±2.5 奖励。目前无法排除"加速只是成功奖励变大了"。
- **critic 正常**：解释方差 0.845 vs 0.80，value loss 更低。
- **配置对齐后 G1 的运气项通过**：ρ(L1, 截获后用时) ≈ −0.73，ρ(L1, η) ≈ −0.30，差值 0.43。两者仍然同号，共享误差的问题依然存在。接触回退降到 0.4%，滑移截断 2%。运气成分并不小。
- **η 不平稳**：均值在 0.75–0.83 之间漂移，η ≥ 0.8 的比例在 0.24–0.64 之间。t_e 时的 τ\*_hind 从 2.0 s 降到 1.65 s，T 变紧会把 η 往下拉。

**可选：成功奖励放大对照**（种子 44，13440 步，不改代码）。只用来解释 HITS-lite 的加速是否来自奖励尺度；完整 HITS 默认不改奖励，不需要它（§11.6）。把 YAML 复制一份，只把 `reward.scales.pick_up` 从 50.0 改成 89.65（= 50 × 1.793），不开 HITS：

```bash
SEED=44 RUN_NAME=pickup_scale_s44 bash DQ_high-level/train_teacher_ekf.sh --critic_time_obs --action_scaling normalized --reach_model new:mlp --margin_reward --reach_online --cfg_file data/cfg/DQ_teacher_pickup90.yaml --stop_after 13440
```

| 对照结果 | 结论 |
|---|---|
| 和 `hits_bonus_s44` 差不多（各阈值步数相差 ≤ 5%） | 加速来自成功奖励的尺度，与 η 无关 |
| 和基线差不多，HITS 明显更快 | η 的回合间差异确实有用 |
| 介于两者之间 | 两部分都有贡献 |

### 第 3 步：补种子 45（v3 起改为在完整 HITS 上做，见 §11.5）

```bash
SEED=45 RUN_NAME=ronline_nosgs_s45 bash DQ_high-level/train_teacher_ekf.sh --critic_time_obs --action_scaling normalized --reach_model new:mlp --margin_reward --reach_online --stop_after 18000
```

`ronline_nosgs_s45` 同时也是 R-online 的第二个种子，本来就需要。

**严格 eval**：取 `agent_10000.pt` 和 `agent_15000.pt`，每个 2000 回合。

```bash
cd /home/hehui/DQ_WBC/DQ_high-level && python eval_sgs_teacher.py --task B1Z1PickMulti --headless --sgs_mode disabled --checkpoint DQ_teacher/b1-pick-sugar-box-ekf/<run>/checkpoints/agent_15000.pt --eval_episodes 2000 --eval_output DQ_teacher/b1-pick-sugar-box-ekf/<run>/eval_15000.json
```

输出 json 中的 `hold_success_rate` 和 `success_time_mean_seconds` 就是要看的两个数，`t_only_s44/eval_10000_seed1001.json` 里已经有这两个字段。

**分支：机动场景**：
- 复制 `data/cfg/DQ_teacher.yaml`，在 `level03Motion` 中把 `driveDuration` 改为 [2, 4]，`stopProbability` 和 `reverseProbability` 都改为 0.15，用 `--cfg_file` 指定。
- 注意：只调高急停概率不够，必须同时缩短 `driveDuration`。急停和反转只在一个驾驶意图到期时才会抽签（`utils/table_motion.py:120-128`），而回合平均只有约 4–5 s。
- v3 起，这个分支不再是"运气太小"时的补救（第 2 步显示运气成分不小），而是论文里"机动程度的剂量-响应"实验（§13）。

### 训练曲线上看什么
- `SuccessRate / sugar_box`：达到 0.5、0.8、0.9 时各用了多少步；
- `Episode / Total timesteps (mean)`：回合平均长度。**要在相同成功率下比较**，否则成功率高本身就会让平均长度变短；
- `Value / Explained variance` 是否明显低于 R。

---

## 6. HITS-lite 的判定标准

| 结论 | 条件（两个种子都要满足） | 下一步 |
|---|---|---|
| **有效** | 到达 0.9 训练成功率的步数比同种子的 R 少 ≥ 15%；**或者**严格 eval 的 `success_time_mean_seconds` 短 ≥ 10%，且 `hold_success_rate` 下降不超过 2 个点；并且没有任何一个种子两项都变差 | 进入第二部分 |
| **无效** | 两项指标在两个种子上的变化都在 ±5% 以内 | 效率奖励这一半不成立，直接试完整 HITS（第二部分） |
| **有害** | 严格 eval 成功率下降超过 3 个点，或者 critic 解释方差崩溃 | 把 λ 降到 0.5 再试；仍然有害就停止 |
| **不确定** | 两个种子方向不一致，或者效果在 5%–15% 之间 | 补种子再判断 |

**当前状态（2026-11-30）**：单种子显示学习更快，但相同成功率下回合没有变短，乘子混淆未排除。决定直接实现完整 HITS（第二部分）。

---

## 7. 快速验证能说明什么、不能说明什么

**能说明**：在 R-online 之上，加一个与 T 有关的成功奖励乘子，学习速度会不会变。第 1–2 步的统计还给出了运气成分大小的直接证据（ρ(L1, 用时) ≈ −0.73）。

**不能说明**：
1. **收益是否来自效率本身**：乘子同时放大了成功奖励（§5 第 2 步）。
2. **收益是否来自运气校正**：η 的比值形式会把运气反向带回来（§9.1）。
3. **自模仿回放的作用**。
4. **在多个种子上是否稳健**。

---

# 第二部分：完整 HITS（v3，已实现，待训练验证）

## 8. HITS-lite 给完整设计带来的约束

| # | HITS-lite 的发现 | 对完整设计的约束 |
|---|---|---|
| L1 | ×(1+η) 平均把成功奖励放大 1.79 倍；相同成功率下回合长度没变 | 默认**不改任务奖励**。效率只决定"模仿什么、模仿多重"。去均值的奖励乘子只作为可选变体（§9.5） |
| L2 | ρ(L1, η) 与 ρ(L1, 用时) 同号：运气好的回合 η 反而低 | η = 1 − R/D，分母 D 是带运气的实际用时。改用**加法形式的后见遗憾 R**（§9.1） |
| L3 | t_e 几乎就是重置时刻 | 不依赖"接近段 / 接触段"的分工：从 t_e 起逐步记账，t_e 等不等于 0 都成立 |
| L4 | T 变紧使 η 漂移（t_e 时的 τ\*_hind 从 2.0 s 降到 1.65 s） | 分数只在同一个 T 下比较：存档定期用当前 T 重打分（§9.2） |
| L5 | L1 与 η 共用 τ\*_hind，运气检验有偏 | 运气检验改用不经过 T 的外生量 L_exo（§11.2） |
| L6 | 8192 个环境每步有约 80–220 个成功 | 存档必须有长记忆（每格保留历史最好的 K 条），否则回放只是对近期数据重新加权 |
| L7 | TSILPPO 强制使用冻结的观测归一化和另一套价值、奖励归一化（`utils/tsil_ppo.py:101-117`），与基线 PPO 不同 | 在基线 PPO 上直接加回放项（HITSPPO）。回放系数为 0 时与基线逐位一致，省掉"TSILPPO 空跑"对照 |

v2 第二部分的设计（比值形式的逐步效率、按接触时情形分 768 格、critic 专用块、套用 TSILPPO）全部由本部分替代。

---

## 9. 方法定义

### 9.1 可达截获时刻与后见遗憾

对接触起点之后、截获之前的每一步（t_e ≤ t ≤ t_c），定义**后见可达截获时刻**：

$$
A_t = \mathrm{time}(t) + \tau^{hind}_t
$$

含义：如果从 s_t 起按自己的能力 T 最优地走，沿这一次实际的小车轨迹，最早在什么时刻能截到。τ\*_hind 的定义与 HITS-lite 相同（§3.4，含截断，并且不超过实际截获用时），所以 A_{t_c} = time(t_c)。

**逐步遗憾**（窗口 k 步，默认 k = 3，约 0.45 s）：

$$
\rho_t = A_{t'} - A_t,\qquad t' = \min(t + k,\ t_c)
$$

最优的一步不会推迟可达截获时刻（ρ_t = 0）；原地不动或走错方向会推迟它（ρ_t > 0）。用 3 步而不是 1 步，是因为单步只有约 0.15 s，而 T 在 0.5–1 s 标签区间的误差约 0.15 s。

**逐步进度**（用作回放权重）：

$$
p_t = \mathrm{clip}\Big(1 - \frac{\rho_t}{\mathrm{time}(t') - \mathrm{time}(t)},\ 0,\ 1\Big)
$$

p_t = 1 表示这段时间全部转化成了截获进度。
- **截获之后**（t_c ≤ t < t_succ）：p_t = clip(ĉ / (time(t_succ) − time(t_c)), 0, 1)，同一回合内是常数；ĉ 同 §3.5。
- **接触起点之前**（t < t_e）：p_t = 1，即中性。这一段交给 R-online；在 Level03 里这一段几乎为空。

**回合遗憾**（存档排序用）：

$$
R = \underbrace{\mathrm{time}(t_c) - \mathrm{time}(t_e) - \tau^{hind}_{t_e}}_{\text{截获前}}
  + \underbrace{\mathrm{time}(t_{succ}) - \mathrm{time}(t_c) - \hat c}_{\text{截获后}}
  = \big(\mathrm{time}(t_{succ}) - \mathrm{time}(t_e)\big) - \big(\tau^{hind}_{t_e} + \hat c\big)
$$

**性质**：
- 截获前那一段等于逐步遗憾的伸缩和（窗口不重叠时精确相等）。回合排序和逐步权重因此是一致的。
- **与 η 的关系**：η = min(1 − R/D, 1)，其中 D = time(t_succ) − time(t_e) 是实际用时。D 本身含运气：遗憾相同时，车开过来的回合 D 短，η 就低。这正是第 1、2 步看到的 ρ(L1, η) < 0。R 不除以 D，所以没有这个问题。
- 如果 T 是真实的最短到达时间，任何动作都有 ρ_t ≥ 0，当且仅当这一步后见最优时取 0。小车轨迹只决定哪一步是最优的，不进入遗憾的大小（§12 命题 3）。
- 实际的 T 是策略自身用时的 0.1 expectile，所以 R 衡量的是"相对自己最好的那 10% 表现损失了多少时间"。这个标杆会随策略变强而变严格。

**入档资格**（不满足的成功回合只记日志，不入档）：
- 没有因滑移或碰撞截断（第 2 步约 2%），也没有用到接触回退（约 0.4%）：这两类回合里机器人已经影响了物体的运动，后见轨迹不再是外生的。
- 找到了 t_e。
- 用**未截断**的 τ\*_hind 计算的截获前遗憾 ≥ −0.3 s。比 T 认为可能的还快 0.3 s 以上，说明 T 在这个回合上高估了，分数不可信（预计 < 1%，记日志）。
  - 必须用未截断的值：τ\*_hind 被截到不超过实际截获用时之后，截获前遗憾恒 ≥ 0，T 的高估会被藏起来，这类回合反而显得最高效（赢家诅咒）。

### 9.2 存档：格子 × top-K，按遗憾排序

TSIL 按配置编号存档，而 Level03 普通重置下配置不会重复。HITS 改为按回合的初始条件分格。因为 R 已经去掉了运气，**格子只负责覆盖和多样性，不负责公平比较**。

**格子键**（全部来自记录下来的轨迹，属于特权信息，只在训练中使用）：

| 维度 | 定义 | 分档 |
|---|---|---|
| d0 | 重置时底盘到物体的水平距离 | 2 档（分位数） |
| β0 | 重置时物体在底盘朝向坐标系中的方位角 | 4 档（前、左、后、右各 90°） |
| u_r | 前 1.0 s 内桌子实际平均速度在"底盘→物体"方向上的分量（负值表示迎面而来） | 3 档（分位数） |
| u_t | 同一速度的切向分量大小 | 2 档（分位数） |

合计 48 格，每格保留 R 最小的 K = 16 条，最多 768 条轨迹。
- **分位数边界**：用前 4096 个有资格的成功回合估计，然后冻结。某一维的取值范围小于 5 cm（角度小于 10°）时只用 1 档。普通重置的 d0 可能几乎是常数（待核实）。
- 如果 1.0 s 之内已经截断，就用截断之前的部分计算 u_r 和 u_t。

**入档**：成功回合落入格 c。格未满时直接入档；格已满时，只有 R 严格小于格内最大值才替换那一条。已在档内的轨迹不搬动，照搬 `utils/tsil_replay_gpu.py` 的固定槽位做法（`:206-273`）。

**重打分**：每 10 次 PPO 更新（240 个环境步），用当前的 T̂（EMA target）对全部存档轨迹重算 τ\*_hind、A_t、ρ_t、p_t 和 R，以及塑形修正需要的 Φ_cur（§9.3）。
- 重打分只更新分数，不淘汰。新轨迹入档时，和更新后的分数比较。
- 这相当于 TSIL"D 不断收紧"的连续版本。

**消融开关 cell-TSIL**（第三部分要用）：`rank = time` 时按实际用时排序，回放效率取 TSIL 的形式 1 + min(格内最快用时 / 本条用时, 1)，等于"把 TSIL 原样搬到格子上"。它和 HITS 只差"是否去掉运气"，是论文里最关键的对照。

### 9.3 回放目标：回报和塑形修正

存档轨迹有 n 个转移，最后一个转移（j = n − 1）是成功的那一步。回放回报为：

$$
G_t = \sum_{j=t}^{n-1}\gamma^{\,j-t}\big(r^{fix}_j + g\,r^{cmd}_j\big) + \gamma^{\,n-1-t}R_{succ} - w_\Phi\,\Phi_{cur}(s_t)
$$

- **r^fix**：除 pick_up、command_reward、margin_shaping 以外所有奖励项之和（已乘各自系数）。注意 TSIL 的 `tsil_reward_fixed` 包含了 margin_shaping（`envs/b1z1_base.py:1694`），HITS 要把它也排除在外。
- **r^cmd**：未门控的 command_reward，仿照 TSIL 的 `tsil_reward_command_raw`。g 是当前的门控（`global_step_counter ≥ train_reward_strict`，`envs/b1z1_pickmulti.py:138`）。
- **R_succ** = 50 × m。默认 m = 1，即不改奖励；用 §9.5 的变体时，m 按当前分数重算。
- **塑形项**：势函数塑形是 γΦ(s') − Φ(s)，终止时 Φ = 0（`utils/margin_task.py:385-395`）。所以从 t 起塑形项的折扣和精确等于 −Φ(s_t)。
  - 用当前的 T 重算 Φ_cur(s_t)：已抬起时为 1，否则为 1 − τ\*_priv,cur(s_t) / max_time（`margin_task.py:367-383`）。
  - τ\*_priv 用存档里的物体位姿、桌子位姿和速度指令（`_margin_table_twist` 的输出，`margin_task.py:166-183`），经 `planar_carrier_future` 重建（`margin_task.py:185-189`）。
  - w_Φ = `reward.scales.margin_shaping`，使用 `--margin_reward` 时为 1.0；不用 margin 塑形时 w_Φ = 0，这一项自然消失（回放不强制要求 `--margin_reward`）。
- **单位**：`only_positive_rewards` 为 False（`data/cfg/DQ_teacher.yaml:314`），奖励就是各项直接相加，上面的分解是精确的。G 用 PPO 当前的 value preprocessor 归一化（`train=False`），和在线回报处于同一单位（`third_party/skrl/skrl/agents/torch/ppo/ppo.py:382-383`）。

### 9.4 回放损失和采样

沿用 TSIL 作者的 `positive_gap_losses`（`utils/tsil_ppo.py:24-41`）。效率从"每条轨迹一个标量"变成"每个转移一个"。σ_w 在每个回放块（约 4 千个样本，与一个在线 minibatch 配对）内计算，即作者原版的单批形式；TSILPPO 的"两遍累积、整个逻辑批共用 σ_w"是为显存分块设计的，这里一个回放块一次就能算完，不需要：

$$
\mathcal L_{rep} = c_a\Big[-\frac{1}{B}\sum_i \min\Big(\frac{[\hat G_i - V(s_i)]_+\,(1 + p_i)}{\sigma_w},\ 1\Big)\log\pi(a_i\mid s_i)\Big]
 + c_a c_v\,\frac{1}{2B}\sum_i [\hat G_i - V(s_i)]_+^2
$$

c_a = 0.05，c_v = 0.05（TSIL 的默认值）；σ_w 是整批正权重的标准差。

- **采样**：每次 PPO 更新开始时（GAE 之后、epoch 之前），对全部存档转移计算 gap = [Ĝ − V]₊。每条轨迹按 gap 无放回地取至多 32 个，用指数竞赛实现（同 `tsil_replay_gpu.py:370-377`）。
  - 最多 768 × 32 ≈ 2.5 万个样本。每个 epoch 分成 6 份，与 6 个在线 minibatch 一一配对（同 `tsil_ppo.py:355-375`）。在线 minibatch 是 32768，回放约占 1/8。
- **独立的随机数**：采样使用单独的 `torch.Generator`。这样回放系数为 0 时，训练与基线逐位一致（§11.1 的回归检查）。
- **预热**：存档 ≥ 256 条轨迹之后才开始回放。
- **观测归一化**：存档存原始观测，使用时经过当前的 RunningStandardScaler（`train=False`）。不需要 TSIL 的冻结归一化，那是为了重标定 deadline 通道，HITS 没有这个通道。
- **KL 调度**：KLAdaptiveRL 仍然只看在线 minibatch 的 KL（`ppo.py:458-462`），不变。

### 9.5 可选变体：去均值的效率奖励（HITS-R）

如果想让效率也进入优化目标本身，就用去均值、无量纲的乘子。它平均不改变成功奖励的尺度：

$$
m = 1 + \lambda\,\mathrm{clip}\Big(\frac{\mu_R - R}{\max(\sigma_R,\ 0.05)},\ -2,\ 2\Big),\qquad \lambda = 0.25
$$

- μ_R、σ_R 取最近 4096 个有资格成功回合的遗憾。m ∈ [0.5, 1.5]，均值约为 1。没有资格的成功回合取 m = 1。
- 这只是变体，不是默认。只在主实验有效之后作为消融。

### 9.6 有意不做的事

| 不做 | 原因 |
|---|---|
| critic 专用块（v2 的 §8.5） | 默认不改奖励，critic 的目标没变。HITS-R 的乘子依赖未来的小车轨迹，加观测块也预测不了 |
| 存档年龄上限 | SIL 的 [G − V]₊ 会自动忽略已经不比当前价值好的旧轨迹。只在日志里记录存档的平均年龄 |
| 用存档轨迹训练 T | T 已经用所有回合的后见标签在线训练 |
| 在 gap 上做运气校正 | G − V 本身仍然带运气（车开过来的回合 G 高）。权重中的 (1 + p) 和存档排序已经去掉了运气，gap 只作为"比当前价值好"的门槛。如果日志显示回放偏向迎面而来的回合，再把 actor 权重改成 1[G > V]·(1 + p)（§14） |

---

## 10. 实现设计（约 1100 行，含测试约 250 行）

### 10.1 已核对的时序
- **训练循环**：`env.step` → `agent.record_transition` → `agent.post_interaction`（每 24 步做一次 PPO 更新）→ `env.reset`（`third_party/skrl/skrl/trainers/torch/sequential.py:98-125`）。记录和更新时，结束回合的数据都还没有被重置覆盖。
- **一个高层步内**：`post_physics_step` 先调 `_margin_step_update`（HITS 在这里记录 s_{t+1}，`envs/b1z1_pickmulti.py:916`），再依次 `check_termination`、`compute_reward`、`_compute_observations`（`envs/b1z1_base.py:2297-2311`）。
- **历史帧**：重置时 `ObservationHistory` 用第一帧填满所有历史帧（`utils/observation_history.py:13-27`）。所以存档只存最新一帧，也能精确重建 4 帧堆叠的观测。
- **动作**：PPO memory 中存的是策略的采样值，env 内部再裁剪（`envs/b1z1_base.py:1990`）。SIL 的 log π 必须用采样值。`near_goal_stop` 会替换动作（`envs/b1z1_pickmulti.py:1051-1056`），默认关闭；HITS 回放要与它互斥。

### 10.2 数据流和行对齐

**行的约定**：第 j 行是走了 j 个高层步之后的状态，第 0 行是重置后的状态。转移 j = (o_j, a_j, r_j)：在 o_j 下采取 a_j，在第 j + 1 步得到 r_j。如果成功发生在第 n 步，那么转移 n − 1 是终止转移，轨迹有 n 个转移和 n + 1 行状态。

| 一侧 | 拥有 | 每步做什么 | 成功时做什么 |
|---|---|---|---|
| **环境**（sim device） | `HITSEvaluator` 的 T 数据环形缓冲（已有；加 3 维桌子速度指令和 1 维剩余时间） | `_update_margins` 末尾记录第 j + 1 行（已有）。在 `step` 末尾发布 `extras["hits"]`：行号 j、episode 编号、r^fix、r^cmd、门控、成功掩码。仿照 `_record_tsil_transition`（`envs/b1z1_pickmulti.py:120-138`），一律发布拷贝 | 在 `_reward_pick_up` 中（已有调用点）算 τ\*_hind、A、ρ、p、R、资格、格子特征和 L_exo。把这些环境的 T 数据行连同结果打包成拷贝，放进 `extras["hits"]["packet"]` |
| **学习者**（rl device） | `HITSReplay`：观测 / 动作 / 奖励的环形缓冲，以及存档 | `HITSPPO.record_transition` 把转移 j 的观测（去掉静态前缀的最新一帧）、动作、r^fix、r^cmd 写进第 j 行 | 把学习者缓冲的第 0…n−1 行和 packet 中的 T 数据拼成一条轨迹，按 §9.2 入档 |
| **学习者** | `HITSPPO` | — | 每次更新：重打分（每 10 次一次）→ 采样 → 与 PPO 的损失一起反传 |

HITSPPO 通过 `hits_env` 引用（仿照 TSILPPO 的 `tsil_env`）调用环境的 T（`_margin_query_model()`）和几何函数，用于重打分。

### 10.3 文件清单

| 文件 | 改动 | 行数 |
|---|---|---|
| `utils/hits.py` | `HITSEvaluator.evaluate` 保留每行的 τ\*_hind，新增 A、ρ、p、R、资格、格子特征、L_exo 和 packet。记录桌子速度指令与剩余时间。新增无状态函数 `hindsight_scores(...)`，环境侧的首次打分和学习者侧的重打分共用它 | ~150 |
| **新增 `utils/hits_replay.py`** | `HITSReplay`：学习者环形缓冲（静态前缀只存一份，运行时用 `torch.equal` 校验，不是静态的就退回存整帧）；格子边界的估计和冻结；固定槽位存档和入档；重打分；Φ_cur 重算；`prepare()` 负责回报、gap 筛选、指数竞赛采样和 4 帧堆叠的重建 | ~350 |
| **新增 `utils/hits_ppo.py`** | `HITSPPO(PPO)`：`record_transition` 调用 replay；`_update` 复制 vendored 的 `ppo.py:313` 起的 `_update`，在每个 minibatch 的 backward 之前加入回放项（两遍累积照搬 `tsil_ppo.py:210-259`）；独立的 Generator；回放日志 | ~200 |
| `utils/margin_task.py` | `_hits_record` 增加桌子速度指令和剩余时间；新增"对任意记录行计算 τ\*_priv"的函数（复用 `_margin_times`、`interception_margin`、`intercept_time`），供 Φ_cur 使用 | ~60 |
| `envs/b1z1_base.py` | `compute_reward` 中累加 r^fix（排除 pick_up、command_reward、margin_shaping）和 r^cmd，仿照 `tsil_reward_fixed`（`:1680-1712`） | ~15 |
| `envs/b1z1_pickmulti.py` | `step` 末尾发布 `extras["hits"]`；与 `near_goal_stop` 的互斥检查 | ~30 |
| `envs/reward_vec_task.py` | `_reward_pick_up`：`hitsBonus` 新增 `centered`（§9.5） | ~15 |
| `utils/config.py`、`data/cfg/DQ_teacher.yaml`、`train_multistate_DQ_teacher.py` | 新配置项与命令行（§10.5）；`hits = replay` 时使用 HITSPPO（`train_multistate_DQ_teacher.py:556-565`） | ~70 |
| `tests/test_hits.py`（扩充）和新增的 `tests/test_hits_replay.py` | 见 §10.7 | ~250 |

### 10.4 显存和计算量

从 checkpoint 读出：单帧观测 1285 维，4 帧堆叠为 5140（`state_preprocessor`）。前 1024 维是 GFM 的物体特征（`feature_encoder` 的输入宽度），单物体任务上应当是静态的（待运行时校验）。

| 项 | 估算 |
|---|---|
| 学习者环形缓冲 | 8192 × 100 × (261 + 9 + 2) × 4 B ≈ 0.89 GB |
| 环境侧 T 数据缓冲（已有） | 约 0.2 GB，加 4 维后约 0.22 GB |
| 存档 | 768 × 101 × (272 + 64) × 4 B ≈ 0.10 GB |
| 每步的 packet | 约 200 个成功 × 101 × 64 × 4 B ≈ 5 MB，用完即弃 |
| 重打分（每 10 次更新一次） | τ\*_hind：768 × 约 30 行 × 480 次查询 ≈ 1.1×10⁷；Φ_cur：768 × 101 × 480 ≈ 3.7×10⁷。摊到每个环境步约 2×10⁵ 次，而 R-online 每步约 3.9×10⁶ 次 |
| 回放反传 | 每次更新至多约 2.5 万个样本 × 5 个 epoch，约为 PPO 反传量的 1/8 |

如果前缀不是静态的，学习者缓冲会变成 8192 × 100 × 1296 × 4 B ≈ 4.2 GB，需要先确认显存够不够。

### 10.5 配置和命令行

已有的 `hits*` 配置项保持不变。新增：

| YAML（`env.margin`） | 命令行 | 默认 | 含义 |
|---|---|---|---|
| `hits` | `--hits {off,log,bonus,replay}` | off | 新增 replay，即完整 HITS（包含 log 的全部统计） |
| `hitsBonus` | `--hits_bonus {none,ratio,centered}` | bonus 模式为 ratio，其余为 none | ratio 是 HITS-lite 的 ×(1+λη)；centered 见 §9.5 |
| `hitsReplayCoef` | `--hits_replay_coef` | 0.05 | c_a；设为 0 用于回归检查 |
| `hitsReplayValueCoef` | — | 0.05 | c_v |
| `hitsRank` | `--hits_rank {regret,time}` | regret | time 是 cell-TSIL 消融 |
| `hitsStepWeight` | `--hits_step_weight {progress,trajectory}` | progress | trajectory 表示每条轨迹一个效率值（cell-TSIL 使用） |
| `hitsProgressWindow` | — | 3 | k |
| `hitsCells` | — | [2, 4, 3, 2] | d0、β0、u_r、u_t 的档数 |
| `hitsTopK` | — | 16 | 每格保留的条数 |
| `hitsRescoreInterval` | — | 10 | 每多少次 PPO 更新重打分一次 |
| `hitsSamplesPerTrajectory` | — | 32 | |
| `hitsReplayWarmup` | — | 256 | 开始回放前存档至少要有的条数 |
| `hitsBinEstimate` | — | 4096 | 估计格子边界用的成功回合数 |
| `hitsNegativeRegretTolerance` | — | 0.3 | 秒 |
| `hitsCenteredScale` | — | 0.25 | §9.5 的 λ，必须在 (0, 0.5) 内，保证乘子为正 |
| `hitsLuckHorizon` | — | 1.0 | 秒，L_exo 的外推时距（§11.2） |
| `hitsCellHorizon` | — | 1.0 | 秒，格子键中桌子平均速度的时间窗（§9.2） |

`hitsBonus` 的默认值是 `auto`：bonus 模式解析为 ratio，其余模式解析为 none；解析后的值写进 run 的 YAML。命令行给了 `--hits` 而没给 `--hits_bonus` 时，会按新的模式重新解析。

校验规则：replay 需要 `--reach_model`，并要求 `only_positive_rewards = False`；开了 margin 塑形时势函数必须是 intercept；与 TSIL 和 `near_goal_stop` 互斥。log 模式不允许改奖励的 `hitsBonus`。

### 10.6 日志
- `HITS / regret mean`、`regret p25`、`regret p75`、`progress mean`；
- `HITS / eligible fraction`，以及按原因拆分的 `ineligible censored / fallback / negative regret fraction`；
- `HITS / spearman(L_exo, time)`、`spearman(L_exo, regret)`、`spearman(L_exo, eta)`（运气检验，§11.2）；
- `HITS Archive / trajectories`、`cells filled`、`regret mean`（与总体对比）、`age mean (updates)`、`rescore shift mean (s)`（重打分前后 |ΔR| 的均值）、`u_r mean`（与总体对比，看是否偏向迎面而来的回合）；
- `HITS Replay / transitions`、`positive fraction`、`policy loss`、`value loss`、`logp change`。最后一项照搬 TSIL 的 Reference：同一批存档动作在更新前后的 log π 变化。

### 10.7 测试（实现时必须先通过）
1. 恒速物体，末端按最优路线移动：每步 ρ ≈ 0；末端原地停 k 步：ρ ≈ kΔt。
2. **运气中性**：同样"按最优路线移动"的机器人，分别面对迎面而来和远离的小车。两种情况下 R 都约为 0，但 η 不同。这是 §9.1 修正的直接证据。
3. 不重叠窗口的 ρ 之和等于截获前遗憾。
4. 塑形修正：在 FakeEnv 上逐步累加 margin_shaping 的折扣和，等于 −Φ(s_t)；T 不变时，Φ_cur 与环境当时算出的 Φ 一致。
5. 4 帧堆叠的重建：在跨越多次重置的若干回合中，重建结果与 `ObservationHistory` 的输出逐位相同。
6. 行对齐：给定已知的动作序列，存档中的动作行、奖励行与实际一一对应。
7. 存档：格内 top-K、严格替换、槽位不搬动；重打分会改变排序但不淘汰；rank = time 时按用时排序。
8. `prepare()` 不改变全局随机数状态；回放系数为 0 时，一次 HITSPPO 更新与一次 PPO 更新逐位一致。
9. 配置校验：replay 需要 reach model 和 margin reward；与 TSIL、`near_goal_stop` 互斥。

**运行时检查**（训练的前 3 次更新）：从学习者缓冲重建的堆叠观测和动作，与 PPO memory 中对应的 states、actions 抽样比对，不一致就报错。

### 10.8 实现顺序
1. 环境侧：遗憾、L_exo 和 packet。先用 `--hits log` 跑 2k 步冒烟，确认日志正常。
2. 学习者侧：缓冲和存档，暂不加损失。
3. HITSPPO 和回放损失。
4. 测试 1–9。
5. §11 的 V1。

### 10.9 实现状态（2026-11-30，未提交）

| 文件 | 内容 |
|---|---|
| `utils/hits.py` | 新增 `hindsight_scores`、`privileged_intercept_times`、`exogenous_luck`、`cell_features`、轨迹打包（`track_widths`、`unpack_track`）；evaluator 记录桌子速度指令和偏航，成功时算遗憾、进度、资格、L_exo，replay 模式下生成 packet |
| `utils/margin_task.py` | `_hits_record` 记录速度指令；`_hits_pick_up_efficiency` 存 η、去均值乘子和 packet；新增 `_hits_reward_multiplier`、`_record_hits_transition` |
| **新增 `utils/hits_replay.py`** | `HITSReplay`：环形缓冲（静态前缀只存一份）、格子存档、重打分、Φ_cur、`prepare` |
| **新增 `utils/hits_ppo.py`** | `HITSPPO`：vendored PPO 的 `_update` 加回放项；独立 Generator；日志 |
| `envs/b1z1_base.py`、`envs/reward_vec_task.py`、`envs/b1z1_pickmulti.py` | r^fix、r^cmd 的分解；`hitsBonus` 的乘子；`step` 末尾发布 `extras["hits"]` |
| `utils/config.py`、`data/cfg/DQ_teacher.yaml`、`train_multistate_DQ_teacher.py` | 配置项与命令行（§10.5）；`--hits replay` 时使用 HITSPPO |
| 测试 | `tests/test_hits.py` 新增 2 个配置测试；新增 `tests/test_hits_replay.py`（16 个）、`tests/test_hits_ppo.py`（3 个） |

**测试结果**：在 CPU 版 torch 2.4.1 上，HITS 相关的 35 个测试全部通过。整个 tests 目录与 HEAD 相比失败集合相同：3 个失败和 9 个导入错误在 HEAD 上同样存在，原因是缺 isaacgym、scipy、imageio，以及两个与 HITS 无关的旧问题。覆盖了 §10.7 的 1–9 项，其中：
- 行对齐、4 帧堆叠重建、动作和奖励逐行一致；
- Φ_cur 与环境当时的 Φ 一致（误差 < 1e-5），回放回报等于"未塑形回报 − Φ"；
- T 不变时重打分不改变任何分数；
- `prepare` 不动全局随机数；
- **回放系数为 0 时，训练过程中照常记录、入档、重打分，参数与 PPO 逐位相同**；系数 > 0 时回放生效并写日志。

**没有覆盖的**：Isaac Gym 中的真实环境（`compute_reward` 的分解、`step` 的发布顺序）。这一项由 V1 检查：2400 步内所有指标应与基线逐位一致。

**运行测试**：

```bash
cd /home/hehui/DQ_WBC/DQ_high-level && PYTHONPATH=tests python -m unittest test_hits test_hits_replay test_hits_ppo -v
```

---

## 11. 验证计划（实现后，约 4 次运行，约 15 GPU 小时）

所有命令都带 `--critic_time_obs --action_scaling normalized`，并与 `ronline_nosgs_1129_s44` 比较（§5 开头的注意事项）。耗时按实测的每步约 0.74 s 估算。

### 11.1 V1：回归检查（种子 44，2400 步，约 30 分钟）

```bash
SEED=44 RUN_NAME=hits_replay0_s44 bash DQ_high-level/train_teacher_ekf.sh --critic_time_obs --action_scaling normalized --reach_model new:mlp --margin_reward --reach_online --hits replay --hits_replay_coef 0 --stop_after 2400
```

默认不改奖励，采样用独立的随机数，所以 2400 步之内**所有**指标都应与基线逐位一致，包括 1680 步第一个成功之后。这比 HITS-lite 的检查更严格。

### 11.2 运气检验 G1'（从 V2 的日志读）

**L_exo**：从 t_e 起，按 t_e 时刻的桌子速度指令把物体恒速外推 1.0 s，得到预测位置 p̂，与实际位置相减，再投影到 t_e 时"底盘→物体"的单位向量 û 上：

$$
L_{exo} = \big(\hat p(t_e + 1\,\mathrm{s}) - p(t_e + 1\,\mathrm{s})\big)\cdot \hat u
$$

正值表示物体实际比外推更靠近机器人，即运气好。它只用记录下来的物体轨迹，不经过 T。1.0 s 之内被截断的回合不参与统计。

| 检查项 | 通过条件 |
|---|---|
| 运气确实存在 | \|ρ(L_exo, 用时)\| ≥ 0.2，用时 = time(t_succ) − time(t_e) |
| 遗憾去掉了运气 | \|ρ(L_exo, R)\| ≤ 0.15，并且 \|ρ(L_exo, 用时)\| − \|ρ(L_exo, R)\| ≥ 0.1 |
| 存档没有偏向某种运气 | 存档中 u_r 的均值与总体相差不超过总体标准差的 0.25 倍 |

第二项不通过，说明 T 的误差太大或遗憾的定义有问题。回放仍然可以跑，但论文"去掉运气"的论点不成立。

### 11.3 V2：主实验（种子 44，18k 步，约 3.7 小时）

```bash
SEED=44 RUN_NAME=hits_full_s44 bash DQ_high-level/train_teacher_ekf.sh --critic_time_obs --action_scaling normalized --reach_model new:mlp --margin_reward --reach_online --hits replay --stop_after 18000
```

### 11.4 V3：cell-TSIL 消融（种子 44，18k 步，约 3.7 小时；只在 V2 有效时跑）

```bash
SEED=44 RUN_NAME=cell_tsil_s44 bash DQ_high-level/train_teacher_ekf.sh --critic_time_obs --action_scaling normalized --reach_model new:mlp --margin_reward --reach_online --hits replay --hits_rank time --hits_step_weight trajectory --stop_after 18000
```

### 11.5 V4：种子 45（约 7.4 小时，两次运行可以并行）
- `ronline_nosgs_s45`（命令见 §5 第 3 步）；
- `hits_full_s45`（V2 的命令改成 `SEED=45`）；
- V3 与 V2 有明显区别时，再加 `cell_tsil_s45`。

每次运行都对 `agent_10000.pt` 和 `agent_15000.pt` 做严格 eval（命令见 §5 第 3 步）。

### 11.6 看什么、怎么判定

三个指标：
1. 到达 0.9 训练成功率的步数（基线是 17040 步）；
2. **相同成功率下的回合长度**。HITS 的机制是效率，这一项必须变短，否则加速与效率无关（§5 第 2 步的教训）；
3. 严格 eval 的 `success_time_mean_seconds` 和 `hold_success_rate`。

| 结论 | 条件（两个种子） | 下一步 |
|---|---|---|
| **有效** | 指标 3 的成功用时短 ≥ 8%，且成功率下降 ≤ 2 个点；或者指标 1 快 ≥ 15%。同时指标 2 变短 | 做 V3，进入第三部分 |
| **有效，但与运气校正无关** | V2 有效，但 V3 与 V2 相差 ≤ 5% | 收益来自"格子 + 自模仿"本身。论文重心改为"无重复配置下的时间自模仿"，运气校正降为分析 |
| **无效** | 三个指标都在 ±5% 以内 | 先看 `HITS Replay / logp change` 和存档年龄。如果回放根本没起作用（logp 几乎不变），把 c_a 提到 0.1 再试一次；否则停止 HITS |
| **有害** | 严格 eval 成功率下降超过 3 个点，或者解释方差明显下降 | 把 c_a 降到 0.02 再试；仍然有害就停止 |
| **不确定** | 两个种子方向不一致，或者效果在 5%–15% 之间 | 补种子 46 |

**关于 `pickup_scale_s44`**：完整 HITS 默认不改奖励，所以解释它的结果不需要这个对照。这个对照只回答"HITS-lite 的加速是不是来自奖励尺度"，可以不跑。如果跑了，并且放大奖励本身就有效，那是一个独立的发现，所有方法都应该在新的尺度上重新比较。

---

# 第三部分：理论、论文与风险

## 12. 与 R-online 的耦合，以及理论要点

**耦合**：
- **T → HITS**：A_t 和遗憾都由 T 定义。没有 T，时间目标在不重复的任务上没有定义（TSIL 的配置表），或者会被运气带偏（按用时排序）。
- **R-online → HITS**：HITS 只能从成功中学习，开局要靠 R-online。
- **HITS → T**：策略越快，后见标签越短，T 越紧，遗憾的标杆也越严格。
- **同一个 T 的三种用法**：正向塑形（τ\*_priv）、反向记账（τ\*_hind）、回放中的塑形修正（Φ_cur）。
- **偏差互补**：见 §1.3。

**理论要点**（作为命题撰写；近似的地方要明确写成近似）：
1. **塑形修正是精确的**：终止时 Φ = 0，塑形项的折扣和是伸缩和，等于 −Φ(s_t)。所以用当前的 T 回放旧轨迹不会引入偏差。
2. **遗憾可分解**：R 的截获前部分等于逐步遗憾之和（窗口不重叠时精确相等），所以回合排序和逐步权重是一致的。
3. **后见优势**：若 T 是真实的最短到达时间（满足三角不等式），则对任意小车轨迹 ξ 都有 ρ_t ≥ 0，并且只有后见最优的一步取 0。ξ 只决定哪一步是最优的，不进入遗憾的大小。
   - 这是 Exo-MDP 后见学习（Sinclair et al. 2023）在"时间"单位下的形式，T 扮演内生模型的角色。
   - 比值 η = 1 − R/D 因为除以了带运气的 D，失去了这个性质；第 1、2 步的数据与此一致。
4. **优化目标不变**：默认不改奖励，HITS 只改变"模仿哪些数据、模仿多重"。回放项是 SIL 的下界形式（Oh et al. 2018），权重在 [1, 2] 之内，与 TSIL 相同。势函数塑形部分保持策略不变性。
5. **近似和局限**（必须写明）：
   - T 是策略自身用时的 0.1 expectile，不是最优时间，三角不等式只近似成立。
   - 格内取 top-K 有"赢家诅咒"：被 T 高估的回合看起来最高效。靠重打分和剔除负遗憾来缓解。
   - G − V 本身仍然带运气。

## 13. 论文需要的实验
1. **R-online 的前提**：3 个种子；距离势函数对照；"不搜索"对照（只算 τ\* = min T(s, g(t))）。
2. **主表**（Level03，3 个种子）：
   - R
   - R + HITS
   - R + cell-TSIL（按用时排序）
   - R + HITS(η)（比值形式的逐步效率）
   - R + SIL（按回报排序，无效率权重）
   - R + HITS-causal（用 τ\*_priv 代替 τ\*_hind 计算遗憾）
   - R + HITS-analytic（解析 T）
3. **运气分析**：ρ(L_exo, ·) 三列（用时、η、R），以及存档的 u_r 分布。
4. **HITS-lite 作为负面结果写进分析**：效率进奖励会改变奖励尺度，比值形式会反转运气。
5. **机动场景**（急停、反转、人来开车）：预测机动越多，R 越吃力，cell-TSIL 越偏向走运的回合，HITS 的优势越大。
6. **公平 kNN**：TSIL 的描述子（`utils/tsil.py:45-80`，`geometry_descriptors`）不含速度，小车方向又是在重置后第一步才抽取的（`utils/table_motion.py:116-118`）。在描述子里加上小车方向和巡航油门之后，可以作为 cell-TSIL 的另一种实现。
7. **DQ-Bench 指标**：GSR、OSSR、TSC，再加"限定时间内的成功率"，在 L1–L3 上和 DQ-Net 对比。
8. **真机**：在 B1+Z1 上直接部署，抓人遥控小车上的物体。据之前的检索，DQ-Net 没有做真机实验，待确认。
9. **投稿判断**：只有仿真、只有名义场景，对应 ICRA/IROS/RA-L；加上机动场景和真机，CoRL/RSS 有竞争力。

## 14. 风险

| 风险 | 对策 |
|---|---|
| 8192 个环境下成功很多，自模仿的边际价值被稀释 | 每格 top-K 的长记忆；监控 `logp change` 和存档年龄 |
| 赢家诅咒 | 重打分；剔除负遗憾；监控 `rescore shift` |
| 逐步进度被 T 的噪声淹没 | k = 3 的窗口；p 只进入 [1, 2] 的权重 |
| G − V 带运气，回放偏向迎面而来的回合 | 日志对比存档与总体的 u_r；必要时把 actor 权重改为 1[G > V]·(1 + p) |
| 静态前缀的假设不成立，学习者缓冲涨到 4.2 GB | 运行时校验，失败就存整帧并给出提示 |
| 回放与 PPO 的流水线不一致 | HITSPPO 复制基线的 `_update`；V1 逐位回归 |
| 旧轨迹离当前策略太远 | SIL 的 gap 门槛；监控存档年龄 |
| 被 TSIL 作者抢先发表带学习型目标的版本 | 尽快完成 V2 和 V3 |

## 15. 论文写法（验证有效后）
- **题目候选**：*Catch Faster, Not Luckier: Hindsight Interception-Time Self-Imitation for Moving-Target Mobile Manipulation*
- **贡献**：
  1. R-online：正向使用 T，得到稠密但有偏的截获塑形；
  2. HITS：反向使用同一个 T，在实际轨迹上计算后见遗憾，得到不受运气影响的逐步时间效率，并用它驱动无需重复配置的时间自模仿；
  3. 分析：两种用法的偏差互补；比值效率为什么会反转运气；机动程度的剂量-响应；T 变紧的反馈环；如果有真机，加上直接部署的真机结果。
- **相关工作**：
  - 时间自模仿：TSIL、SIL、ESIL、GCSL；
  - 外生后见：Sinclair 2023、Mao 2019、DHER、CoDA；
  - 学到的时间势函数（针对 R-online）：AIM、Lyu & Chen 的 TTR、ChronoSRL、RynnValue。

## 16. 未核实或待确认的事项
- 物体特征（前 1024 维）是否位于每一帧的开头，并且对所有环境、所有步都相同（运行时校验）。
- 普通重置下 d0 是否几乎为常数（决定这一维分几档）。
- `tsil_reward_command_raw` 的赋值位置（实现时照搬）。
- 回放占用的额外显存是否在显卡预算之内。
- TSIL 原文"不解决初始探索"的表述（子代理读过原文，我没能亲自打开），以及 TSIL 的投稿会议。
- R-online 目前仍只有一个种子。
- v2 中已解决的事项：ε_c = 0.04 m 在配置对齐后的接触回退只有 0.4%；回归检查已由第 2 步在第一个成功之前的逐点一致确认；`ronline_nosgs_1129_s44` 额外传了 `--critic_time_obs --action_scaling normalized`。

## 17. 参考文献
- TSIL: Jia & Chen, arXiv 2606.19752 — https://arxiv.org/html/2606.19752（本地 `doc/papers/TSIL.pdf`）
- SIL: Oh et al., ICML 2018 — https://arxiv.org/abs/1806.05635
- Hindsight Learning for Exo-MDPs: Sinclair et al., ICML 2023 — https://proceedings.mlr.press/v202/sinclair23a.html
- Input-dependent baselines: Mao et al. — https://arxiv.org/abs/1807.02264
- ESIL — https://arxiv.org/abs/2011.13467 · GCSL — https://arxiv.org/abs/1912.06088 · DHER — https://iclr.cc/virtual/2019/poster/775 · CoDA — https://arxiv.org/abs/2007.02863
- AIM — https://arxiv.org/abs/2105.13345 · TTR-based reward (Lyu & Chen) — https://arxiv.org/abs/1903.09762 · ChronoSRL — https://arxiv.org/abs/2609.36238 · RynnValue — https://arxiv.org/abs/2608.09853
- DQ-Net — https://arxiv.org/abs/2508.08328
- Ng, Harada & Russell, ICML 1999
