# HITS：后见截获时间自模仿（Hindsight Interception-Time Self-imitation）构思方案

> **版本**：v2，2026-11-29。按"先快速验证 HITS 是否有效"重写。
> - **第一部分（现在只做这一部分）**：最小实现 HITS-lite，加 3 步实验，约 14 GPU 小时，用来回答"HITS 有没有效果"。
> - **第二部分（验证有效后再做）**：完整方法（加入自模仿回放），以及写论文需要的实验。现在**不执行**。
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
- **反向（HITS，新增）**：每次成功之后，在**实际记录下来的物体轨迹**上重新计算每个状态"按我自己的能力最快多久能截到"（τ\*_hind）。用它算出去掉运气成分的执行效率 η，再奖励和固化高效的成功。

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

**推论**：小车机动越多（转向、急停、反转），正向外推越不准，HITS 的价值应该越大。这既是论文的论点，也是选择实验场景的依据（见 §5 的分支和 §10）。

### 1.4 什么叫"运气校正"
一次成功的耗时由两部分决定：策略本身好不好，以及小车恰好怎么开（比如车朝机器人开过来就会很快）。

- **TSIL 式的"同配置或近邻取最小用时"**会挑出最走运的那一次作为目标。
- **HITS 的 η** 在这一次实际发生的小车轨迹上，按机器人自己的能力 T 归一化。它衡量的是"在这次的运动条件下，你执行得有多接近自己的能力上限"。

---

# 第一部分：快速验证（现在只做这一部分）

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
| T̂ | 在线 T 的 EMA target（`margin_task.py:140-142`） |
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
- **截获时刻 t_c**：第一次满足 min_c ‖EE_t − g_c(t)‖ ≤ ε_c。默认 ε_c = 0.04 m；能否直接复用代码里已有的"到达抓取位"容差，待核实。
- **物体在桌面上滑动**：物体相对桌子的位置，较第 1 步的变化超过 1.5 cm。
- **底盘碰到桌子**：`table_chassis_collision` 为真（`envs/b1z1_pickmulti.py:602-613`）。

只有 time(t) + h_k ≤ time(t_x) 的预测时距才算有效。物体在记录点之间的位置按时间戳线性插值，姿态用归一化线性插值（nlerp）。

### 3.4 后见截获时间

$$
m_t(h_k) = h_k - \min_{c} \hat T\big(s_t,\ \mathrm{query}_t(g_c^{real}(t+h_k))\big),\qquad
\tau^{hind}_t = \min\Big(\texttt{intercept\_time}(m_t),\ \mathrm{time}(t_c)-\mathrm{time}(t)\Big)
$$

- 直接复用现有函数：`_margin_times`（`margin_task.py:193-199`，它本来就接受"每个时距一组物体位姿"作为输入）、`interception_margin` 和 `intercept_time`（`modules/reachability.py:556-602`）。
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

### 3.6 奖励
`_reward_pick_up` 改为 success × (1 + λ·η)，λ = `bonusScale`，默认 1.0。这和 TSIL 的乘子范围 [1, 2] 一致。

η 只用这一回合已经发生的数据，因为 t_c ≤ t_succ，所以是因果的。

**两种模式**：
- `--hits log`：只计算和记录 η，奖励不变。用于第 1 步的诊断和回归检查。
- `--hits bonus`：启用奖励乘子。

快速验证版**不加 critic 专用块**，以减少改动。如果 critic 的解释方差明显下降，再加上它（第二部分 §8.5）。

---

## 4. 实现（约 350 行，含测试约 100 行）

| 文件 | 改动 | 行数 |
|---|---|---|
| **新增 `utils/hits.py`** | `HITSEvaluator`：环形缓冲的写入和清空；截断判定；对本步成功的环境批量计算 τ\*_hind（按 `chunkEnvs = 1024` 行分块）；t_c、t_e、ĉ、η；日志统计。若抬起之前末端从未进入容差，t_c 取抬起前距离最近的一步，并记入 `HITS / contact fallback fraction` | ~200 |
| `utils/margin_task.py` | 在 `_update_margins` 末尾写入环形缓冲，复用那里已经算好的 s、查询坐标系和 τ\*_priv。这一步同时覆盖重置时（记录初始状态）和每个高层步：每步由 `_margin_step_update` 调用，在终止判定和奖励之前，调用点在 `envs/b1z1_pickmulti.py:916`。`_reset_margin_state` 中先清空缓冲；新增 `_hits_pick_up_efficiency` | ~40 |
| `envs/reward_vec_task.py:37-46` | `_reward_pick_up`：对本步成功的环境调用 evaluator 得到 η。`log` 模式只记录，`bonus` 模式乘上 (1 + λη)。步骤顺序是 `check_termination` → `compute_reward`（`envs/b1z1_base.py:2308-2309`），这时 `pick_success` 已经更新 | ~15 |
| `utils/config.py` 和 `data/cfg/DQ_teacher.yaml` | `--hits {off,log,bonus}`、`--hits_bonus_scale`；参数放在 `env.margin` 中，随 run 的 YAML 一起保存：`hits: "off"`、`hitsEngageThreshold: 3.0`、`hitsContactTolerance: 0.04`、`hitsSlipTolerance: 0.015`、`hitsPostQuantile: 0.1`、`hitsPostWindow: 4096`、`hitsBonusScale: 1.0`。YAML 中 `hits` 必须加引号，未加引号的 off 会被读成 False，校验时按 off 处理。HITS 需要设置 `--reach_model`；margin 本身已与 TSIL 互斥 | ~30 |
| 新增 `tests/test_hits.py` | 恒定速度轨迹上 τ\*_hind 应等于 τ\*_priv；截断逻辑；η 的边界情况；插值 | ~100 |

**计算开销**：每个环境步约有 240 个环境成功（8192 ÷ 31 步 × 0.9）。每个成功回合约 30 步，每步 16 个时距 × 30 个候选，合计每步约 3.6×10⁶ 次 goal 查询。这和 R-online 现有的每步查询量（8192 × 480 ≈ 3.9×10⁶）相当，预计单轮耗时增加不超过约 10%。

**新增日志（tensorboard）**：
- `HITS / eta mean`、`eta p25`、`eta p75`、`eta>=0.8 fraction`；
- `HITS / engaged fraction`（成功回合中找到 t_e 的比例）、`tau_hind at engage mean`、`c_hat`；
- `HITS / luck L1 mean`：L1 = τ\*_priv(s_e) − τ\*_hind(s_e)，即小车实际运动相对外推"帮了多少忙"；
- `HITS / spearman(L1, post time)` 和 `spearman(L1, eta)`：每轮在当批成功回合上计算；
- `HITS / success time mean`：成功回合的总用时。

---

## 5. 验证流程（3 步，约 14 GPU 小时）

用和 `ronline_nosgs_1129_s44` 完全相同的参数（以它的 `teacher_run.json` 为准），保持计划步数 120000 不变，只用 `--stop_after` 截短训练。这样 T 的冻结点等所有按比例计算的调度都不变。

### 第 1 步：log 模式（种子 44，8k 步，约 2 小时）

```bash
SEED=44 RUN_NAME=hits_log_s44 bash DQ_high-level/train_teacher_ekf.sh --reach_model new:mlp --margin_reward --reach_online --hits log --stop_after 8000
```

**回归检查**：log 模式不改奖励，也不消耗随机数，所以成功率曲线应当和 `ronline_nosgs_1129_s44` 逐点一致。如果不一致，先查 HITS 代码是否调用了随机数，或者改动了共享的张量，确认没问题再继续。

**关卡 G1**：在训练成功率 ≥ 0.3 的区间（约 6k–8k 步）读取 HITS 日志。

| 检查项 | 通过条件 | 不通过意味着什么 |
|---|---|---|
| η 的分散度 | p75 − p25 ≥ 0.05 | η 几乎一样，没有可奖励的差异 → 停止 HITS |
| 高效成功的比例 | η ≥ 0.8 的成功占 3%–60% | 太少，奖励几乎从不生效；太多，奖励接近常数 → 调 ĉ 或阈值后重看；仍不行就停止 |
| 接触起点 | ≥ 90% 的成功回合找到了 t_e | T 在接触区间不可用 → 停止 |
| 运气校正 | \|ρ(L1, 截获后用时)\| − \|ρ(L1, η)\| ≥ 0.1 | 名义场景里运气成分太小，η 退化成"普通的时间奖励" → **改在机动场景下做第 2–3 步**（见下方分支） |

### 第 2 步：bonus 模式（种子 44，16k 步，约 4 小时）

```bash
SEED=44 RUN_NAME=hits_bonus_s44 bash DQ_high-level/train_teacher_ekf.sh --reach_model new:mlp --margin_reward --reach_online --hits bonus --stop_after 16000
```

和 `ronline_nosgs_1129_s44` 的前 16k 步对比。

### 第 3 步：补种子 45（R 和 HITS-lite 各一次，约 8 小时，可以并行）

```bash
SEED=45 RUN_NAME=ronline_nosgs_s45 bash DQ_high-level/train_teacher_ekf.sh --reach_model new:mlp --margin_reward --reach_online --stop_after 16000
```

```bash
SEED=45 RUN_NAME=hits_bonus_s45 bash DQ_high-level/train_teacher_ekf.sh --reach_model new:mlp --margin_reward --reach_online --hits bonus --stop_after 16000
```

`ronline_nosgs_s45` 同时也是 R-online 的第二个种子，本来就需要。

**4 个 checkpoint 的严格 eval**：取 `agent_15000.pt`，每个 2000 回合。

```bash
cd /home/hehui/DQ_WBC/DQ_high-level && python eval_sgs_teacher.py --task B1Z1PickMulti --headless --sgs_mode disabled --checkpoint DQ_teacher/b1-pick-sugar-box-ekf/<run>/checkpoints/agent_15000.pt --eval_episodes 2000 --eval_output DQ_teacher/b1-pick-sugar-box-ekf/<run>/eval_15000.json
```

输出 json 中的 `hold_success_rate` 和 `success_time_mean_seconds` 就是要看的两个数，`t_only_s44/eval_10000_seed1001.json` 里已经有这两个字段。

**分支：机动场景**（只在 G1 的"运气校正"一项不通过时使用）：
- 复制 `data/cfg/DQ_teacher.yaml`，在 `level03Motion` 中把 `driveDuration` 改为 [2, 4]，`stopProbability` 和 `reverseProbability` 都改为 0.15，用 `--cfg_file` 指定。
- 注意：只调高急停概率不够，必须同时缩短 `driveDuration`。急停和反转只在一个驾驶意图到期时才会抽签（`utils/table_motion.py:120-128`），而回合平均只有约 4–5 s。
- 这个分支需要在机动场景下重跑 R 的种子 44 和 45，总共多出约 4 GPU 小时。

### 训练曲线上看什么
- `SuccessRate / sugar_box`：达到 0.5、0.8、0.9 时各用了多少步；
- `Episode / Total timesteps (mean)`：回合平均长度，可以作为完成时间的近似；
- `HITS / eta mean` 是否随训练上升；
- `Value / Explained variance` 是否明显低于 R。低很多说明奖励乘子扰动了 critic，这时把 λ 降到 0.5，或者加上 critic 块。

---

## 6. 判定标准

| 结论 | 条件（两个种子都要满足） | 下一步 |
|---|---|---|
| **有效** | 到达 0.9 训练成功率的步数比同种子的 R 少 ≥ 15%；**或者**严格 eval 的 `success_time_mean_seconds` 短 ≥ 10%，且 `hold_success_rate` 下降不超过 2 个点；并且没有任何一个种子两项都变差 | 进入第二部分：加回放，做论文实验 |
| **无效** | 两项指标在两个种子上的变化都在 ±5% 以内 | HITS 的效率奖励这一半不成立。如果 G1 显示 η 分散度好、运气校正也成立，可以只用一个种子再试一次"加回放"（§8，约 600 行代码）；否则停止 HITS，回到备选方案 |
| **有害** | 严格 eval 成功率下降超过 3 个点，或者 critic 解释方差崩溃 | 把 λ 降到 0.5，或者加上 critic 块，再试一次；仍然有害就停止 |
| **不确定** | 两个种子方向不一致，或者效果在 5%–15% 之间 | 两组各补跑种子 46（约 8 GPU 小时）再判断 |

---

## 7. 快速验证能说明什么、不能说明什么

**能说明**：在 R-online 之上，"用 T 反向算出的、去掉运气的效率"作为奖励，是否能带来可测的收益。另外，第 1 步的统计会给出"运气成分有多大"的直接证据。

**不能说明**：
1. **收益是否来自"运气校正"。** 可能任何一种时间奖励都有同样效果。要区分，可以加一组朴素时间奖励对照，例如 η_naive = min(常数 / 截获后用时, 1)，每个种子多跑 1 次。这一组是写论文时必须有的。
2. **是否必须用 T。** 需要 kNN 对照，而且必须是公平版本，见 §10。
3. **自模仿回放的作用。**
4. **在多个种子上是否稳健。** 两个种子只够做初步判断。

---

# 第二部分：完整 HITS 与论文（验证有效后再做，现在不执行）

## 8. 完整方法：在效率奖励之上加入效率加权的自模仿回放

### 8.1 存档：按接触时的情形分组
分组键由接触起点处的量组成（可以使用特权信息）：

| 维度 | 分档 |
|---|---|
| 底盘到物体的距离 | 4 档，[0.4, 2.2] m |
| 物体在底盘坐标系中的方位角 | 8 档 |
| 桌子速度 | 3 档 |
| 桌子速度方向与"物体→底盘"的夹角（迎面、横穿、远离） | 4 档 |
| 桌面高度 | 2 档 |

合计 768 个格，每格保留按 η 排序的 top-5。每 10 次 PPO 更新，用当前的 T̂ 给所有存档轨迹重新打分。这相当于 TSIL "D 不断收紧"的连续版本。

### 8.2 单步效率
对 t ≥ t_e：

$$
e_t = \min\left(\frac{\tau^{hind}_t + \hat c}{\mathrm{time}(t_{succ}) - \mathrm{time}(t)},\ 1\right)
$$

t < t_e 时 e_t = η。

### 8.3 回放损失
沿用 `positive_gap_losses`（`utils/tsil_ppo.py:24-41`），权重为 [Ĝ − V]₊·(1 + e_t)，系数 0.05 和 0.05（代码默认值）。唯一的改动是把效率从"每条轨迹一个标量"改成"每个转移一个 e_t"。

### 8.4 回放回报中塑形项的精确修正
`tsil_reward_fixed` 里包含了 `margin_shaping`（`envs/b1z1_base.py:1694`）。如果原样回放，用的就是旧 T 算出的塑形奖励。

存档中都是以成功终止结束的完整回合，而终止时 Φ = 0，所以塑形项从 t 起的折扣和是 −Φ(s_t)。用当前 T 重算 −Φ_cur(s_t) 替换它，结果是精确的。

### 8.5 critic 专用块（3 维）
- 是否已过接触起点；
- (time(t) − time(t_e)) / t_ref；
- (τ\*_priv(s_e) + ĉ) / t_ref。

通过现有的 `critic_state_index` / `critic_state_width` 机制接入（`train_multistate_DQ_teacher.py:158, 200-205`），actor 看不到。

### 8.6 工程要点
- 要修改的文件：`utils/tsil.py` 和 `utils/tsil_replay_gpu.py`（CUDA 上实际用的是 GPU 版回放），`utils/tsil_ppo.py`，`envs/b1z1_pickmulti.py` 的 `_init_tsil` 和 `_record_tsil_transition`，`envs/b1z1_base.py:1682-1712`，以及去掉 `margin_task.py:57-58` 的互斥检查。合计约 600 行。
- TSILPPO 强制使用另一套观测、价值和奖励归一化（`tsil_ppo.py:75-120`），所以必须加一组"R + TSILPPO 空跑"对照，才能把差异归因到回放上。
- 回放的 episode 起点要改用 `tsil_info` 中的 episode 编号判断，因为 actor 没有 D 通道。
- 需要实测 4+4 历史帧下 TSIL 环形缓冲的内存。

## 9. 与 R-online 的耦合，以及理论要点

**耦合**：
- **T → HITS**：没有 T，时间目标在不重复、带随机性的任务上没有定义，或者会被运气带偏。
- **R-online → HITS**：HITS 只能从成功中学习，开局要靠 R-online。据子代理阅读的结果，TSIL 原文承认不解决初始探索（我未亲自核实）。
- **HITS → T**：策略越快，事后标签越短，T 越紧。
- **偏差互补**：见 §1.3。

**理论要点**（作为命题撰写；近似的地方要明确写成近似）：
1. 回放塑形修正是精确的（伸缩求和，一行证明）。
2. 校准后的入档概率：如果 T 近似是策略用时的 q 分位数，并且接触之前小车运动是外生的，那么 P(η = 1 | s, ξ) 对任意小车轨迹 ξ 都近似为 q。也就是说，入档与运气无关。
3. expectile 包络近似 TSIL 的 top-k。
4. 目标的改变只来自效率奖励；势函数部分保持策略不变性。
5. 理论依据：Exo-MDP 的后见学习（Sinclair et al., ICML 2023）和输入相关基线（Mao et al.）。HITS 中 T 承担了"内生模型"的角色。

## 10. 论文需要的实验（现在不执行，列出来备查）
1. **R-online 的前提**：3 个种子；距离势函数对照；"不搜索"对照（只算 τ\* = min T(s, g(t))）。
2. **公平的 kNN 对照**。TSIL 的描述子（`utils/tsil.py:45-80`，`geometry_descriptors`）只包含物体相对位置、朝向和桌高，**不含速度**。而小车的行驶方向是在重置后第一步才随机抽取的（`utils/table_motion.py:116-118`）。所以原版 kNN 分不清小车是迎面开来还是远离，和它比不公平。公平版本要在描述子里加上小车方向和巡航油门（训练时可以用特权信息）。
3. **其他对照**：朴素时间奖励；回报型 SIL；R+H-causal（用 τ\*_priv 代替 τ\*_hind）；R+H-analytic（解析 T）；只用奖励 / 只用回放。
4. **机动场景作为主实验**：急停、反转、人来开车。理由写成：真机上的小车由人来开，而且名义场景已经饱和。需要检验的预测是：机动越多，R 越吃力，HITS 的增益越大。
5. **DQ-Bench 指标**：GSR、OSSR、TSC，再加"限定时间内的成功率"，在 L1–L3 上和 DQ-Net 对比。
6. **真机**：在 B1+Z1 上直接部署，抓人遥控的小车上的物体。据之前的检索，DQ-Net 没有做真机实验，待确认。
7. **投稿判断**：只有仿真、只有名义场景，对应 ICRA/IROS/RA-L；加上机动场景和真机，CoRL/RSS 有竞争力。

## 11. 风险
| 风险 | 对策 |
|---|---|
| 8192 个并行环境下成功很多，自模仿和效率奖励的边际价值可能被稀释 | 快速验证正好直接测这一点。你之前 TSIL 有效的那组数字可以作为参照，建议找出来 |
| 名义场景运气成分太小，η 退化成普通时间奖励 | G1 的"运气校正"检查，以及机动场景分支 |
| 奖励乘子（最高 50 × 2）扰动 critic | 降低 λ；加 critic 块 |
| 机器人推动桌子或物体，破坏外生性 | 截断规则（§3.3） |
| 单种子的偶然性 | 第 3 步补种子；不确定时补种子 46 |
| 被 TSIL 作者抢先发表带学习型目标的版本 | 尽快完成快速验证 |

## 12. 论文写法（验证有效后）
- **题目候选**：*Catch Faster, Not Luckier: Hindsight Interception-Time Self-Imitation for Moving-Target Mobile Manipulation*
- **贡献**：
  1. R-online：正向，稠密但有偏的截获塑形；
  2. HITS：反向，在实际轨迹上做后见计算，得到按状态、去除运气的时间效率和自模仿，使时间自模仿能用在不重复、带随机性的任务上；
  3. 分析：两种用法的偏差互补；机动程度的剂量-响应；T 变紧的反馈环；如果有真机，加上直接部署的真机结果。
- **相关工作**：
  - 时间自模仿：TSIL、SIL、ESIL、GCSL；
  - 外生后见：Sinclair 2023、Mao 2019、DHER、CoDA；
  - 学到的时间势函数（针对 R-online）：AIM、Lyu & Chen 的 TTR、ChronoSRL、RynnValue。

## 13. 未核实或待确认的事项
- TSIL 原文"不解决初始探索"的表述（子代理读过原文，我没能亲自打开），以及 TSIL 的投稿会议。
- ε_c 能否复用代码里已有的"到达抓取位"容差；滑动阈值 1.5 cm 是否合理，需要看实际数据。
- log 模式能否逐点复现种子 44 的曲线。这依赖 HITS 代码不消耗随机数，实现时要注意。
- `ronline_nosgs_1129_s44` 是否还传了 `teacher_run.json` 之外的参数。复现命令以 `teacher_run.json` 为准。
- 所有 GPU 小时都是按约每小时 4.1k 步估算的。
- R-online 目前仍只有一个种子。

## 14. 参考文献
- TSIL: Jia & Chen, arXiv 2606.19752 — https://arxiv.org/html/2606.19752（本地 `doc/papers/TSIL.pdf`）
- SIL: Oh et al., ICML 2018 — https://arxiv.org/abs/1806.05635
- Hindsight Learning for Exo-MDPs: Sinclair et al., ICML 2023 — https://proceedings.mlr.press/v202/sinclair23a.html
- Input-dependent baselines: Mao et al. — https://arxiv.org/abs/1807.02264
- ESIL — https://arxiv.org/abs/2011.13467 · GCSL — https://arxiv.org/abs/1912.06088 · DHER — https://iclr.cc/virtual/2019/poster/775 · CoDA — https://arxiv.org/abs/2007.02863
- AIM — https://arxiv.org/abs/2105.13345 · TTR-based reward (Lyu & Chen) — https://arxiv.org/abs/1903.09762 · ChronoSRL — https://arxiv.org/abs/2609.36238 · RynnValue — https://arxiv.org/abs/2608.09853
- DQ-Net — https://arxiv.org/abs/2508.08328
- Ng, Harada & Russell, ICML 1999
