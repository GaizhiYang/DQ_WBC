# 航天机动截击与软交会理论融入强化学习训练：理论与算法设计方案

> **文档定位**
> 本文档面向你当前在 30 类多物体动态抓取上表现最优的强化学习训练范式（以 `esra_6d_nosup_multi30_s44` 为基准：**在线 6D `R-online` + 特权拦截势函数塑形 + 非对称特权 Critic + `ESRA` 短时域时空注意力 Actor，无硬分类标签监督，`30,000` 步快速收敛**），在**纯理论与算法层面**系统阐述如何将航空航天**机动目标拦截**与**航天器软交会捕获**机制严丝合缝地融入 PPO 强化学习闭环。
>
> **核心约束（全程严守）**：
> 1. **部署侧零新增传感器**：不引入轮腿平移里程计（`noVelocityObs: true`）、不在部署 Actor 中运行 $\bar{T}$、不引入世界坐标、不向 Actor 接入额外硬件传感器；
> 2. **保留端到端 RL 决策自由度**：一切物理引导均通过**无偏动态势函数、网络几何归纳偏置、非对称价值降方差与软可行集分布**注入，绝不用僵硬的单点规则锁死策略探索。

---

## 一、从你当前 `multi30` 训练基准出发：RL 优化动力学诊断

你当前的训练脚本：
```text
OBJECTS=all SEED=44 RUN_NAME=esra_6d_nosup_multi30_s44 \
  bash DQ_high-level/train_teacher_d1_piper_ekf.sh --stop_after 30000 \
  --esra --future_pose_horizons 0.30 0.60 0.90 \
  --reach_model new:mlp --reach_online --reach_goal pose \
  --esra_privileged_critic --margin_reward
```
从强化学习算法视角看，这套配置代表了 **“纯策略梯度驱动的非对称具身拦截 Actor-Critic”**。对照 30 类多物体的实际学习动力学，我们可以清晰看到它的**一个核心优势**与**三个理论瓶颈**：

### 1.1 为什么关掉原版硬监督（`nosup`）反而显著优于原版硬标签监督？
1. **多峰可行集 vs. 单点 One-Hot 交叉熵的梯度冲突**：
   在圆碗碗沿（`bowl`）、杯口（`cup`）、水壶把（`pitcher`）等具有连续几何对称性或多抓取模态的物体上，同一时刻往往存在 `4~8` 个到达耗时相差不到 `0.05 s` 的优质候选。原版硬监督 $L_{\text{sel}} = -\log\beta(c^*)$ 只取唯一的 $\arg\max$ 候选贴上 `1` 标签，强迫把其余同样可行（甚至更稳妥）的候选注意力压为 `0`，造成剧烈的策略梯度内耗。
2. **“最早撞上（Hit-to-Kill）”不等于“最稳抓起（Soft Capture）”**：
   原版标签 $c^*$ 仅按 6D 位置姿态最早到达（$\min \bar{T}$）选取，完全未计入**进近方向是否穿透高重心物体外壁**以及**接触瞬间是否存在横向高速剪切冲击**。在高重心物体（`pitcher / lipton_tea / magic_clean`）上，强行监督 Actor 去追逐硬碰撞最快点，等于用辅助梯度逼迫机械臂扫倒物体。
3. **训练截断步数与冻结/退火周期的失配**：
   当使用 `--stop_after 30000` 而计划总步数 $N$ 仍保持默认 `120,000` 时，`0.5N = 60,000` 的 $\bar{T}$ 冻结节点与 `0.5N → 0.8N` 的辅助损失退火区间永远不会被触发，有偏辅助梯度全程满权重（$\lambda \equiv 1$）压制 PPO 原本的任务回报优化。

### 1.2 纯靠当前 `nosup` 强化学习仍未闭合的三大算法瓶颈
尽管 `nosup` 释放了 PPO 的端到端优化能力，但在高重心异形物体、高频随机变向与真机迁移上仍存在三处结构性缺口：
1. **瓶颈一（塑形目标停留在“导弹硬碰撞”）**：
   当前 `--margin_reward` 的势函数 $\Phi(x) = 1 - \tau^*(x)/T_{\max}$ 只要末端尽早抵达抓取点就给出最高潜能，对“贴桌高速横扫撞飞水壶”与“沿法向圆锥同速零冲击软接触”毫无区分度；同时旧的纯追踪奖励（`approaching`、`ee_orn`）仍在把夹爪拉向凹形碗/杯的几何中心空腔。
2. **瓶颈二（纯策略梯度下时空注意力呈高熵均匀退化）**：
   在缺乏导引几何归纳偏置时，Softmax 注意力在 `4 × 30 = 120` 个时空 Token 上的初始梯度极其平坦（归一化注意力熵维持在 `~0.98`、最大权重仅 `~0.016`），实质退化为对所有候选的非线性均值池化，未能发挥“时空选点与承诺锁定”的结构威力。
3. **瓶颈三（训练 MDP 未闭合捷联导引头窄视场与噪声延迟边界）**：
   `D1` 底盘无横移自由度（`vy = 0`），**速度超前角严格等于机头 `69°`（`±34.5°`）相机的目标视线偏角**。理想全知 MDP 下学出的大超前角直线斜切（`38°~48° > 34.5°`）在真机部分可观测环境中会直接把目标甩出视野（导引头丢锁）。

---

## 二、问题形式化：非对称捷联截击—软交会 POMDP 框架

我们将多物体动态移动抓取形式化为一个 **非对称信息权限下的部分可观测马尔可夫决策过程（Asymmetric Soft-Rendezvous POMDP）** $(\mathcal{X}, \mathcal{O}, \mathcal{A}, \mathcal{P}, \Omega, R, \gamma)$：

- **完整特权仿真状态 $x_t \in \mathcal{X}$（仅训练侧可见）**：包含机器人全身真实状态 $s_t$、物体与移动桌台的真实 $SE(3)$ 位姿 $X_t$、桌台跳跃马尔可夫瞬时旋量 $\xi_t = (v_x, v_y, \omega)$ 以及物体精确几何类别。
- **可部署零里程计观测 $o_t \in \mathcal{O}$（Actor 唯一输入）**：由视锥与噪声延迟受限的观测算子 $o_t \sim \Omega(\cdot \mid x_{t-\tau_d:t})$ 生成，仅含臂基座系 $A$ 下的物体视觉位姿估计、5 帧因果相对滤波预测（`≤ 0.9 s`）、30 个候选抓取位姿、关节编码器正运动学末端位姿、控制器内部指令与点云特征。
- **全身动作 $a_t \in \mathcal{A}$**：高层策略 $\pi_\theta(a_t \mid o_{t-3:t})$ 输出非完整底盘指令 $(v_x^{\text{cmd}}, \theta_{\text{pitch}}^{\text{cmd}}, \omega_z^{\text{cmd}})$、臂基座系末端 6D 位姿增量与夹爪开合度，交由冻结底层轮腿策略与手臂逆运动学执行。

### 总体 RL 算法闭环图

```mermaid
flowchart TB
    subgraph ENV_POMDP["第一层：捷联视锥受限 POMDP 环境与信念状态生成"]
        SIM["Level03 跳跃马尔可夫机动桌台 + 30类物体\n• 底盘禁飞区 KOZ (>=0.35m) 与掉桌判定\n• 捷联 +-34.5度视锥遮挡算子 + 4帧延迟 + 位姿噪声"]
        BELIEF["NIS 新息自适应相对 SE(3) 滤波 (零里程计信念压缩)\n• NIS_t 动态切换滤波带宽：平稳段压噪、变向段快跟\n• 输出短时域预测 {0.3, 0.6, 0.9s} + 连续置信度 nu_h + NIS_t"]
        SIM -->|"受限视觉流"| BELIEF
    end

    subgraph TRAIN_PRIV["第二、三、五层（训练特权侧 —— 对齐训练总周期 N，部署整块剥离）"]
        RON["第二层 A：在线 6D 具身 t_go 学习 (R-online T_bar)\n• 非完整底盘 + 限速手腕下界 + 夹爪 pi 对称\n• tau_e=0.1 expectile 下包络回归 (0.5N 处准时冻结)"]
        DGLC["第二层 B：DGL/C 机动扇区与进近圆锥软交会搜索\n• 叠加背面穿壁圆锥绕行耗时 Delta_T_cone\n• 评估确定性机动扇区稳健裕度 -> 软交会时间 tau*_soft 与裕度向量 m^SR"]
        DPBRS["第三层：软交会复合动态势函数塑形 (DPBRS)\n• Phi_t^SR = 中制导 t_go 势能 + 近场(ZEV->0 & 圆锥对准)势能\n• F_t = gamma Phi_{t+1}^SR - Phi_t^SR (全程严格策略不变!)"]
        CRITIC["第五层 A：软接触与禁飞区风险感知特权 Critic\n• V_phi(o_{t-3:t}, [x_priv, Phi^SR, ||ZEV*||, d_KOZ, Delta_FOV])\n• 消除塑形偏移与撞翻/撞桌悬崖方差，给出低方差无偏 GAE 优势"]
        RON ==> DGLC
        DGLC --> DPBRS
        DGLC --> CRITIC
        DPBRS --> CRITIC
    end

    subgraph ACTOR_PPO["第四、五层（可部署软交会导引 Actor 与 PPO 优化更新）"]
        ESRA_SR["第四层：软交会几何偏置时空注意力 Actor (ESRA-SR)\n1. 商流形 SE(3)/Z_2 夹爪 pi 对称规范化\n2. 注入三项相对导引不变量：候选系攻击角 + ZEM脱靶率 + ZEV剪切速度\n3. 可学习软交会可行性 Logit 先验偏置 -> 唤醒低熵精准聚焦 -> z_t"]
        PPO_LOSS["第五层 B：PPO 策略优化目标\n• 主干：L_PPO (由低方差软交会 GAE 优势驱动)\n• 无特权平滑：NIS_t 机动释放边缘承诺正则 L_cons^IEG\n• (可选软引导)：玻尔兹曼捕获集软分布 KL (0.5N->0.8N 退火至 0)"]
        ESRA_SR --> PPO_LOSS
    end

    SIM -->|"完整仿真状态 x_t"| RON
    BELIEF -->|"零里程计可见历史 o_{t-3:t}"| ESRA_SR
    DPBRS -->|"塑形回报 r_t + F_t"| PPO_LOSS
    CRITIC -->|"优势估计 A_t^GAE"| PPO_LOSS
    DGLC -.->|"可选多峰可行集软分布 q^SR"| PPO_LOSS
    PPO_LOSS ==>|"策略梯度更新 theta"| ESRA_SR
```

---

## 三、五层强化学习理论算法深度阐述

### 3.1 第一层：捷联视锥受限 POMDP 建模与 `NIS` 自适应信念压缩

在强化学习中，智能体的最优行为边界由环境的观测转移结构 $\Omega(o_t \mid x_t)$ 决定：

1. **用 POMDP 观测盲区自然诱导“视场受限偏置截击”（无需手调朝向惩罚权重）**：
   将机载前向相机的 `±34.5°` 视锥限制与 4 帧检测延迟建模进观测算子 $\Omega$：每当目标超出相机视锥角（$|\sigma_{\text{look}}| > 34.5^\circ$），相对滤波器当帧收不到新观测，只能靠惯性外推且预测协方差 $\mathbf{P}_{t+h}$ 迅速膨胀。
   - **RL 内生激励机制**：无约束大超前角斜切一旦导致目标脱出视场，后续 `Level03` 的随机变向便无法被观测捕获，抓取成功率骤降；因此最大化累积折扣回报 $\mathbb{E}[\sum \gamma^t r_t]$ 会**自动迫使策略学会 Park & Tahk 所揭示的“视场边界骑行（Boundary-Riding Deviated Interception）”**——即在横向速度较小段走 $\dot{\lambda} \approx 0$ 直线平行接近，在横向速度较大段主动把车头超前角约束在 `~30°` 视场安全包络内迫近。

2. **`NIS` 新息自适应相对滤波作为零里程计信念统计量（Belief Compression）**：
   针对跳跃马尔可夫机动目标“平稳段需窄带宽抗噪、跳变瞬间需宽带宽消滞后”的矛盾，利用因果相对 `SE(3)` 滤波器自身的**归一化新息平方 $\text{NIS}_t = \boldsymbol{\nu}_t^\top \mathbf{S}_t^{-1}\boldsymbol{\nu}_t$** 实现变带宽信念更新：
   - 过程噪声协方差随新息自适应膨胀 $Q_t = Q_{\text{base}}\bigl(1 + \kappa_{\text{nis}}\max(0, \text{NIS}_t - \gamma_0)\bigr)$，并在外推时域 $h \in \{0.3, 0.6, 0.9\}\text{ s}$ 上对高频机动旋量施加 `Singer` 指数衰减（匹配 `Level03` 机动相关时间 $\tau_m \approx 0.4\text{ s}$）；
   - 将每个预测时域的后验不确定性映射为连续置信度 $\nu_h = \exp\bigl(-\operatorname{tr}(\mathbf{P}_{t+h}) / \sigma_P^2\bigr) \in (0, 1]$ 连同预测相对位姿一并输出。在 POMDP 理论中，$(\hat{X}_{t+h}, \nu_h, \text{NIS}_t)$ 构成了无需外部里程计的**紧致信念状态（Compact Belief State）**。

---

### 3.2 第二层：生命周期对齐的在线 6D 具身 $t_{\text{go}}$ 与 `DGL/C` 软交会搜索

在训练侧特权域中，我们将 `R-online` 从“单纯的几何碰撞秒表”升级为**“计入机动不确定性与进近走廊的软交会评估引擎”**：

1. **在线 6D 具身 $t_{\text{go}}$ 学习与预算周期严格对齐**：
   - 保持带非完整底盘+限速手腕物理下界 $\ell(s, g)$ 的残差参数化与 $\tau_e = 0.1$ expectile 下包络回归，查询时对平行夹爪绕接近轴 $\pi$ 对称朝向取最小时间 $T_c = \min\bigl(\bar{T}(s, (p_c, R_c)),\; \bar{T}(s, (p_c, R_c R_z(\pi)))\bigr)$。
   - **关键算法对齐约束**：计划总步数参数 $N$ 必须与实际训练预算严格绑定（例如跑 `30,000` 步实验时令 $N = 30,000$，而非挂着 `120,000` 在 `30,000` 步硬截断）。这样 $\bar{T}$ 在前 `0 → 0.5N`（`0 → 15k` 步）随策略能力提升同步收紧，在 `0.5N` 准时冻结为平稳势函数基准，把后半程 `0.5N → N` 留给策略在固定奖励流形上平稳收敛。

2. **融合进近圆锥绕行代价与 Shinar `DGL/C` 机动裕度的软交会时间 $\tau^*_{\text{soft}}$**：
   - **进近圆锥绕行惩罚（剔除穿壁扫翻解）**：对搜索网格 $(h_k, c)$ 上的每个特权候选位姿 $G_{k,c}^{\text{priv}} = (p_{k,c}, R_{k,c})$，检查当前末端相对该抓取槽开口反法向 $-\mathbf{z}_{k,c}$ 的方位角。若末端位于候选抓取面背侧（即 $(p_E - p_{k,c})^\top \mathbf{z}_{k,c} > 0$，直线过去必然穿透物体实体扫翻高重心水壶/瓶子），在到达时间上叠加连续几何绕行耗时 $\Delta T_{\text{cone}}$：
     $$T_{k,c}^{\text{eff}} = T_{k,c} + \Delta T_{\text{cone}}\bigl(\angle(p_E - p_{k,c},\; -\mathbf{z}_{k,c})\bigr)$$
   - **`DGL/C` 机动扇区稳健裕度（剔除零裕度刀锋解）**：围绕桌台当前瞬时速度 $\xi_t = (v_x, v_y, \omega)$ 按已知机动界展开 $M=3$ 条确定性代表机动分支（名义保持、加速左转、减速右转——完全由当前 $(s_t, X_t, \xi_t)$ 确定，不依赖未来随机种子，保持可推断性），复用同一次状态编码 $\phi(s_t)$ 计算稳健软交会裕度：
     $$m_{k,c}^{\text{SR}} = h_k - \mathbb{E}_{m \in \{1..M\}}\bigl[T_{k,c}^{\text{eff}, (m)}\bigr] - \delta_{\text{man}}(h_k)$$
     取 $m_k^{\text{SR}} = \max_c m_{k,c}^{\text{SR}}$ 首次过零的线性插值时刻作为**最早稳健软交会时间 $\tau^*_{\text{soft}}(x_t)$**，并保留该可行窗口上全部 30 个候选的软裕度向量 $\mathbf{m}^{\text{SR}}(x_t) \in \mathbb{R}^{30}$。

---

### 3.3 第三层：软交会复合动态势函数奖励塑形（Soft-Rendezvous DPBRS）

为了让纯强化学习在不修改最终稀疏任务目标（抓稳抬高 `0.2 m` 保持 10 步得 `+50` 分）的前提下，自发学出“远场高速斜切、近场同速伴飞零冲击切入”，我们重构势函数塑形通道：

1. **中末制导平滑衔接的复合软交会势函数 $\Phi_t^{\text{SR}}(x_t)$**：
   对未举起且未终止的状态 $x_t$，定义有界归一化势函数 $\Phi_t^{\text{SR}}(x_t) \in [0, 1]$（物体成功举起后置 $\Phi_t^{\text{SR}} = 1$，回合终止置 $\Phi_t^{\text{SR}} = 0$）：
   $$\Phi_t^{\text{SR}}(x_t) = (1 - \eta)\,\underbrace{\left(1 - \frac{\tau^*_{\text{soft}}(x_t)}{T_{\max}}\right)}_{\text{中制导势能：非完整全身截击迫近}} \;+\; \eta\,\sigma_{\text{near}}\bigl(\tau^*_{\text{soft}}(x_t)\bigr)\,\underbrace{\exp\left(-\frac{\|\mathbf{ZEV}_\perp^\star(x_t)\|}{v_0}\right)\,\psi_{\text{cone}}^\star(x_t)}_{\text{末制导势能：零剪切冲击速度 + 法向圆锥对准}}$$
   其中：
   - $\eta \in (0, 0.35)$ 为末段软交会权重；
   - $\sigma_{\text{near}}(\tau) = \operatorname{sigmoid}\bigl((\tau_{\text{handover}} - \tau)/\kappa_\tau\bigr)$ 为**中末交班篮平滑门控**（当 $\tau^*_{\text{soft}} \le \tau_{\text{handover}} \approx 0.45\text{ s}$ 进入近场交班区时平滑激活）；
   - $\mathbf{ZEV}_\perp^\star = \Pi_\perp\bigl(\mathbf{v}_{c^\star}^W - \mathbf{v}_E^W\bigr)$ 为末端与软交会锚点垂直于接近轴方向的**横向剪切相对冲击速度**，$\psi_{\text{cone}}^\star \in [0, 1]$ 为进近圆锥轴向对准度。

2. **动态势函数塑形的严格最优策略不变性定理**：
   在训练每一步按时间同步差分发放塑形奖励：
   $$F_t = \gamma\,\Phi_{t+1}^{\text{SR}}(x_{t+1}) - \Phi_t^{\text{SR}}(x_t)$$
   > **理论性质 1（在线学习期的严格策略不变性，Devlin & Kudenko, *AAMAS 2012*）**：
   > 尽管在前 $0.5N$ 步内 $\bar{T}_t$ 每 24 步在线更新一次导致势函数 $\Phi_t^{\text{SR}}$ 随训练步数 $t$ 动态演化，只要进入状态 $x_t$ 时的减项 $\Phi_t^{\text{SR}}(x_t)$ 严格使用步 $t$ 当时的网络 $\bar{T}_t$ 计算并缓存（不拿步 $t+1$ 更新后的网络重算旧状态），沿任意轨迹的累积折扣塑形回报恒满足伸缩相消（Telescoping Sum）：
   > $$\sum_{t=0}^{H-1} \gamma^t F_t = -\Phi_0^{\text{SR}}(x_0)$$
   > 其值仅依赖初始状态 $x_0$ 而与策略动作序列完全无关！因此**无论在 $\bar{T}_t$ 在线更新期还是冻结期，加入 $F_t$ 均 100% 不改变原动态抓取任务的最优策略集合，从数学根源上免疫奖励劫持（Reward Hacking）**。

3. **清理反向打架的静态遗留奖励**：
   在开启 $F_t$ 时，将拉向物体当前几何原点的纯追踪项 `approaching` 与指向原点的 `ee_orn` 关闭（或仅在举起后生效），彻底消除把夹爪往圆碗空腔中心拉扯的冲突梯度；同时废除近距逼底盘停车的静态速度惩罚，允许底盘在桌台 `0.35 m` 禁飞区外自由保持同速伴飞。

---

### 3.4 第四层：Actor 商空间几何表示与可学软交会 Logit 先验（`ESRA-SR`）

为了在 **不依赖任何外部硬监督标签、不新增任何部署传感器** 的条件下，解决纯 RL 训练中 `ESRA` 120 个时空 Token 注意力高熵发散（`entropy ~ 0.98`）的问题，我们在 Actor 选择器内部嵌入三层**航天软交会几何归纳偏置**：

1. **商流形 $SE(3)/\mathbb{Z}_2$ 平行夹爪对称规范化**：
   对沿相对滤波推演出的 120 个时空候选 $G_{h,c} = (p_{h,c}, R_{h,c})$（$h \in \{0, 0.3, 0.6, 0.9\}\text{ s}, c \in \{1..30\}$），在进入神经网络前先相对当前实测末端姿态 $R_E$ 做平行夹爪 $\pi$ 对称规范化：
   $$\tilde{R}_{h,c} = \arg\max_{R \in \{R_{h,c},\; R_{h,c}R_z(\pi)\}} \operatorname{tr}\bigl(R_E^\top R\bigr)$$
   > **理论性质 2（表示与价值的对称一致性）**：将 Token 姿态投影到商空间代表元 $\tilde{R}_{h,c}$ 后，任意绕接近轴旋转 $\pi$ 的等价抓取生成完全一致的相对姿态特征 $\tilde{R}_E^\top \tilde{R}_{h,c}$，既消除了两个等价朝向互相稀释注意力权重，又与训练侧对称 6D $\bar{T}_c$ 严格对齐。

2. **零里程计底盘速度精确对消的 `IACG + ZEM + ZEV` Token 描述符**：
   直接利用 Actor 输入本来就堆叠的 4 帧臂系观测历史，由相邻帧末端位置差分得末端相对臂基座速度 $\hat{\mathbf{v}}_E^A = (p_{E,t} - p_{E,t-1})/\Delta t$，由时空候选位移得第 $c$ 个抓点（含小车旋转偏心杠杆速度！）相对臂基座的漂移速度 $\hat{\mathbf{v}}_{h,c}^A = (p_{h,c} - p_{0,c})/\max(h, \epsilon)$，构造三组正交物理导引特征：
   - **候选系进近攻击角向量** $\mathbf{d}_{h,c}^{\text{cand}} = \tilde{R}_{h,c}^\top(p_E - p_{h,c})$（$z$ 分量正负直接表征正面安全进近圆锥 vs 背面穿壁禁区）；
   - **扣除手臂当前惯性的零控脱靶修正率** $\tilde{\mathbf{v}}_{\text{ZEM}}(h,c) = \operatorname{asinh}\bigl([p_{h,c} - (p_E + \hat{\mathbf{v}}_E^A h)] / \max(h, \epsilon)\bigr)$；
   - **候选系零控相对冲击速度** $\tilde{\mathbf{v}}_{\text{ZEV}}^{\text{cand}}(h,c) = \operatorname{asinh}\bigl(\tilde{R}_{h,c}^\top(\hat{\mathbf{v}}_{h,c}^A - \hat{\mathbf{v}}_E^A)\bigr)$。
   > **理论性质 3（底盘未知对地速度严格对消）**：由于 $\hat{\mathbf{v}}_{h,c}^A \approx \mathbf{v}_c^W - \mathbf{v}_A^W$ 且 $\hat{\mathbf{v}}_E^A \approx \mathbf{v}_E^W - \mathbf{v}_A^W$，两者相减计算 $\tilde{\mathbf{v}}_{\text{ZEV}}^{\text{cand}}$ 时，最易受轮腿打滑污染的底盘对地速度 $\mathbf{v}_A^W$ **在相对系下严格解析对消**，零里程计即可精确度量夹爪与运动抓点的真实接触碰撞速度差！

3. **可学习的软交会可行性 Logit 先验偏置（唤醒纯 RL 注意力聚焦的关键！）**：
   在加性注意力打分输出上，叠加带非负可学习系数 $(\beta_1, \beta_2, \beta_3 \ge 0)$ 的无特权物理可行性先验：
   $$s_{h,c} = w^\top\operatorname{ELU}(W_k k_{h,c} + W_q q + b) - \beta_1\left(\frac{\|p_{h,c} - (p_E + \hat{\mathbf{v}}_E^A h)\|}{\bar{v}_E\max(h,\epsilon)} - 1\right)_+ - \beta_2\bigl(d_{z, h,c}^{\text{cand}}\bigr)_+ + \beta_3\log\nu_h$$
   - **优化机理**：在训练第 0 步初始化时，速度超限赶不上的 Token、背面穿壁的 Token（$d_z^{\text{cand}} > 0$）以及滤波低置信度的 Token 就已被先验项自然压低权重，打破均匀 Softmax 的梯度鞍点，使 PPO 策略梯度从第 1 次迭代起就集中流向正面可达的优质软交会候选；随着训练深入，$\beta_i$ 与 MLP 权重完全由强化学习回报自由联合优化。

---

### 3.5 第五层：风险感知特权 Critic 与 PPO 软分布/机动门控优化

#### 1. 软接触与禁飞区风险感知的无偏非对称 Critic
多物体动态抓取的价值函数存在两道“悬崖”：手指撞翻高重心物体（`cube_falls`）与底盘擦碰移动桌台（`table_chassis_collision`），一旦越界未来回报瞬间清零。
- 将特权 Critic $V_\phi(o_{t-3:t}, x_t^{\text{priv-SR}})$ 的特权输入扩展为：
  $$x_t^{\text{priv-SR}} = \Bigl[\,\tau^*_{\text{soft}},\; h^*,\; M^{\text{SR}},\; p^*_{\text{soft}},\; \Phi_t^{\text{SR}},\; \|\mathbf{ZEV}_\perp^\star\|,\; \psi_{\text{cone}}^\star,\; d_{\text{KOZ}},\; \Delta\sigma_{\text{FOV}},\; \xi_t,\; \text{reached}\,\Bigr]$$
- **双重方差缩减原理**：
  - 显式喂入 $\Phi_t^{\text{SR}}$ 使 Critic 能以简单线性权重精确抵消动态势函数带来的价值偏移 $V'_t(x_t) = V(x_t) - \Phi_t^{\text{SR}}(x_t)$；
  - 显式喂入接触剪切速度 $\|\mathbf{ZEV}_\perp^\star\|$、桌台禁飞区净空 $d_{\text{KOZ}}$ 与视场角余量 $\Delta\sigma_{\text{FOV}}$ 让 Critic 提前预判悬崖风险，同时联合输入可见历史 $o_{t-3:t}$ 保证部分可观测下的**无偏策略梯度估计**（Baisero & Amato, *AAMAS 2022*）。

#### 2. 两种可自由切换的 PPO 策略更新准则

- **模式 A（纯净 RL 模式 —— 直接升级你当前的 `nosup` 脚本，零特权辅助损失）**：
  策略参数 $\theta$ 完全由 PPO 裁剪代理目标与一项**纯可见观测驱动的 `IEG` 机动释放承诺正则**优化：
  $$\mathcal{L}_{\text{Mode-A}}(\theta) = \mathcal{L}_{\text{PPO}}(\theta) + w_{\text{cons}}\,\exp\bigl(-\text{NIS}_t / \sigma_{\text{nis}}\bigr)\,\operatorname{KL}\Bigl(\beta_\theta(o_t)\;\Big\Vert\;\operatorname{sg}\bigl[\beta_\theta(o_{t-1})\bigr]\Bigr)$$
  - 平稳伴飞段（$\text{NIS}_t$ 小）：锁定候选边缘分布 $\beta_\theta(o_t) = \sum_h \alpha_{h,c}$，防止在对称圆碗/圆杯上左右抖动，同时允许联合注意力随时间流逝从 `0.9 s` 自然滑向 `0.0 s`；
  - `Level03` 突发急变向瞬间（$\text{NIS}_t$ 脉冲）：指数门控自动归零，瞬间释放旧承诺，允许策略 1 帧内切换到新暴露的顺手抓取位姿。

- **模式 B（捕获集软分布蒸馏模式 —— 修复硬监督缺陷，使 `2×2` 实验正交提分）**：
  若需开启特权表示引导以进一步加速早期特征成型，**彻底废弃单点 One-Hot 交叉熵**，改用第二层算出的 30 维软交会裕度向量构造**玻尔兹曼多峰可行捕获集软分布**：
  $$q^{\text{SR}}(c \mid x_t) = \frac{\exp\bigl(m_{k^*, c}^{\text{SR}} / \tau_q\bigr)}{\sum_{c'=1}^{30} \exp\bigl(m_{k^*, c'}^{\text{SR}} / \tau_q\bigr)}$$
  优化目标写为：
  $$\mathcal{L}_{\text{Mode-B}}(\theta) = \mathcal{L}_{\text{PPO}}(\theta) + \lambda(t)\,w_{\text{aux}}\Bigl(\operatorname{KL}\bigl(q^{\text{SR}}(\cdot \mid x_t)\,\Vert\,\beta_\theta(o_t)\bigr) + L_{\tau_{\text{soft}}} + L_{p_{\text{soft}}}\Bigr) + \mathcal{L}_{\text{cons}}^{\text{IEG}}(\theta)$$
  - **为什么软分布 KL 与 RL 完全相容？** 所有正面可达、不穿壁的优质候选在 $q^{\text{SR}}$ 中共同享有高概率权重，软 KL 只帮选择器快速剪除背面穿壁与物理不可达的劣质候选，而在优质可行子集内部的精细取舍完全留给 PPO 优势梯度；且在 $0.5N \to 0.8N$ 线性退火至 `0`（配合辅助梯度独立范数裁剪），终局 100% 回归纯粹任务回报优化。

---

## 四、完整算法流程规范（可直接作为论文 Algorithm 框）

### 算法 1：航天软交会制导融合的非对称具身强化学习训练
1. **输入**：与实际运行严格一致的总环境步数预算 $N$（如 $N = 30,000$）；模式选择 `Mode-A (nosup)` 或 `Mode-B (Soft-KL)`。
2. **初始化**：软交会注意力策略 $\pi_\theta$（含 `ESRA-SR` 选择器与可学物理先验系数 $\beta_{1..3}$）、风险感知特权价值网络 $V_\phi$、在线 6D 到达时间网络 $T_\omega$ 及其 EMA 目标网络 $\bar{T}$。
3. **For** 每次 PPO 采样与更新迭代（当前累计步数 $t < N$）：
   - **环境交互采样（所有并行环境同步演进）**：
     1. **视锥受限观测与信念滤波**：经 `±34.5°` 视锥遮挡与延迟算子生成视觉测量，由 `NIS` 自适应相对 `SE(3)` 滤波更新 `≤ 0.9 s` 相对预测、连续置信度 $\nu_h$ 与机动新息 $\text{NIS}_t$，组装零里程计历史观测 $o_{t-3:t}$；
     2. **策略前向决策**：$a_t \sim \pi_\theta(\cdot \mid o_{t-3:t})$（内部执行夹爪 $\pi$ 对称规范化、解算 `IACG/ZEM/ZEV` 导引特征与可行性 Logit 先验打分），物理引擎步进得 $x_{t+1}$；
     3. **在线 6D 具身 $t_{\text{go}}$ 更新（仅当 $t < 0.5N$）**：将本体状态与事后到达 6D 位姿压入环形缓冲，定期以 $\tau_e = 0.1$ expectile 损失更新 $T_\omega$ 并滑动更新 $\bar{T}$（$t \ge 0.5N$ 后冻结 $\bar{T}$）；
     4. **特权软交会搜索**：在 $16 \times 30$ 时空网格上叠加进近圆锥绕行代价与 `DGL/C` 确定性机动扇区评估，解出 $\tau^*_{\text{soft}}$、多峰软裕度 $\mathbf{m}^{\text{SR}}$、横向剪切冲击速度 $\|\mathbf{ZEV}_\perp^\star\|$ 及 `KOZ/FOV` 边界裕度；
     5. **动态势函数塑形奖励**：计算当前软交会势能 $\Phi_{t+1}^{\text{SR}}(x_{t+1})$，发放严格策略不变塑形奖励 $r_t^{\text{total}} = r_t^{\text{task}} + \gamma\Phi_{t+1}^{\text{SR}}(x_{t+1}) - \Phi_t^{\text{SR}}(x_t)$，并更新缓存 $\Phi_t^{\text{SR}} \leftarrow \Phi_{t+1}^{\text{SR}}$。
   - **PPO 批量策略与价值更新**：
     1. 用风险感知特权 Critic $V_\phi(o_{t-3:t}, x_t^{\text{priv-SR}})$ 计算低方差无偏优势估计 $A_t^{\text{GAE}}$；
     2. 按 `Mode-A`（纯 PPO + $\text{NIS}_t$ 机动释放承诺）或 `Mode-B`（叠加门控退火捕获集软分布 $\operatorname{KL}(q^{\text{SR}} \Vert \beta_\theta)$，辅助梯度先独立裁剪再与 PPO 梯度合成）更新参数 $(\theta, \phi)$。

### 算法 2：零里程计真机/闭环评估部署
1. **每控制周期仅保留下方推理链**：
   机载 `69°` 相机 6D 位姿估计 $\longrightarrow$ `NIS` 自适应相对 `SE(3)` 滤波（`0.3 / 0.6 / 0.9 s` 位姿与置信度 $\nu_h$） $\longrightarrow$ 沿用训练统计量无截断反标准化几何通道 $\longrightarrow$ `ESRA-SR` 软交会时空注意力读出 $z_t$ $\longrightarrow$ 全身策略 MLP 输出动作 $\mu_\theta([o_{t-3:t}, z_t])$。
2. **完全不需要部署的组件**：$\bar{T}$ 网络、轮腿平移里程计、世界坐标系、小车真实速度、特权 Critic 与任何辅助头。

---

## 五、理论保证汇总与渐进实验验证矩阵

### 5.1 核心理论性质一览

| 性质维度 | 数学保证与物理依据 | 解决的实际训练痛点 |
| :--- | :--- | :--- |
| **动态塑形无偏性** | $\sum \gamma^t (\gamma\Phi_{t+1}^{\text{SR}} - \Phi_t^{\text{SR}}) = -\Phi_0^{\text{SR}}$（Devlin & Kudenko 定理） | 在线更新 $\bar{T}_t$ 与加入近场 `ZEV` 软接触激励全程不改变最优任务策略 |
| **零里程计速度对消** | $\hat{\mathbf{v}}_{h,c}^A - \hat{\mathbf{v}}_E^A \equiv \mathbf{v}_c^W - \mathbf{v}_E^W$（底盘未知速度 $\mathbf{v}_A^W$ 严格抵消） | 不接易打滑轮腿里程计即可精确表征接触碰撞冲击速度 $\mathbf{ZEV}$ |
| **商空间对称不变性** | $\tilde{R}_{h,c} \in SE(3)/\mathbb{Z}_2$ 使平行夹爪 $\pi$ 翻转映射至同一表示 | 消除等价朝向分摊注意力权重，与 6D 对称 $\bar{T}$ 完全同构 |
| **信息架构抗噪交叉** | Nesline–Zarchan 交叉定律（*AIAA JGCD 1981*） | 有视觉噪声、4 帧延迟与地面打滑时，部署不跑显式长时域 $\bar{T}$ 反而更稳健 |

### 5.2 以你当前 `esra_6d_nosup_multi30` 为起点的渐进验证路线

| 实验阶梯 | 相对当前基准脚本的唯一变量 | 预期观测到的可证伪提升指标 |
| :--- | :--- | :--- |
| **Step 0（基准对齐）** | 当前 `esra_6d_nosup_multi30`，将调度总步数 $N$ 对齐 `30,000` 并注入真实视锥遮挡+位姿噪声 | 建立真实捷联 POMDP 下的多物体成功率、注意力熵、`cube_falls` 撞翻率与视场丢锁率基线 |
| **Step 1（Actor 几何偏置）** | 升级为 `ESRA-SR`（$\pi$ 对称规范化 + 攻击角/`ZEM/ZEV` 特征 + 可学可行性 Logit 先验 + `NIS` 释放承诺） | 纯 `nosup` 下注意力归一化熵从 `~0.98` 显著下降聚焦；对称碗/杯候选切换率下降，急变向后重锁定加快 |
| **Step 2（软交会奖励与 Critic）** | 升级为软交会动态势函数 $\Phi_t^{\text{SR}}$（含圆锥绕行、`DGL/C` 裕度与近场 `ZEV`）+ 风险感知特权 Critic（去掉旧碗心 `approaching` 冲突） | 高重心难抓物体（`pitcher / lipton_tea / magic_clean`）成功率与总成功率显著跃升，接触冲击速度 $\|\Delta\mathbf{v}_{\text{contact}}\|$ 与撞翻率大幅下降 |
| **Step 3（软分布 vs 硬标签对照）** | 在 `2×2` 框架下对比“硬 One-Hot $c^*$ CE”与“玻尔兹曼捕获集软分布 $\operatorname{KL}(q^{\text{SR}} \Vert \beta_\theta)$” | 证明多峰软捕获集蒸馏彻底消除硬标签导致的 `pitcher` 崩溃，进一步加快前 `10k` 步早期收敛速度 |
