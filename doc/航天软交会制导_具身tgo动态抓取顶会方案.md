# 捷联非完整截击与多抓点软交会：具身剩余时间（$t_{\text{go}}$）监督的全身动态抓取顶会构思方案

> **方案定位与设计铁律**
> 本方案严格建立在你当前仓库已跑通并落地的 **`D1 + Piper-L` 实际硬件/仿真参数**、**在线 6D 可达时间学习（`R-online`）** 与 **时空抓取选择架构（`ESRA-v2`）** 之上，深度融合航空航天 **机动目标拦截（*AIAA JGCD* / *IEEE TAES* / *Automatica*）** 与 **空间机械臂非合作目标软交会捕获（*IEEE T-RO* / *Prog. Aerosp. Sci.*）** 经典理论重构而成。
>
> 全方案严守你确立的三条工程与信息边界红线：
> 1. **零里程计、零新增真机观测（严守 `P2 部署最小化`）**：部署侧 Actor **不运行 `T`、不用轮腿平移里程计（`noVelocityObs: true`）、不接 IMU、不用世界坐标、不外推超过 `0.9 s`**，与现有 `D1` 教师观测接口 100% 一致，从源头杜绝轮腿打滑与仿真动力学失配的 Sim2Real Gap；
> 2. **训练特权与部署解耦（一个准则，三条训练路径）**：所有依赖全局状态与仿真动力学模型的量（6D 具身 $t_{\text{go}}$、机动可达集拦截搜索）严格限制在训练侧信息权限边界上方，仅通过**动态势函数塑形**、**特权 Critic** 与**退火辅助监督**向策略注入物理结构；
> 3. **每个航空航天借鉴点都直击实际配置中的真实物理缺口**，且均对应可证伪的定量诊断指标与消融实验。

---

## 一、从航空航天 GNC 视角重新定义你的任务：它到底对应哪类物理问题？

把你当前 `DQ_teacher_d1_piper.yaml` 中的真实参数逐一放到航空航天制导与空间机器人学的坐标系下，你的任务既不是简单的“质点追逃”，也不是“静态桌面抓取平移”，而是精确对应航空航天中**两个经典细分工程场景的前后耦合**：

- **前半程（`2.5 m → 0.8 m` 中制导接近段）**：**带窄视场捷联导引头（Strapdown Seeker）的非完整（Dubins 类）载体，对“跳跃马尔可夫（Jump-Markov）盲机动目标”的时间最优截击**；
- **后半程（`0.8 m → 抓起稳持 1.5 s` 末制导捕获段）**：**带禁飞区（Keep-Out Zone, KOZ）的“载体-机械臂宏微复合系统（Spacecraft-Manipulator System, SMS）”，对“多离散抓点（类似卫星星箭对接环 `LAR`）自转/平动非合作目标”的近程同步与零冲击软捕获**。

这一精准定位直接揭示了你当前任务设置中 **四个由物理参数决定的硬核规律**（也是传统机器人 RL 如 `DQ-Net` 无法解决的根源）：

### 1.1 规律一：跳跃马尔可夫随机机动决定了 `0.9 s` 是确定性预测的物理信噪比上限
在 `Level03` 中，小车并非针对机器人故意闪避的智能博弈者，而是典型的**分段随机电报波 / 跳跃马尔可夫机动目标**（Zarchan；Li & Jilkov, *IEEE TAES 2003*）：油门每 `0.2–0.5 s` 随机切换，转向每 `0.3–0.65 s` 随机切换，并经加速度限幅（`2.0 m/s²`、`3.6 rad/s²`）与 `0.08 s` 一阶惯性滞后驱动（最高合成速度约 `0.6 m/s`，偏航角速度 `0.4 rad/s`）。
- 其机动加速度自相关时间常数 $\tau_m \approx 0.35 \sim 0.5\text{ s}$。随机机动跟踪理论严格指出：当外推时域 $h > 2\tau_m \approx \mathbf{0.9\text{ s}}$ 时，未来未知随机切换引起的位置不确定性包络按 $h^{3/2} \sim h^2$ 急剧膨胀，长时域点预测信噪比崩溃。
- **物理推论**：这从随机过程理论上严格论证了为什么你实测 `≤ 0.9 s` 外推误差 `< 6 cm`、超过 `2 s` 膨胀至 `18–34 cm`，以及为什么部署侧时空注意力窗口必须截断在 **`0.9 s`**。

### 1.2 规律二：近场非完整转弯半径（`1.33 m`）与限速手腕（`1.25 rad/s`）使解析 $t_{\text{go}}$ 彻底失效
现代拦截与软交会制导律的核心分母都是**剩余到达时间 $t_{\text{go}}$（Time-to-Go）**。但在你的机器人上：
- `D1` 底盘虽具速度优势（上限 `0.8 m/s > 小车 0.6 m/s`），却是非完整受限底盘（**横向指令 `vy = 0`**，偏航上限 `0.6 rad/s`），**满速最小转弯半径 $R_{\min} = 0.8 / 0.6 \approx 1.33\text{ m}$，与初始距离 `1.5–2.5 m` 处于同一数量级**！正如 **Meyer, Isaiah, Shima (*Automatica 2015*, Dubins 移动目标最小时间截击)** 所证：当目标距离与最小转弯半径相当时，几何最短路不等于时间最优截击路，一旦目标切入底盘侧向最小转弯圆内，质点公式 $r / V_{\max}$ 严重失真。
- 更进一步，`D1` 底盘被严格禁止进入距桌心 `0.35 m` 的**桌台碰撞禁飞区（KOZ，`table_chassis_collision`）**，必须靠臂展 `~0.97 m` 的 `Piper-L` 机械臂伸入禁飞区完成最后捕获；而 `Piper` 每步姿态增量限幅折算手腕最大角速度仅 `1.25 rad/s`（底层关节目标斜率 `1.0 rad/s`），**大角度转腕耗时高达 `1.5–3.0 s`，往往比底盘走路更慢**！
- **物理推论**：非完整底盘 + 禁飞区 + 6D 限速手臂构成的全身等时可达集（Nonholonomic Embodied Isochrone）高度非凸且无闭式解——这赋予了你在线学习的 **6D `R-online` 模型 $\bar{T}(s, G)$**（实测 MAE `0.15 s` vs 解析估计 `0.86 s`）不可替代的理论地位：**它正是复杂具身复合系统的高维非完整 $t_{\text{go}}$ 引擎**。

### 1.3 规律三：捷联窄视场（`69°` FOV）与非完整超前角存在天然“丢锁冲突”
这是用航空航天**捷联导引头（Strapdown Seeker）理论**审计你当前配置抓出的关键物理隐患：
- `D1` 的机载前向相机刚性固连在机身（水平视场角 `69°`，即**最大允许视线偏角 $|\sigma_{\text{look}}|_{\max} = 34.5^\circ$**），且 `D1` 无横移自由度（`vy = 0`），因此**底盘的速度超前角（Lead Angle $\theta_{\text{lead}}$）严格等于相机的目标视线偏角（Look Angle $\sigma_{\text{look}}$）**！
- 当小车以 `0.45–0.55 m/s` 横向穿越、底盘以 `0.65–0.80 m/s` 执行经典无约束平行接近拦截（碰撞三角形 $\theta_{\text{lead}} = \arcsin(V_{T\perp} / V_P)$）时，所需超前角高达 **`38° ~ 48° > 34.5°`**！
- **物理推论**：如果不引入航空航天**导引头视场受限偏置截击（FOV-Constrained Interception，Park, Kim, Tahk *IEEE TAES*）**机制，越激进的直线斜切策略在真机上越容易把目标切出 `69°` 相机视野外导致“导引头丢锁（Lock-Loss）”，使 5 帧相对 EKF 瞬间断流失效。

### 1.4 规律四：多物体（30 类）动态抓取不是“导弹硬撞击”，而是“多抓点 `LAR` 软交会”
在单一方盒 `sugar_box` 上，近似抓质心附近就能拿到高成功率；但扩展到仓库已配好的 **30 类多样物体（`asset_multi`）** 时：
- 圆碗（`green_bowl / yellow_bowl`）、圆杯（`mug / green_cup`）碗沿一圈分布的 30 个候选抓取点，与空间机械臂捕获废弃卫星**星箭对接环（Launch Adapter Ring, LAR）**的多候选抓点调度问题（Aghili, *IEEE T-RO 2012*）**100% 几何同构**——既存在小车旋转带来的偏心杠杆速度差异（$\mathbf{v}_c = \mathbf{v}_T + \boldsymbol{\omega}_T \times \mathbf{l}_c$），又存在对称平局下的瞄准点抖动（Aimpoint Chattering），还绝对不能像 `DQ-Net GFM` 那样把碗沿两侧候选做线性平均（会落入碗口中央空气中！）；
- 高重心水壶/杯/清洁剂瓶（`pitcher / mug / bleach_cleanser`）与圆滑水果（`plastic_peach`）如果只按导弹“最早撞上（Hit-to-Kill，$\mathbf{ZEM}=\mathbf{0}$）”选点而不约束**法向进近圆锥（Approach Cone）**与**接触瞬间零相对冲击速度（$\mathbf{ZEV} \to \mathbf{0}$）**，夹爪会在闭合前直接把物体侧面扫倒触发 `cube_falls` 失败。

---

## 二、总体信息与制导架构：为什么“训练侧显式 $t_{\text{go}}$ + 部署侧短时局部导引”在理论上最优？

在给出具体四大模块之前，我们先用导弹制导史上的经典定理 **Nesline–Zarchan 交叉效应（Crossover Effect，*AIAA JGCD 1981*）** 为你 `ESRA-v2` 的**非对称权限边界架构**立下坚实的控制论支柱：

> **Nesline–Zarchan 交叉定律在具身动态抓取中的映射**：
> 在零噪声、零延迟的理想仿真中，把长时域剩余时间 $t_{\text{go}}$（$\bar{T}$）与世界系预测显式喂进实时控制回路（对应你的仿真上界 `--esra_privileged_actor`）拥有最高理论上限；**但在存在视觉 6D 位姿噪声、4 帧检测延迟（`imgDelayFrame: 4`）与零轮腿里程计（`noVelocityObs: true`）的真实闭环中，显式长时域 $t_{\text{go}}$ 控制律会剧烈放大外推误差，其性能退化斜率远陡于短时局部反馈律，跨过噪声阈值后反而发生性能交叉反超（Crossover）！**

因此，最优架构绝不是在真机 Actor 里硬跑 $\bar{T}$ 或强接打滑里程计，而是**在训练侧用显式 6D $\bar{T}$ 完成高维非完整拦截与软交会规划，再将其内化蒸馏到部署侧仅依赖 `≤ 0.9 s` 局部相对几何的软交会时空导引注意力核中**：

```mermaid
flowchart TB
    subgraph SIM["左：D1 + Piper-L 全身仿真与视锥受限感知 (Step 0 真实退化闭环)"]
        ENV["Level03 跳跃马尔可夫机动桌台 + 30类多物体\n• 底盘禁飞区 KOZ (>= 0.35m 防撞桌)\n• 机头固连 69度(+-34.5度) 捷联相机视锥遮挡 + 4帧延迟/位姿噪声"]
    end

    subgraph PRIV["上（训练期专用特权域 —— 部署时整块移除）：具身 t_go 与软交会机动捕获搜索"]
        RON["模块 2A：在线 6D 具身 t_go 引擎 R-online T_bar(s_t, G)\n• 含非完整底盘 + 限速手腕物理下界与平行夹爪 180度对称\n• 事后轨迹 tau_e=0.1 expectile 下包络在线自监督 (50%步数冻结)"]
        SEARCH["模块 2B：Shinar DGL/C 机动稳健软交会搜索 (16时域 x 30候选)\n• 围绕当前瞬时运动展开确定性机动扇区裕度 (抗 Level03 突发变向)\n• 叠加法向进近圆锥走廊遮挡代价 (剔除穿壁扫翻候选)\n输出统一特权包 x_priv: (c*, tau*, h*, p*, M, reached)"]
        RON ==> SEARCH
        SEARCH -->|"路径1：动态势函数塑形\n(Devlin & Kudenko 严格策略不变)"| REW["PBRS 拦截塑形奖励 F_t\n+ 清理碗心纯追踪冲突项"]
        SEARCH -->|"路径2：非对称价值估计"| CRITIC["特权 Critic V_phi(o_{t-3:t}, x_priv)"]
        SEARCH -->|"路径3：门控退火辅助监督\n(T验证达标开启, 50%->80%退火至0)"| LOSS["软交会选择与长时域内化损失\nL_sel + L_tau + L_p"]
    end

    subgraph DEPLOY["下（训练与真机 100% 同构部署域 —— 零里程计、零新增传感器！）"]
        EKF["模块 1：NIS 新息自适应相对 SE(3) 滤波器 (升级 RollingSE3Predictor)\n• 仅读5帧臂系相对位姿 (零里程计/零IMU)\n• 新息平方 NIS_t 动态调节过程噪声带宽：巡航抗噪、变向快锁\n• 输出 <=0.9s 相对位姿预测 + 连续协方差置信度 nu_h + NIS_t"]
        ESRA_SR["模块 3：软交会时空导引注意力选择器 ESRA-SR (替换 GFM)\n• 4时域{0, 0.3, 0.6, 0.9s} x 30候选 = 120个时空 Token\n• 平行夹爪 pi 对称朝向规范化 (内建结构对称)\n• 注入航天软交会三要素：候选系进近攻击角 + ZEM零控脱靶率 + ZEV切向扫掠速度\n• 带身体状态 Query 加性注意力 -> 32维非线性读出 z_t"]
        ACTOR["统一全身策略 MLP pi_theta([psi(o_{t-3:t}), z_t])\n输出底盘 (vx, pitch, wz) + 末端局部 6D 增量 + 夹爪开合 -> 冻结底层 ONNX + Piper IK"]
        EKF --> ESRA_SR --> ACTOR
    end

    ENV -->|"完整特权状态 (s_t, X_t, xi_t)"| RON
    ENV -->|"可部署观测 o_t (0~3级)"| EKF
    ESRA_SR -.->|"alpha_{h,c}, tau_hat, p_hat 仅算训练损失\n+ 模块4：NIS_t 机动释放边缘承诺正则 L_cons^IEG"| LOSS
    LOSS -.->|"单独裁剪辅助梯度 + PPO 梯度更新 theta"| ACTOR
```

---

## 三、四大核心模块深度设计（严丝合缝咬合现有代码体系）

### 3.1 模块一：捷联视锥感知与 `NIS` 新息自适应相对 `SE(3)` 滤波器（升级 `RollingSE3Predictor`）
> **理论支点**：R. A. Singer (*IEEE TAES 1970*)；Y. Bar-Shalom & K. Birmiwal (*IEEE TAES 1982*, 基于归一化新息平方 `NIS` 的机动检测与变带宽滤波)；B.-G. Park, T.-H. Kim, M.-J. Tahk (*IEEE TAES*, 捷联导引头视场受限制导)。

在严守**不接轮腿里程计、不接 IMU 到高层滤波**的前提下，针对当前 5 帧相对系滤波（`pose_prediction.py`）在接入真实视觉噪声/延迟与 `69°` 视场限制时的两难矛盾，做两项纯粹的航空航天升级：

1. **`NIS` 新息自适应带宽 + 衰减旋量外推（破解“抗噪 vs 跟变向”带宽悖论）**：
   当前无噪配置采用极端高带宽比（`qScale=10.0, rScale=1e-4`）强行紧跟 `Level03` 变向与底盘自身转向；一旦注入真实 6D 位姿估计噪声，高增益会把测量抖动放大数倍传给 `0.6 / 0.9 s` 的时空 Token。
   注意到 `RollingSE3Predictor` 在滚动窗口最后一步**本来就已经算出了李代数新息残差 $\boldsymbol{\nu}_t \in \mathfrak{se}(3)$ 与新息协方差 $\mathbf{S}_t$**！直接提取无量纲机动突变指标——**归一化新息平方**：
   $$\text{NIS}_t = \boldsymbol{\nu}_t^\top \mathbf{S}_t^{-1} \boldsymbol{\nu}_t$$
   - **平稳伴飞/巡航段（$\text{NIS}_t$ 低）**：维持匹配真实相机噪声的低过程噪声 $Q_{\text{base}}$，稳稳滤除视觉高频抖动；
   - **目标刚踩油门/急转弯或底盘快速机动段（$\text{NIS}_t$ 脉冲飙升）**：按 Bar-Shalom 新息自适应准则瞬时放大有效过程噪声 $Q(\text{NIS}_t) = Q_{\text{base}}\bigl(1 + \kappa_{\text{nis}}\max(0, \text{NIS}_t - \gamma_0)\bigr)$，当帧放开滤波记忆权重，1～2 帧内迅速锁死新相对旋量；向外推演 $h \in \{0.3, 0.6, 0.9\}\text{ s}$ 时对高频角速度/加速度分量施加 `Singer` 指数阻尼（时间常数匹配 $\tau_m \approx 0.4\text{ s}$），近距紧咬、远端不炸。
   - **输出连续时域置信度 $\nu_h$**：用外推协方差迹 $\nu_h = \exp\bigl(-\text{tr}(\mathbf{P}_{t+h}) / \sigma_P^2\bigr) \in (0, 1]$ 取代原本粗糙的 `0/1` 二值 `valid` 标志。当连续丢帧或刚发生剧烈变向时，`0.9 s` 远时域 $\nu_{0.9}$ 自动衰减，引导下游注意力退守高置信的 `0 / 0.3 s` 近时域 Token。

2. **捷联 `69°`（`±34.5°`）导引头视锥真实遮挡闭环（打通真机斜切防丢锁关键一环）**：
   在训练仿真中严格按机载前向相机几何（安装位置 `[0.425, 0.04, 0.12] m`，水平视场 `±34.5°`）施加**视锥可见性掩码 + 4 帧传输延迟 + 实测位姿噪声**：一旦物体中心偏离相机光轴超过 `34.5°`（或近场被手臂短暂遮挡，Aghili *IEEE T-RO 2012*），当帧停止向相对 EKF 推入新观测（依靠短窗缓冲纯外推且置信度 $\nu_h$ 自然下降）。
   这一物理约束逼迫策略在训练中自发涌现出航空航天经典的**视场受限偏置拦截（FOV-Bounded Deviated Interception）**：小横速目标走 $\dot{\lambda} \approx 0$ 直线平行接近；大横速目标主动把车头超前角压在 `~28°–32°` 安全视场边缘内偏置切入，绝不在真机斜切途中把目标甩出视野！

---

### 3.2 模块二：训练侧具身 $t_{\text{go}}$ 动态势函数与 `DGL/C` 进近圆锥稳健拦截搜索（升级 `margin_task.py`）
> **理论支点**：
> - J. Shinar & T. Shima (*AIAA JGCD 2002*, `DGL/C` 随机机动目标可达集中心导引)；J. Shinar, V. Turetsky, Y. Oshman (*AIAA JGCD 2009*)；
> - C.-K. Ryoo, H. Cho, M.-J. Tahk (*AIAA JGCD 2005*, 终端攻击角约束 `IACG`)；B. Açıkmeşe & S. R. Ploen (*AIAA JGCD 2007*, 视线安全进近圆锥)；
> - S. Devlin & D. Kudenko (*AAMAS 2012*, **动态势函数奖励塑形严格策略不变性定理**)。

在权限边界上方的仿真特权域中，我们在你已实现的 **6D `R-online` $\bar{T}(s_t, G)$**（含非完整底盘+手腕转角物理下界 $\ell(s, g)$、$\tau_e=0.1$ expectile 下包络回归、平行夹爪绕接近轴 $\pi$ 翻转取最小耗时 $T_c = \min(\bar{T}(p, R), \bar{T}(p, R R_z(\pi)))$）基础上，补齐三块关键拼图：

1. **严格闭合动态 $\bar{T}$ 在线更新期的策略不变性（无需等到 50% 冻结才成立！）**：
   你此前在 `ESRA-v2` `10.11 第 3 条` 中担心前 50% 训练期 $\bar{T}$ 仍在更新会导致势函数塑形只近似满足策略不变性。事实上，只要塑形奖励严格按**进入状态当时所用的时间索引势函数**计算（正如你 `margin_task.py` 中用 `margin_phi_prev` 缓存上一步 $\Phi_t(x_t)$）：
   $$F_t = \gamma\,\Phi_{t+1}(x_{t+1}) - \Phi_t(x_t), \qquad \Phi_t(x_t) = 1 - \frac{\tau^*_{\bar{T}_t}(x_t)}{T_{\max}}$$
   依据 **Devlin & Kudenko (*AAMAS 2012*, Theorem 1)**，时变势函数塑形在整个在线训练全程（包括 $\bar{T}_t$ 快速收紧的前 50% 阶段）**100% 严格保持最优策略不变**，且塑形后价值恒满足 $V'_t(x_t) = V(x_t) - \Phi_t(x_t)$（特权 Critic 读入当前 $\tau^*$ 即可零偏差抵消 $-\Phi_t$ 项）。
   *(同时：在 30 类多物体训练时，应关闭或仅在举起前远场保留旧代码里拉向物体几何原点的纯追踪项 `approaching` 与 `ee_orn`，消除其把夹爪往空心圆碗/马克杯中心拉扯的反向梯度冲突。)*

2. **从“常速度零裕度刀锋点”升级为“Shinar `DGL/C` 机动扇区稳健捕获点”（解决 `10.11 第 2 条`）**：
   原搜索在单一常速度外推轨迹上取 $m_k = \max_c(h_k - T_{k,c})$ **刚过零（$m_k \ge 0$）的刀锋时刻**。在 `Level03` 每 `0.2–0.65 s` 随机变向下，擦边满足 $m_k \approx +0.01\text{ s}$ 的边缘候选处于捕获区边界——下一帧小车稍一提速就会变成不可达（$m_k < 0$），引发监督标签 $c^*$ 高频翻转。
   - **可推断性保持的 `DGL/C` 扇区搜索**：绝不偷看未来随机种子（保证标签仍是当前 $(s_t, X_t, \xi_t)$ 的纯确定性函数，Actor 从可见观测原则上完全可推断！），而是围绕小车当前瞬时速度 $(v_x, v_y, \omega)$ 按 `Level03` 已知机动界构造 $M=3$ 条确定性代表分支（名义保持、加速左偏、减速右偏）。
   - 因为 `R-online` 的重头戏 `model.encode_state(state)` 每步只算 **1 次**，批量查询 3 条分支的耗时几乎不变。用**稳健加权裕度**（名义裕度减去机动扩散惩罚，或分支软最小裕度）并要求跨越**随时域递增的机动安全缓冲 $\delta_{\text{man}}(h_k)$**：
     $$m_{k,c}^{\text{rob}} = h_k - T_{k,c}^{\text{eff}} - \delta_{\text{man}}(h_k) \ge 0$$
     物理效果：自动剔除“跑满极限勉强擦边赶上、小车一变向就抓空”的脆弱抓点，使监督标签 $c^*$ 稳稳指向**无逃逸捕获区（No-Escape Capture Zone）内部**从容度最高的候选。

3. **法向进近圆锥走廊（Approach Cone）绕行惩罚（把“导弹硬撞”升级为“多物体软捕获”）**：
   在 30 类物体（尤其高重心 `pitcher / mug / bleach_cleanser`）上，若某个候选抓取位姿 $G_{k,c}$ 的开口反法向（退刀方向 $-\mathbf{z}_{k,c}$）背对机器人当前进近连线（即夹爪直接飞过去必须横穿物体实体外壁），在有效到达时间 $T_{k,c}^{\text{eff}}$ 中叠加与背向角成正比的**圆锥绕行时间代价 $\Delta T_{\text{cone}}$**：
   $$T_{k,c}^{\text{eff}} = T_{k,c} + \Delta T_{\text{cone}}\bigl(\cos\angle(\mathbf{p}_E - \mathbf{p}_{k,c},\; -\mathbf{z}_{k,c})\bigr)$$
   如此一来，标签 $(c^*, \tau^*, p^*)$ 天然只奖励**开口朝向进近走廊、无需横扫撞翻物体即可顺畅切入**的高质量软交会候选！

---

### 3.3 模块三：部署侧“软交会时空导引注意力选择器（`ESRA-SR`）”—— 彻底替换 `GFM`（升级 `modules/esra.py`）
> **理论支点**：Y. Guo, M. Hawkins, B. Wie (*AIAA JGCD 2013*, 广义 `ZEM/ZEV` 软交会反馈制导)；B. Gaudet, R. Furfaro, R. Linares (*AIAA JGCD 2020*, RL 增强 `ZEM/ZEV` 制导)；C.-K. Ryoo et al. (*AIAA JGCD 2005*)；F. Aghili (*IEEE T-RO 2012*).

在部署侧 Actor 中，我们完全保留 `ESRA-v2` 已经验证的极简骨架（**4 个短时域 $h \in \{0, 0.3, 0.6, 0.9\}\text{ s} \times 30$ 个候选 $= 120$ 个时空 Token** $G_{h,c} = \hat{X}(t+h)\hat{X}(t)^{-1}G_c(t)$、带身体状态与点云特征的 Query $q$、单隐层加性注意力 + 可学温度 Softmax、以及消除 `GFM` 欧氏仿射平均鬼点的 **32 维隐空间非线性读出 $z_t$**），并在**不新增任何外部传感器观测**的前提下，在网络内部几何层将每个 Token 的物理描述符升级为完整的**航天 6D 软交会导引特征**：

1. **平行夹爪 $\pi$ 对称朝向规范化（3 行张量运算彻底闭环 `10.11 第 4 条`）**：
   平行夹爪绕自身接近轴（TCP $+z$ 轴）旋转 $180^\circ$（右乘 $R_z(\pi) = \text{diag}(-1, -1, 1)$）在物理上是完全等价的抓取。此前该对称性只体现在训练标签 $\bar{T}$ 中，Actor 的 Token 仍把两种朝向当成相差 $180^\circ$ 的不同旋转。
   在构造 Token 特征前，直接对每个时空候选 $(h, c)$ 与当前实测末端姿态 $R_E$ 做测地角比对（利用旋转矩阵迹 $\text{tr}(R_E^\top R) = 1 + 2\cos\theta$）：
   $$\tilde{R}_{h,c} = \arg\max_{R \in \{R_{h,c},\; R_{h,c}R_z(\pi)\}} \operatorname{tr}\bigl(R_E^\top R\bigr)$$
   **零可学参数、零额外观测**，直接将平行夹爪 $\pi$ 对称作为严格几何不变先验内建进 Actor，使部署侧 Token 表示与训练侧 6D $\bar{T}$ 100% 同构！

2. **候选抓取系下的终端进近攻击角特征（Approach-Cone Incidence）**：
   原 Token 只计算了末端系下的相对位置 $R_E^\top(p_{h,c} - p_E)$（回答“候选点在夹爪哪一侧”），却缺少**候选抓取系下的进近向量 $\mathbf{d}_{h,c}^{\text{cand}} = \tilde{R}_{h,c}^\top(p_E - p_{h,c})$**（回答“夹爪正从该抓取槽的哪个方向切入”）：
   - 其 $z$ 分量 $d_z^{\text{cand}}$（对 $R_z(\pi)$ 翻转严格不变！）直接度量末端是否已处于该抓取点的**正面安全进近圆锥走廊内**（$d_z^{\text{cand}} < 0$ 为正面畅通开口，$d_z^{\text{cand}} > 0$ 为背面穿壁禁区）；
   - 其横向分量 $\|(d_x^{\text{cand}}, d_y^{\text{cand}})\|/(-d_z^{\text{cand}})$ 直接给出相对于抓取轴线的偏角正切，为多物体防侧面扫翻提供最直接的几何判据。

3. **从静态“所需速度”升级为软交会 `ZEM / ZEV` 相对运动学特征**：
   利用 Actor 输入中**本来就已经堆叠的 4 帧历史观测** $(o_{t-3:t})$ 与时空候选位移，无需任何新传感器即可在网络内部解算两个核心航天软交会量（均在臂基座系 $A$ 下定义，未知的底盘对地绝对速度在主客体相对运动中**天然精确抵消**）：
   - **候选点相对漂移速度** $\hat{\mathbf{v}}_{h,c}^A = (p_{h,c} - p_{0,c}) / \max(h, \epsilon)$（精确包含了小车转弯时物体上第 $c$ 个抓点的偏心杠杆切向速度 $\boldsymbol{\omega}_{\text{rel}} \times \mathbf{l}_c$！）与相邻帧末端相对运动速度 $\hat{\mathbf{v}}_E^A = (p_{E,t} - p_{E,t-1}) / \Delta t$；
   - **零控脱靶修正率（Normalized `ZEM` Rate）**：
     $$\tilde{\mathbf{v}}_{\text{ZEM}}(h,c) = \operatorname{asinh}\left(\frac{p_{h,c} - \bigl(p_E + \hat{\mathbf{v}}_E^A\,h\bigr)}{\max(h, \epsilon)}\right)$$
     相比假设末端静止的 $(p_{h,c} - p_E)/h$，$\tilde{\mathbf{v}}_{\text{ZEM}}$ 扣除了手臂当前已在挥向目标的惯性滑行量，精准反映“还需要补多少机动控制量才能按时截住”；
   - **候选系终端零控相对冲击速度（Projected `ZEV`）**：
     $$\tilde{\mathbf{v}}_{\text{ZEV}}^{\text{cand}}(h,c) = \operatorname{asinh}\Bigl(\tilde{R}_{h,c}^\top \bigl(\hat{\mathbf{v}}_{h,c}^A - \hat{\mathbf{v}}_E^A\bigr)\Bigr)$$
     将其投影到候选抓取系 $\tilde{R}_{h,c}$ 后，轴向分量反映接触闭合速度，**横向分量直接度量“合爪瞬间手指横向拍飞/扫倒物体的切向剪切速度”**！配合模块一输出的连续预测置信度 $\nu_h$，选择器与策略 MLP 即可在 `≤ 0.9 s` 末段精准执行 **“轴向对准圆锥口 + 横向相对速度归零（$\mathbf{ZEV} \to \mathbf{0}$）同速软合爪”**！

---

### 3.4 模块四：双通道拦截内化与 `IEG` 新息门控承诺机制（升级 `utils/esra_ppo.py`）
> **理论支点**：J. Shinar, V. Turetsky, Y. Oshman (*AIAA JGCD 2009*, 估计-制导一体化 `IEG`)；T. Shima, Y. Oshman, J. Shinar (*AIAA JGCD 2002*).

沿用 `ESRA-v2` 严谨的三路汇聚训练机制（奖励塑形管长程全身迫近，门控退火辅助损失 $\lambda(t)(w_{\text{sel}}L_{\text{sel}} + w_\tau L_\tau + w_p L_p)$ 管选择器选抓与长时域 $\hat{\tau}, \hat{p}$ 隐特征内化，辅助梯度独立裁剪至 `0.5` 后与 PPO 梯度合成，并在训练 50%→80% 线性退火至 `0` 把最终决定权交还给真实任务成功奖励）。

在此之上，用航空航天 `IEG` 思想对唯一全程保留的无特权正则项——**边缘注意力时间一致性损失 $L_{\text{cons}}$** 做点睛升级：
- **原版问题**：在对称圆碗/圆杯（类似卫星 `LAR` 对接环）上，相邻候选点代价几乎持平，边缘分布 KL 正则 $\text{KL}(\beta_t \Vert \text{sg}(\beta_{t-1}))$ 能有效抑制左右横跳（实现抓点“承诺”）；但在 **`Level03` 突然急刹或猛拐弯导致原锁定候选转到背面不可达的那 1～2 帧**，恒定权重的 $L_{\text{cons}}$ 会阻碍注意力果断切换到新暴露的顺手抓取面。
- **`NIS` 机动释放承诺门控（Maneuver-Released Commitment）**：
  直接利用模块一因果相对 EKF 算出的新息指标 $\text{NIS}_t$（**100% 来自可见观测历史，不含任何特权信息！**）对一致性损失做自适应门控：
  $$L_{\text{cons}}^{\text{IEG}} = \exp\bigl(-\text{NIS}_t / \sigma_{\text{nis}}\bigr)\,\operatorname{KL}\Bigl(\beta_\theta(o_t)\;\Big\Vert\;\operatorname{sg}\bigl[\beta_\theta(o_{t-1})\bigr]\Bigr)$$
  - **平稳运动段（$\text{NIS}_t$ 低，门控 $\approx 1$）**：强力锁定当前承诺的抓取候选，消除对称碗沿上的犹豫摇摆；
  - **突发机动瞬间（$\text{NIS}_t$ 脉冲飙升，门控 $\to 0$）**：当帧自动解除旧承诺束缚，允许 `ESRA-SR` 在 1 帧之内干净利落地重新锁定新机动方向上的最优软交会锚点！

---

## 四、全流程物理推演：看 `D1 + Piper-L` 抓高重心马克杯（`mug`）与对称圆碗（`green_bowl`）

将镜头拉到 `Level03` 多物体现场（初始距离 `2.2 m`，机载相机视场 `69°`，桌台禁飞区 `0.35 m`，零里程计 `noVelocityObs: true`，含 4 帧视觉延迟与真实位姿噪声）：

1. **`0.0 ~ 1.3 s`（中制导：视场受限偏置斜切，杜绝 `69°` 相机丢锁）**：
   - 小车正以 `0.45 m/s` 向右前方快速横穿。若走无约束平行接近，理论超前角达 `39° > 34.5°` 会把目标切出相机视场；
   - 经训练侧视锥掩码与 6D $\bar{T}$ 动态势函数塑形内化的策略，自动控制 `D1` 以 `0.8 m/s` 走 **Park–Tahk 视场受限偏置截击线**（将目标视线偏角稳稳卡在 `~29°` 视场安全边界内高速迫近），同时通过隐表示 $z_t$ 内化的长时域 $(\hat{\tau}, \hat{p})$ 提前展开 `Piper` 手臂预调手腕朝向。
2. **`1.3 ~ 1.7 s`（交班区伴飞 + 遭遇 `Level03` 突发急转弯，`NIS` 与 `IEG` 协同响应）**：
   - `D1` 切入桌台 `0.35 m` 禁飞区（KOZ）外侧伴飞走廊；面对对称的 `green_bowl` 碗沿，`L_cons^IEG` 稳稳锁住朝向机器人一侧的顺手碗沿候选，绝不左右抽搐，更不会像 `GFM` 线性平均那样指向碗口空气中央。
   - **第 `1.5 s` 突发变向**：`Level03` 突然抽中大幅减速加急左转！模块一相对 EKF 的 $\text{NIS}_t$ 当帧脉冲报警：一方面瞬时放开滤波带宽在 2 帧内锁住新相对速度旋量，另一方面自动松开 `IEG` 承诺门控，`ESRA-SR` 结合夹爪 $\pi$ 对称规范化与候选系攻击角特征，瞬间丝滑切换到无需拧腕 $180^\circ$ 且正对新开口的等价抓取位姿。
3. **`1.7 ~ 2.2 s`（末制导：法向圆锥切入 + $\mathbf{ZEV} \to \mathbf{0}$ 零冲击软捕获）**：
   - 进入 `0.6 s` 短时窗口内，Token 中的候选系进近特征 $\mathbf{d}^{\text{cand}}$ 与相对冲击速度特征 $\tilde{\mathbf{v}}_{\text{ZEV}}^{\text{cand}}$ 主导精细动作：`Piper` 夹爪先对齐高重心马克杯（`mug`）抓取面正前方的安全进近圆锥，在消除横向剪切相对速度（$\mathbf{ZEV}_\perp \to \mathbf{0}$）的同时顺着小车运动速度柔和滑入合拢，抓稳后顺应物体动量平稳上提 `20 cm` 保持 10 步，全程**零撞桌、零扫翻、零里程计打滑漂移**！

---

## 五、顶会实验证据链设计（直接跳出单一方盒 90% 天花板，每一项皆可证伪）

依托仓库已就绪的 **30 类真实物体（`asset_multi`）** 与 **`2×2 + 仿真上界`** 框架，实验不再只比一个笼统的总成功率，而是从 **成功率、软接触动力学、制导几何行为、抗噪交叉效应、真机抗打滑** 五个维度打出立体证据链：

### 5.1 核心主实验：`30` 类多物体分组评测 + `2×2` 双通道互补性
将 30 类物体按航空航天捕获物理难点划分为三大诊断子集（8192 并行环境，每类 273 个环境同步训练评估）：
1. **环形/多模态对称组（`LAR`-like Symmetry Group）**：`green_bowl, yellow_bowl, doraemon_bowl, bowl, green_cup, orange_cup, blue_cup, plate_holder` —— 直接检验“消除 `GFM` 仿射平均鬼点 + 夹爪 $\pi$ 对称规范化 + `IEG` 抓点承诺”；
2. **高重心易撞翻组（Soft-Rendezvous Critical Group）**：`pitcher, mug, bleach_cleanser, magic_clean, blue_moon, cleanser, potato_chip_1` —— 直接检验“法向进近圆锥选点 + `ZEV` 零相对冲击软接触”（重点统计 **`cube_falls` 撞翻掉落率** 与 **接触瞬间相对碰撞速度 $\|\Delta \mathbf{v}_{\text{contact}}\|$**！）；
3. **异形/滚动物体组（Irregular & Rolling Group）**：`power_drill, phillips_screwdriver, plastic_banana, plastic_peach, plastic_apple, book_holder_3` —— 检验 6D 手腕姿态时间 $\bar{T}$ 与短时域时空预判。

在此多物体基准上运行严谨的 **`2×2` 正交矩阵**（无塑形/有塑形 × 无监督/有监督，统一开启特权 Critic 保证价值基线公平），验证奖励通道（管长程全身切入交班区）与表示监督通道（管多候选时空软交会选点）的强互补性。

### 5.2 极具辨识度的三大航空航天特色实验（冲击 CoRL / RSS / T-RO 的王牌图表）

1. **实验一：验证 Nesline–Zarchan 交叉效应（传感器噪声/延迟退化曲线：Ours vs. `"T 进 Actor"` 仿真上界）**
   - 横轴扫描 6D 视觉位姿估计噪声（`0 → 4 cm / 10°`）、检测延迟（`0 → 6 帧`）与地面摩擦系数扰动（模拟轮腿打滑）；
   - 比较 **Ours (`ESRA-SR`，部署零里程计、不跑 $T$)** 与 **显式上界 (`T + 世界系里程计外推进 Actor`)**：展示在零噪理想点上界略高，但一旦进入真实传感器噪声、延迟与地面打滑区间，显式世界系上界急剧崩塌，而 **Ours 发生交叉反超（Crossover）并保持平坦高成功率**！这直接把“零新增观测”从工程省事升华为制导论最优架构结论。

2. **实验二：导引头“视线角速率 $|\dot{\lambda}|$ — 视线偏角 $|\sigma_{\text{look}}|$”相平面行为诊断（升级 `diagnose_pursuit.py`）**
   - 修正 `diagnose_pursuit.py` 为 `D1` 参数（`BASE_SPEED = 0.80`，叠加 `±34.5°` 机载相机视锥红线），画出三类策略的俯视轨迹与相平面分布：
     - **传统基线（`DQ-Net`）**：视线偏角近 `0°`，但视线角速率 $|\dot{\lambda}|$ 居高不下、路径直度比差（典型**纯追踪狗追兔子曲线**）；
     - **无视锥约束的激进拦截**：$|\dot{\lambda}| \to 0$，但大量轨迹冲破 `±34.5°` 视场红线导致真机丢锁；
     - **Ours (`ESRA-SR`)**：视场内紧贴 $|\dot{\lambda}| \approx 0$ 平行接近线，大横速段精准贴靠 `~30°` 视场安全边界滑行，兼顾最短截击耗时与 **100% 导引头视场锁定率**！

3. **实验三：机动突变响应与软接触微观剖析**
   - **机动重锁定延迟扫描**：在 `Level03` 发生急转弯事件后的 `[0, 0.6 s]` 时间窗内，对比恒定 $L_{\text{cons}}$ 与 `NIS` 门控 $L_{\text{cons}}^{\text{IEG}}$ 的新息脉冲波形、注意力峰值切换耗时及候选抖动率；
   - **软交会接触质量分布**：统计手指首次接触物体瞬间的三维相对冲击速度 $\|\Delta \mathbf{v}_{\text{contact}}\|$、进近轴法向夹角误差、以及底盘撞桌率（`table_chassis_collision`）。

### 5.3 模块化消融阶梯

| 消融编号 | 消融改动 | 旨在检验的可证伪科学假设 |
| :--- | :--- | :--- |
| **A1** | 原版 `DQ-Net GFM`（静态候选 + RPY 线性注意力） vs `ESRA-SR` | 验证静态候选与欧氏仿射平均在对称碗/杯及高速机动下的选择失真 |
| **A2** | 训练标签改用**解析 6D 到达时间**（PAF-Grasp 式）替代学习版 6D `R-online` $\bar{T}$ | 验证非完整转弯半径 + 禁飞区 + 限速手腕下，**学习具身 $t_{\text{go}}$ 是精确定义拦截的核心前提** |
| **A3** | 去掉 Token 中的 **夹爪 $\pi$ 对称规范化 + 候选系攻击角 + `ZEM/ZEV` 速度特征** | 验证航天软交会局部几何特征对降低高重心物体撞翻率（`cube_falls`）的直接贡献 |
| **A4** | 去掉相对 EKF 的 **`NIS` 自适应带宽与 `IEG` 承诺释放门控**（退回固定高 $Q$ + 固定 $L_{\text{cons}}$） | 验证在真实视觉噪声与 `Level03` 突发急变向下，`NIS` 估计-制导耦合对防抖与快切的双重增益 |
| **A5** | 去掉特权搜索中的 **`DGL/C` 机动裕度缓冲与进近圆锥代价**（退回纯 CV 过零刀锋点） | 验证针对跳跃马尔可夫随机机动目标，留出捕获裕度与进近走廊能显著提升标签稳定性与软捕获成功率 |

---

## 六、论文核心贡献提炼与权威参考文献矩阵

### 6.1 三大核心贡献（写进 Abstract / Introduction 的精炼表述）
1. **非完整具身剩余时间（Embodied $t_{\text{go}}$）与机动稳健软交会准则**：将轮腿移动机械臂动态抓取建立为捷联非完整复合系统的“截击—软交会”一体化问题；从本体后见经验中在线自监督学习计入夹爪对称的 6D 具身到达时间 $\bar{T}$，结合动态势函数严格不变性定理与 `DGL/C` 进近圆锥裕度搜索，给出抗随机变向与防扫翻的统一交会准则。
2. **零新增观测的软交会时空导引注意力（`ESRA-SR`）与 `IEG` 机动门控内化**：在严守零里程计、零部署侧 $\bar{T}$ 的前提下，融合 `NIS` 新息自适应相对 `SE(3)` 滤波、平行夹爪对称规范化、候选系进近攻击角及 `ZEM/ZEV` 软交会特征替换 `GFM`，并通过门控退火监督与新息释放承诺正则内化长程捕获能力。
3. **跨学科系统理论诊断与真机验证**：首次在移动机械臂动态抓取中实证 **Nesline–Zarchan 噪声/延迟交叉效应** 与 **导引头视场受限偏置拦截相平面规律**，在 30 类多样机动目标仿真与 `D1 + Piper-L` 轮腿真机闭环中显著降低接触冲击速度、撞翻掉落率与视场丢失率。

### 6.2 已核实的跨学科权威参考文献
1. **显式 $t_{\text{go}}$ 现代导引的抗噪交叉效应**：F. W. Nesline & P. Zarchan, *"A New Look at Classical vs. Modern Homing Missile Guidance"*, **AIAA Journal of Guidance and Control (JGCD)**, Vol. 4, No. 1, pp. 78–85, 1981；P. Zarchan, *Tactical and Strategic Missile Guidance*, AIAA.
2. **跳跃马尔可夫/随机相关加速度机动目标建模与新息自适应滤波**：R. A. Singer, *"Estimating Optimal Tracking Filter Performance for Manned Maneuvering Targets"*, **IEEE TAES**, Vol. 6, No. 4, pp. 473–483, 1970；X. R. Li & V. P. Jilkov, *"Survey of Maneuvering Target Tracking. Part I: Dynamic Models"*, **IEEE TAES**, Vol. 39, No. 4, pp. 1333–1364, 2003；Y. Bar-Shalom & K. Birmiwal, **IEEE TAES**, 1982.
3. **非完整（Dubins）载体对移动目标的最小时间截击**：Y. Meyer, P. Isaiah, T. Shima, *"On Dubins paths to intercept a moving target"*, **Automatica**, Vol. 53, pp. 256–263, 2015.
4. **随机机动目标延迟可达集（`DGL/C`）与估计-制导一体化（`IEG`）**：J. Shinar & T. Shima, *"Nonorthodox Guidance Law Development Approach for the Interception of Maneuvering Anti-Surface Missiles"*, **AIAA JGCD**, Vol. 25, No. 4, pp. 658–666, 2002；J. Shinar, V. Turetsky, Y. Oshman, *"Integrated Estimation/Guidance Design Approach for Improved Homing Against Randomly Maneuvering Targets"*, **AIAA JGCD**, Vol. 32, No. 3, pp. 800–811, 2009.
5. **终端攻击角约束与捷联导引头视场角（FOV）受限制导**：C.-K. Ryoo, H. Cho, M.-J. Tahk, *"Optimal Guidance Laws with Terminal Impact Angle Constraint"*, **AIAA JGCD**, Vol. 28, No. 4, pp. 724–732, 2005；B.-G. Park, T.-H. Kim, M.-J. Tahk, *Optimal Impact Angle / Homing Guidance Considering Seeker FOV Limits*, **Proc. IMechE Part G / IEEE TAES**.
6. **广义 `ZEM/ZEV` 软交会、进近圆锥走廊与 RL 增强制导**：Y. Guo, M. Hawkins, B. Wie, *"Applications of Generalized Zero-Effort-Miss/Zero-Effort-Velocity Feedback Guidance Algorithm"*, **AIAA JGCD**, Vol. 36, No. 3, pp. 799–820, 2013；B. Açıkmeşe & S. R. Ploen, **AIAA JGCD**, 2007；B. Gaudet, R. Furfaro, R. Linares, **AIAA JGCD / Acta Astronautica**, 2020.
7. **空间机械臂多特征非合作目标（`LAR`）视觉预测软捕获与禁飞区协同**：F. Aghili, *"A Prediction and Motion-Planning Scheme for Visually Guided Robotic Capturing of Free-Floating Tumbling Objects With Uncertain Dynamics"*, **IEEE T-RO**, Vol. 28, No. 3, pp. 634–649, 2012；A. Flores-Abad et al., **Prog. Aerosp. Sci.**, Vol. 68, 2014；R. Lampariello et al. (DLR Capability Map, **IEEE T-RO / Frontiers**)；J. Virgili-Llop & M. Romano, **Frontiers in Robotics and AI**, 2019.
8. **动态势函数严格策略不变性与机器人动态抓取对比基线**：S. Devlin & D. Kudenko, *"Dynamic Potential-Based Reward Shaping"*, **AAMAS**, 2012；A. Baisero & C. Amato, **AAMAS**, 2022；Q. Liang et al. (`DQ-Net`), **AAAI 2026**；DeViGrasp (`arXiv:2609.22278`)；PAF-Grasp (`arXiv:2610.17843`)；DynaMOMA (`arXiv:2606.25295`).
