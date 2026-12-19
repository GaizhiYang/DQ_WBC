# EKF 与 ITG 的相邻研究

[返回算法建议](../../EKF与ITG如何结合_20261218.md) · [导入 10 篇核心文献的 BibTeX](references.bib) · [优先读哪些](#reading) · [其他可参考的方法](#prior)

## 已有方法怎么搬到这个仓库

传送带实机优先看 [Khalid 等的图 2 和式（1）](https://www.iris.sssup.it/bitstream/11382/592394/1/Grasping_on_Time_A_Time-Controlled_Dynamic_Grasp_Planning_With_Limited_Jerk_and_Online_Adaptation_for_Moving_Objects.pdf#page=3)。如果只拿走一份源码，建议用 [Akinola、Xu 等，IROS 2021 的项目](https://github.com/jingxixu/dynamic-grasping)。[算法 1](https://arxiv.org/pdf/2103.10562#page=3) 介绍整个流程，代码里的定时抓取分支给了具体的开合与跟随安排。

| 按什么问题找 | 阅读位置 | 借法 |
|---|---|---|
| 如何把传送带的运动、机械臂执行和闭爪放到同一条时间线上 | [Khalid 等，Grasping on Time，IEEE RA-L 11(8)，9199–9206，2026](https://doi.org/10.1109/LRA.2026.3703240) · [开放全文，图 2、式（1）](https://www.iris.sssup.it/bitstream/11382/592394/1/Grasping_on_Time_A_Time-Controlled_Dynamic_Grasp_Planning_With_Limited_Jerk_and_Online_Adaptation_for_Moving_Objects.pdf#page=3) · [实机，图 9、表 II](https://www.iris.sssup.it/bitstream/11382/592394/1/Grasping_on_Time_A_Time-Controlled_Dynamic_Grasp_Planning_With_Limited_Jerk_and_Online_Adaptation_for_Moving_Objects.pdf#page=7) | RGB-D 测位置，匀速 KF 估速度，规划器检查剩余时间。把平行夹爪的闭合延迟与到达时间分开测。先借用未知匀速、随机起点、启停、运行中变速四种测试，速度与夹爪响应按 D1 和 Piper 重测。 |
| EKF 预测怎样交给全身策略 | [Ma 等，Learning coordinated badminton skills for legged manipulators，Science Robotics 2025](https://doi.org/10.1126/scirobotics.adu3922) · [表 S3](https://arxiv.org/html/2505.22974v1#Sx6.T3) · [式 S3–S6](https://arxiv.org/html/2505.22974v1#Sx6.E3) · [实机视频](https://sites.google.com/view/legged-racket-sport/home) · [实验数据](https://zenodo.org/records/15242151) | Actor 看到交会指令与倒计时，Critic 额外看到预测误差。位置、姿态和速度在击球当步评。可以把击球时刻换成 ITG 选出的接触时刻，把速度参照换成物体抓点的水平速度。 |
| 旋转物体的抓点怎样跟随 | [Aghili，Adaptive Visual Servoing for On-Orbit Servicing，图 2](https://arxiv.org/pdf/2409.05295#page=4) · [式（36c）](https://arxiv.org/pdf/2409.05295#page=12) · [表 1](https://arxiv.org/pdf/2409.05295#page=15) | 卡尔曼估计后选交会时间，要求同一时刻位置和速度都对上。分别统计位置误差和相对速度。Piper 先限定水平分量，保留下探和举起动作。按所读 arXiv 版本著录。 |
| 四足机器人用容器接球 | [Zhu 等，Spatiotemporal Agility，§3.1、式（4）和 §4.1](https://arxiv.org/html/2608.06907v1) | 真实 Go2 背部固定篮筐，KF 预测网球到达位置与时间，用剩余时间控制位置奖励生效区间。如果改成臂端杯子，改测球穿过杯口平面时杯心的位置误差，另外统计接住后是否留在杯里。原文的仿真统计允许弹出。 |
| 从静止点的到达时间求移动目标的拦截时间 | [Bowling 与 Veloso，Motion Control in Dynamic Multi-Robot Environments，§3.3](https://www.cs.cmu.edu/~mmv/papers/99cira-mike.pdf#page=3) · [图 5](https://www.cs.cmu.edu/~mmv/papers/99cira-mike.pdf#page=4) | 在离散未来点上查一次机器人到达时间，选首个可行点。这里的“首个”不能写成“余量最大”。 |
| 接近移动物体时，何时需要更换会合点 | [Hujic 等，The Robotic Interception of Moving Objects in Industrial Settings，§IV-B，图 7–8](https://cimlab.mie.utoronto.ca/wp-content/uploads/2016/11/Hujic-1998-The-robotic-interception-of-moving-objects-in-industrial-settings-strategy-development-and-experiment.pdf#page=8) | 更新轨迹时先比较旧会合点和新轨迹的空间关系与容差。修改尚未执行的部分，维持轨迹连续。可把位置容差换成经动捕回放测得的横向容差。 |
| 传送带物体何时会离开工作区 | [Singh 等，DYNAMIT，MERL 技术报告 TR2026-146，第 6 页，式 6–7](https://merl.com/publications/docs/TR2026-146.pdf#page=6) | 匀速外推，估手到物体上方的时间，再按新位置重算。取“手到达”和“目标进入工作区”的较晚时刻，必须早于目标离开。移动底盘不能直接套固定底座半径，可以让模拟器同时预测底盘位姿，或用传送带边缘给出离开时间。 |
| 如何加准备时间，何时可以慢一点 | [PAF-Grasp，§3.4 和附录 D](https://arxiv.org/html/2610.17843v1) | 先过滤来不及和不可行的接触。快任务偏向到达耗时小的候选，慢任务可以在可行时刻的排序上选一个相对位置。其选择准则与“永远取最早时刻”有区别。 |
| 选择预测时长，然后闭爪跟随 | [Akinola、Xu 等，预测时长](https://github.com/jingxixu/dynamic-grasping/blob/5c1e01f1582f25fe6d7d4058ce63a637fb0f6507/src/dynamic_grasping_pybullet/dynamic_grasping_world.py#L1496-L1510) · [时序控制](https://github.com/jingxixu/dynamic-grasping/blob/5c1e01f1582f25fe6d7d4058ce63a637fb0f6507/src/dynamic_grasping_pybullet/dynamic_grasping_world.py#L759-L817) · [实验视频](https://crlab.cs.columbia.edu/dynamic_grasping/) | 先按距离决定看多远。在同一个物体坐标系抓点上生成接触、闭合完成两个世界系位置。用 EKF 位姿重建这两点，转动造成的抓点平移也会保留。 |
| 怎么用预测训练移动机器人 | [DynaMOMA，§3.3 和表 1](https://arxiv.org/html/2606.25295v1) | 将预测接入移动底盘与机械臂策略，用距离决定奖励参考当前还是未来。可先复用它的加权方式，再考虑改成可达时间。该论文在同一框架内也比较了 KF 和线性外推。 |
| 遮挡期间怎样保持物体位姿 | [KARL，§IV-B.2](https://arxiv.org/html/2506.15945v1) · [滤波状态与更新](https://github.com/arc-l/karl/blob/faeeee06b86208de7a3a27596168272e4372797b/vsg_tracking/kalman_filter.py#L17-L93) · [实机测量接入](https://github.com/arc-l/karl/blob/faeeee06b86208de7a3a27596168272e4372797b/vsg_tracking/live_demo_ros.py#L206-L212) | 在世界系维持滤波器，视觉丢失时接管。Piper 动捕实验应记录真实采集时刻和最后观测年龄，避免把丢帧前的旧测量当成新测量重复压低协方差。 |
| 临时加减速，单个滤波器容易滞后 | [FilterPy 的 IMMEstimator](https://filterpy.readthedocs.io/en/latest/kalman/IMMEstimator.html) · [开源教材](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python) | 用状态维数一致的慢、快两套运动滤波器，按最近观测的似然更新模式权重。先对世界系平移做，再给两套预测分别查 T。当前仓库的短窗 SE(3) 估计没有这个模式切换，直接对两个四元数做欧氏加权也不合适。 |
| 目标落在哪里和什么时候落下同时不确定 | [Olin 等，Think Fast，§IV–V](https://arxiv.org/html/2512.01108v1) | 该文用自适应 KF 估计穿越平面的时间与位置联合分布。接球可以直接参考。抓移动物体可保留几个有可能的到达时间，避免看到一个预测点就锁死。 |
| 怎么从普通轨迹学习到达时间 | [Tiofack 等，ICML 2026，SVL](https://proceedings.mlr.press/v306/tiofack26a.html) · [CTPS](https://www.mdpi.com/2073-431X/15/10/686) | SVL 学到达时间分布，处理尚未观察到结果的截断轨迹。CTPS 用限制平均时间构造势函数。这里试的是 0.9 秒内首次进入移动抓点邻域的分档概率，原奖励未变。 |
| 怎样验证等一拍的实际代价 | [Omidi 等，Time-Indexed Skill Success Models](https://arxiv.org/abs/2611.07964) | 对同一起点生成多个技能启动延迟的分支，物理过程继续走。本文档的模拟只去掉一次高层的手臂增量和底盘指令，动作、传感、夹爪延迟需要分别验证。 |

[本地两局可运行示例](borrow.py) · [算法与实验汇总](../../EKF与ITG如何结合_20261218.md) · [复现细节](README.md)

以下保留广泛检索的原始排序、分库计数与错误记录。直接相关的方法优先以上表为准。


## 检索记录

开头按用途整理的文献含人工补查。下方数量只统计这批数据库结果，补查不计入排名。

per-source hits: arxiv=30, dblp=0, open_alex=30, openreview=0, semantic_scholar=10, crossref=30 · 94 unique (6 cross-source duplicate records merged) · 25 filtered as irrelevant

按原始顺序保留 69 项，序号为原排名。核过题名和可得摘要，缺摘要且难以排除的标 †，仅作线索。检索会混入邻域工作。[未筛选的 94 项元数据](search_index.json)保留题名、出处、作者、排名和链接，未转载摘要。OA、CR、SS 分别代表 OpenAlex、Crossref、Semantic Scholar。Score 是关键词分。引文数为接口快照，0 也可能代表没有返回统计。

DBLP 的三次响应都未能解析，OpenReview 和 Semantic Scholar 有查询遇到限流，前两库没有贡献条目。[错误记录](#errors)附后。单独通过原文查证的工作另列，检索未覆盖全部先例。

| # | Title | Date | Venue | Citations | Score | Sources |
|---:|---|---|---|---:|---:|---|
| [1](https://arxiv.org/abs/2606.25295) | DynaMOMA: Instantaneous Prediction of Grasp Poses for Mobile Manipulation of Dynamic Objects | 2026-06 | arXiv | 0 | 8 | arXiv |
| [2](https://doi.org/10.1109/tcst.2025.3533378) | Robust Predictive Motion Planning by Learning Obstacle Uncertainty | 2025-02 | IEEE Transactions on Control Systems Technology | 25 | 7 | OA |
| [3](https://doi.org/10.1109/LRA.2025.3557746) | Dynamic Behavior Cloning With Temporal Feature Prediction: Enhancing Robotic Arm Manipulation in Moving Object Tasks | 2025-06 | IEEE Robotics and Automation Letters | 17 | 7 | SS |
| [4](https://arxiv.org/abs/2502.05916) | Adaptive Grasping of Moving Objects in Dense Clutter via Global-to-Local Detection and Static-to-Dynamic Planning | 2025-02 | IEEE International Conference on Robotics and Automation | 3 | 7 | SS, arXiv |
| [5](https://doi.org/10.35266/1999-7604-2025-2-8) | Reinforcement learning-based method for grasping moving object with robotic manipulator | 2025 | Proceedings in Cybernetics | 0 | 7 | SS |
| [6](https://arxiv.org/abs/2410.08065) | Dynamic Object Catching with Quadruped Robot Front Legs | 2024-10 | arXiv | 0 | 7 | arXiv |
| [7](https://arxiv.org/abs/2610.35851) | Nonprehensile Robotic Catching Using Virtual Constraints | 2026-10 | arXiv | 0 | 7 | arXiv |
| [8](https://doi.org/10.26583/sv.18.1.07) | Neural Network-Based Dynamic Grasping of Moving Objects with Robotic Manipulators | 2026-03 | Scientific Visualization | 0 | 7 | CR |
| [9](https://doi.org/10.1109/icra55743.2025.11127888) | vMF-Contact: Uncertainty-Aware Evidential Learning for Probabilistic Contact-Grasp in Noisy Clutter | 2025-05 | Proceedings - IEEE International Conference on Robotics and Automation/Proceedings | 17 | 6 | OA |
| [10](https://doi.org/10.1109/lra.2024.3504792) | MotionGrasp: Long-Term Grasp Motion Tracking for Dynamic Grasping | 2024-11 | IEEE Robotics and Automation Letters | 14 | 6 | OA |
| [11](https://arxiv.org/abs/2410.03509) | GAP-RL: Grasps as Points for RL Towards Dynamic Object Grasping | 2024-11 | IEEE Robotics and Automation Letters | 13 | 6 | OA, arXiv |
| [12](https://doi.org/10.1109/iros60139.2025.11247333) | Consensus-Driven Uncertainty for Robotic Grasping based on RGB Perception | 2025-10 | IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS) | 3 | 6 | OA |
| [13](https://arxiv.org/abs/2605.28330) | Chance-Constrained MPPI under State and Dynamic Object Prediction Uncertainty and the Evaluation of Collision Risk Calibration | 2026-05 | arXiv.org | 1 | 6 | SS |
| [14](https://doi.org/10.36227/techrxiv.173030510.07671421/v1) | VATNet: Multi-Task Trajectory Prediction with Velocity, Angle, and Uncertainty-Weighted Losses | — | — | 1 | 6 | CR |
| [16](https://doi.org/10.3389/fnbot.2024.1460255) | KalmanFormer: using transformer to model the Kalman Gain in Kalman Filters | 2025-01 | Frontiers in Neurorobotics | 42 | 5 | OA |
| [17](https://doi.org/10.15607/rss.2024.xx.042) | SpringGrasp: Synthesizing Compliant, Dexterous Grasps under Shape Uncertainty | 2024-07 | Robotics: Science and Systems | 41 | 5 | OA |
| [18](https://doi.org/10.1016/j.measurement.2024.114506) | A fast dynamic pose estimation method for vision-based trajectory tracking control of industrial robots † | 2024-03 | Measurement | 24 | 5 | OA |
| [19](https://doi.org/10.1109/icra57147.2024.10610056) | Uncertainty-driven Exploration Strategies for Online Grasp Learning | 2024-05 | Proceedings - IEEE International Conference on Robotics and Automation/Proceedings | 16 | 5 | OA |
| [21](https://doi.org/10.1177/02783649251364000) | FORESEER: Recognize and utilize uncertainties by integrating data-based learning and symbolic feedback | 2025-10 | The International Journal of Robotics Research | 11 | 5 | OA |
| [22](https://doi.org/10.1109/cdc56724.2024.10886852) | Data-driven formulation of the Kalman filter and its Application to Predictive Control | 2024-12 | IEEE Conference on Decision and Control (CDC) | 9 | 5 | OA |
| [23](https://doi.org/10.1016/j.robot.2026.105401) | Reactive grasp controller for dynamic grasping of moving objects † | 2026-06 | Robotics and Autonomous Systems | 3 | 5 | CR |
| [24](https://doi.org/10.1016/j.aei.2026.104367) | Spatio-temporal motion-aware intelligent robotic grasping with velocity estimation for moving objects † | 2026-01 | Advanced Engineering Informatics | 2 | 5 | OA |
| [25](https://doi.org/10.53106/199115992024023501016) | Optimization Method for Robot Moving Object Recognition and Grasping Strategy Based on Binocular Vision | 2024-02 | 電腦學刊 | 0 | 5 | SS, CR |
| [26](https://doi.org/10.1109/space70111.2026.11742254) | Trajectory Optimization for Highly Maneuverable Quadrotors Using Deep Inertial Odometry | 2026-07 | IEEE Space, Aerospace and Defence Conference (SPACE) | 0 | 5 | OA |
| [27](https://arxiv.org/abs/2607.13698) | Towards a Modular Bin-picking Framework for Handling Object Pose Uncertainties | 2026-07 | arXiv | 0 | 5 | arXiv |
| [28](https://arxiv.org/abs/2411.09904) | Self-Supervised Learning of Grasping Arbitrary Objects On-the-Move | 2024-11 | arXiv | 0 | 5 | arXiv |
| [29](https://arxiv.org/abs/2608.09166) | Particle-Based Conformal Prediction for Contact-Aware Uncertainty Calibration in Stratified Configuration Spaces | 2026-08 | arXiv | 0 | 5 | arXiv |
| [30](https://arxiv.org/abs/2608.03521) | Pivot-Centric Trajectory Prediction: Bridging Long Horizons via Dynamical Guidance | 2026-08 | arXiv | 0 | 5 | arXiv |
| [31](https://arxiv.org/abs/2602.15354) | A Comparison of Bayesian Prediction Techniques for Mobile Robot Trajectory Tracking | 2026-02 | arXiv | 0 | 5 | arXiv |
| [33](https://arxiv.org/abs/2601.17683) | Composite Adaptive Control Barrier Functions for Safety-Critical Systems with Parametric Uncertainty | 2026-01 | arXiv | 0 | 5 | arXiv |
| [34](https://doi.org/10.21203/rs.3.rs-4477839/v1) | Dynamic Object Recognition and Robot Grasping using CNN-BiLSTM with integration of Double-DQN | — | — | 0 | 5 | CR |
| [35](https://doi.org/10.64897/si.2025v1i1.004) | Model Predictive Control Using State Estimation Based on Unscented Kalman Filter for Stabilization of Underwater Vehicle Dynamics | 2025-04 | Scientific Insights | 0 | 5 | CR |
| [37](https://doi.org/10.1016/j.trc.2024.104659) | Unravelling uncertainty in trajectory prediction using a non-parametric approach | 2024-05 | Transportation Research Part C: Emerging Technologies | 62 | 4 | OA |
| [39](https://doi.org/10.1609/aaai.v39i12.33397) | C2F-TP: A Coarse-to-Fine Denoising Framework for Uncertainty-Aware Trajectory Prediction | 2025-04 | Proceedings of the AAAI Conference on Artificial Intelligence | 28 | 4 | OA |
| [40](https://doi.org/10.1109/icra57147.2024.10611507) | Robot Trajectron: Trajectory Prediction-based Shared Control for Robot Manipulation † | 2024-05 | 2024 IEEE International Conference on Robotics and Automation (ICRA) | 18 | 4 | CR |
| [41](https://doi.org/10.1609/aaai.v38i6.28397) | Existence Is Chaos: Enhancing 3D Human Motion Prediction with Uncertainty Consideration | 2024-03 | Proceedings of the AAAI Conference on Artificial Intelligence | 13 | 4 | OA |
| [42](https://doi.org/10.1109/iros60139.2025.11245653) | Stochasticity in Motion: An Information-Theoretic Approach to Trajectory Prediction | 2025-10 | IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS) | 13 | 4 | OA |
| [44](https://doi.org/10.23919/ecc64448.2024.10590751) | Simultaneous State Estimation and Contact Detection for Legged Robots by Multiple-Model Kalman Filtering † | 2024-06 | 2024 European Control Conference (ECC) | 10 | 4 | CR |
| [45](https://doi.org/10.1109/iros60139.2025.11247741) | Evidential Uncertainty Estimation for Multi-Modal Trajectory Prediction | 2025-10 | IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS) | 8 | 4 | OA |
| [46](https://doi.org/10.1364/prj.533288) | Pixel-wise optical encoder driven by video prediction: towards single-shot high dynamic range moving object recognition † | 2024-08 | Photonics Research | 2 | 4 | SS |
| [47](https://doi.org/10.1109/iros60139.2025.11245879) | KARL: Kalman-Filter Assisted Reinforcement Learner for Dynamic Object Tracking and Grasping † | 2025-10 | 2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS) | 2 | 4 | CR |
| [49](https://doi.org/10.1109/PIMRC59610.2024.10817359) | Radio Simultaneous Localization and Mapping with Moving Object Tracking in Dynamic Environments | 2024-09 | IEEE International Symposium on Personal, Indoor and Mobile Radio Communications | 1 | 4 | SS |
| [51](https://doi.org/10.55905/oelv22n2-070) | Optimal variable state estimation of Dexterous Hand Master system via Kalman filter to control desing in space states | 2024-02 | OBSERVATÓRIO DE LA ECONOMÍA LATINOAMERICANA | 0 | 4 | OA |
| [54](https://arxiv.org/abs/2612.19422) | Generative Aircraft Trajectory Prediction with Flow Matching Conditioned on Air Traffic Control Transcription | 2026-12 | arXiv | 0 | 4 | arXiv |
| [56](https://doi.org/10.2139/ssrn.5340154) | Reactive Grasp Planner for Dynamic Grasping of Moving Objects † | — | — | 0 | 4 | CR |
| [57](https://doi.org/10.69979/3041-0843.26.01.045) | Research on Object Grasping Prediction Model of Flexible Robotic Arm Based on Feedforward Neural Network † | 2026-01 | Global vision research | 0 | 4 | CR |
| [58](https://doi.org/10.2139/ssrn.4968849) | Vi-Lstm: Vessel Trajectory Prediction Using Vessel Influence Lstm with Uncertainty Estimation † | — | — | 0 | 4 | CR |
| [59](https://doi.org/10.5220/0012945800003822) | BVE + EKF: A Viewpoint Estimator for the Estimation of the Object's Position in the 3D Task Space Using Extended Kalman Filters † | 2024 | Proceedings of the 21st International Conference on Informatics in Control, Automation and Robotics | 0 | 4 | CR |
| [60](https://doi.org/10.1109/access.2026.3672484) | AI-Enabled Dual-Rate Predictive Control With ELM-Based Learning and Kalman State Estimation † | 2026 | IEEE Access | 0 | 4 | CR |
| [61](https://doi.org/10.1109/iscer70245.2026.11681506) | Two-Dimensional Iterative Learning Model Predictive Control with Unscented Kalman Filter for Nonlinear State Estimation and Precision Control in Injection Molding Systems † | 2026-07 | 2026 5th International Symposium on Control Engineering and Robotics (ISCER) | 0 | 4 | CR |
| [62](https://doi.org/10.1007/s44430-026-00017-5) | Uncertainty-aware Cartesian error compensation in industrial robots via point interval prediction and residual calibration | 2026-02 | Discover Robotics | 13 | 3 | OA |
| [63](https://doi.org/10.23919/ecc64448.2024.10591180) | Data-Driven State Estimation for Linear Systems | 2024-06 | European Control Conference (ECC) | 12 | 3 | OA |
| [64](https://doi.org/10.23919/ecc64448.2024.10591002) | Event-Triggered Distributed State Estimation Based on Asymptotic Kalman-Bucy Filter † | 2024-06 | 2024 European Control Conference (ECC) | 4 | 3 | CR |
| [66](https://doi.org/10.1145/3704558.3707075) | Secure Remote State Estimation Against False Data Injection Attacks Based on Improved Kalman Filtering Algorithm † | 2024-08 | International Conference on Frontiers of Intelligent Manufacturing and Automation | 1 | 3 | OA |
| [67](https://doi.org/10.21203/rs.3.rs-3926726/v1) | Moving Object Detection and Deepsort Fusion for Dynamic Object Tracking | — | — | 1 | 3 | CR |
| [73](https://doi.org/10.15607/rss.2026.xxii.176) | Motion-Uncertainty-Aware Next-Best-View Planning for Moving Object Reconstruction † | 2026-07 | Robotics: Science and Systems XXII | 0 | 3 | CR |
| [74](https://doi.org/10.2139/ssrn.5723023) | How to Achieve More Uncertainty-Aware Conflict Detection in High-density Airspace: R-Tree Hierarchical Conflict Detection Considering Trajectory Prediction Uncertainty † | — | — | 0 | 3 | CR |
| [76](https://doi.org/10.17559/tv-20230727000834) | Modeling the Uncertainty in Pedestrians Trajectory Prediction † | 2024-10 | Tehnicki vjesnik - Technical Gazette | 0 | 3 | CR |
| [77](https://doi.org/10.1109/cac67268.2025.11487591) | Multi-Robot Trajectory Planning under Stochastic Uncertainty via Linearized Chance Constraints † | 2025-09 | 2025 China Automation Congress (CAC) | 0 | 3 | CR |
| [78](https://doi.org/10.1109/icuas69441.2026.11598646) | Budget-Aligned Epistemic Uncertainty for Onboard UAV Trajectory Prediction via Regression-Adapted Deep Deterministic Uncertainty † | 2026-06 | 2026 International Conference on Unmanned Aircraft Systems (ICUAS) | 0 | 3 | CR |
| [80](https://doi.org/10.1016/j.rcim.2024.102765) | Quantification of uncertainty in robot pose errors and calibration of reliable compensation values † | 2024-04 | Robotics and Computer-Integrated Manufacturing | 56 | 2 | OA |
| [81](https://doi.org/10.1016/j.ress.2024.110626) | An analysis and reliability-based optimization design method of trajectory accuracy for industrial robots considering parametric uncertainties † | 2024-11 | Reliability Engineering & System Safety | 29 | 2 | OA |
| [82](https://doi.org/10.1016/j.neuropsychologia.2024.108996) | Grasp context-dependent uncertainty alters the relative contribution of anticipatory and feedback-based mechanisms in object manipulation † | 2024-09 | Neuropsychologia | 3 | 2 | OA |
| [83](https://doi.org/10.1007/978-981-96-9774-8_20) | Linear State Estimation † | 2025-10 | KAIST research series | 0 | 2 | OA |
| [84](https://doi.org/10.1007/978-3-032-28400-6_5) | Deep Learning for Vehicle State Estimation † | 2026-09 | Studies in systems, decision and control | 0 | 2 | OA |
| [87](https://arxiv.org/abs/2609.40152) | A Modular State-Machine Based Event PID Controller | 2026-09 | arXiv | 0 | 2 | arXiv |
| [89](https://doi.org/10.1142/9789819810284_0009) | Dynamic Stability of Grasping/Fixturing † | 2025-06 | Fundamentals of Robotic Grasping and Fixturing | 0 | 2 | CR |
| [90](https://doi.org/10.1007/978-3-662-69359-9_310) | Kalman Filtering † | 2025-06 | Springer eBooks | 34 | 1 | OA |
| [94](https://arxiv.org/abs/2506.03408) | [survey] Trajectory Prediction Meets Large Language Models: A Survey | 2025-06 | arXiv | 0 | 2 | arXiv |

## 补充查证

以下按题名与编号去重，核对过链接。预印本只按预印本处理。

| # | Title | Year | Venue | Notes |
|---|---|---|---|---|
| [M1](https://proceedings.mlr.press/v238/zhou24c.html) | Timing as an Action | 2024 | AISTATS | Helen Zhou 等把下次观察与行动的间隔纳入决策，提醒我们区分等待成本与信息收益。 |
| [M2](https://arxiv.org/abs/2403.04745) | Not All Errors Are Made Equal | 2024 | arXiv | Kensuke Nakamura 等用下游后果衡量预测出错。可借成对分支，分开统计损失和挽回的回合。 |
| [M3](https://arxiv.org/abs/2512.01108) | Think Fast | 2025 | arXiv | Gabriel Olin 等基于运动原语保留通往多个目标的路径，随信念更新而切换。用它挑战只追第一条可达分支的方案。 |
| [M4](https://arxiv.org/abs/2503.16935) | Reachability-Guaranteed Optimal Control for the Interception of Dynamic Targets under Uncertainty | 2025 | arXiv | Tommaso Faraci 与 Roberto Lampariello 针对有界不确定性下的空间交会研究可达保证。本文的经验概率没有这种保证。 |
| [M5](https://arxiv.org/abs/2610.17843) | Physics-Aware Object-Centric SE(3) Forecasting for Real-Time Proactive Dynamic Grasping | 2026 | arXiv | Yirui Zhou 等预测刚体运动，再以可达性筛选接触。直接比较速度上限和学到的 T。 |
| [M6](https://arxiv.org/abs/2611.07964) | Time-Indexed Skill Success Models for Latency-Aware Skill Selection and Timing in Dynamic Manipulation | 2026 | arXiv | Mohsen Omidi 等在不同启动延迟上分支并学技能成功率。与少执行一拍的实验最接近。 |
| [M7](https://arxiv.org/abs/2609.32322) | Not All Errors Matter | 2026 | arXiv | Linhao Wang 等固定误差总量、改变误差落在哪些维度，用于理解决策误差。其验证为受控网格任务。 |

## 1　Overview

2024–2026 年，三条查询为 `dynamic grasping moving object prediction uncertainty`、`robot catching trajectory prediction uncertainty`、`task oriented state estimation control kalman`。去重得到 94 条，保留 69 条。另补 7 项，下面的计数按 69 项计算。

## 2　Trends

接口给出 2024 年 24 条、2025 年 18 条、2026 年 21 条，另有 6 条无年份。arXiv 有 12 条，期刊和会议中包括 RA-L、IROS、ICRA。受每库上限、收录延迟和限流影响，不能从数量判断研究热度。与本项目有关的线索从抓点追踪逐步延伸到预测后控制与执行时间选择。Takuya Kiyokawa 见 #4、#28，Yitian Shi 见 #9、#19，Abhinav Valada 见 #42、#45。

## 3　Key themes

- 动态抓取和全身运动。#1、#10、#11 关心怎样向控制策略提供跨时间一致的抓点。
- 接触与时机。#6、#7、#28 涵盖选点、接触速度和移动中抓取。
- 滤波与闭环控制。#16、#22、#47 涵盖增益、预测控制和抓取中的姿态连续性。
- 风险校准。#12、#13、#29 提供从不确定性走到事件概率的思路。
- 轨迹预测。#37、#42、#45 区分未知运动和模型误差。

## 4　Keywords frequency

按标题拆英文词，同一词每篇只记一次，去除连接词和 based 等通用词。

| Keyword | Count |
|---|---:|
| prediction | 22 |
| uncertainty | 22 |
| trajectory | 18 |
| dynamic | 17 |
| object | 16 |

## 5　Most cited by accepted paper

按接口给出的正式会议或期刊记录排序，排除书籍章节和仅为预印本的记录。引文数量与技术适用性是两个问题。

| Rank | Paper | Venue | Citations |
|---:|---|---|---:|
| 1 | [Unravelling uncertainty in trajectory prediction using a non-parametric approach](https://doi.org/10.1016/j.trc.2024.104659) | Transportation Research Part C: Emerging Technologies | 62 |
| 2 | [Quantification of uncertainty in robot pose errors and calibration of reliable compensation values](https://doi.org/10.1016/j.rcim.2024.102765) | Robotics and Computer-Integrated Manufacturing | 56 |
| 3 | [KalmanFormer: using transformer to model the Kalman Gain in Kalman Filters](https://doi.org/10.3389/fnbot.2024.1460255) | Frontiers in Neurorobotics | 42 |
| 4 | [SpringGrasp: Synthesizing Compliant, Dexterous Grasps under Shape Uncertainty](https://doi.org/10.15607/rss.2024.xx.042) | Robotics: Science and Systems | 41 |
| 5 | [An analysis and reliability-based optimization design method of trajectory accuracy for industrial robots considering parametric uncertainties](https://doi.org/10.1016/j.ress.2024.110626) | Reliability Engineering & System Safety | 29 |

## 6　Most cited by first author

| Rank | Author | Papers in set | Total citations |
|---:|---|---:|---:|
| 1 | Guopeng Li | 1 | 62 |
| 2 | Teng Ling Zhang | 1 | 56 |
| 3 | Siyuan Shen | 1 | 42 |
| 4 | Sirui Chen | 1 | 41 |
| 5 | Mohinder S. Grewal | 1 | 34 |

<a id="reading"></a>
## 7　补充阅读顺序

1. [Hujic 等，1998](https://cimlab.mie.utoronto.ca/wp-content/uploads/2016/11/Hujic-1998-The-robotic-interception-of-moving-objects-in-industrial-settings-strategy-development-and-experiment.pdf#page=2)。先读第 226–227 页，把卡尔曼预测、最早交会和局部重规划串起来读。
2. [Farid 等，CoRL](https://proceedings.mlr.press/v205/farid23a.html)。看如何把预测误差换算成规划代价，再决定哪次修正有意义。
3. [DynaMOMA](https://arxiv.org/html/2606.25295v1)。读距离相关的前瞻奖励，用同样观测做简单距离基线。
4. [PAF-Grasp](https://arxiv.org/html/2610.17843v1)。读接触选择和附录的速度上限，复现速度近似，再检验学到的 T。
5. [Time-Indexed Skill Success Models](https://arxiv.org/abs/2611.07964)。读分支数据如何采。对比模型预测和延迟后的实际抓取结果。

<a id="prior"></a>
## 进一步阅读

| 已有工作 | 它解决什么 | 怎么转为一个可观察的问题 |
|---|---|---|
| [APPE](https://cimlab.mie.utoronto.ca/robotic-interception-of-moving-objects/) | 卡尔曼预测、搜索交会时刻、更新计划。 | 比较换成全身状态条件的 T，能否更好地预测哪次指令延迟会损失抓取机会。 |
| [KARL](https://arxiv.org/html/2506.15945v1) | 手眼系统短时丢失目标时，用 EKF 维持姿态估计并支持恢复跟踪。 | 以丢帧时机会是否仍可挽回为标签，加入随机与同长度定时遮挡。 |
| [Risk-Sensitive Extended Kalman Filter](https://arxiv.org/abs/2305.11573) | 利用 MPC 价值函数调整状态估计对风险的偏好。 | 保留物理位姿估计，把风险交给时间判断头，单列是否改动卡尔曼增益的对照。 |
| [Look versus Leap](https://erichorvitz.com/ijcai13_streaming_evidence.pdf) | 决策要同时考虑再观察的收益和等待代价。 | 目前只量了少走一拍的成本。需额外做保留动作、遮掉新观测的分支，才能谈观测的价值。 |
| [Counterfactual Credit Assignment](https://proceedings.mlr.press/v139/mesnard21a.html) | 区分动作贡献与外界因素，并限制事后信息导致的偏差。 | 用延迟标签训练辅助头。把事后修正直接从 PPO 优势里扣掉需要另外证明。 |

<a id="errors"></a>
## 错误记录

```text
[dblp] Error on query 'dynamic grasping moving object prediction uncertainty': Expecting value: line 1 column 1 (char 0)
[dblp] Error on query 'robot catching trajectory prediction uncertainty': Expecting value: line 1 column 1 (char 0)
[dblp] Error on query 'task oriented state estimation control kalman': Expecting value: line 1 column 1 (char 0)
[openreview] Error on query 'robot catching trajectory prediction uncertainty': {'name': 'RateLimitError', 'message': 'Too many requests: You have made 7 requests, surpassing the limit of 3 requests. Please try again in 8 seconds (2026-12-18-6436374)', 'status': 429, 'details': {'limit': 3, 'remaining': 0, 'resetTime': '2026-12-18T08:26:35.384Z', 'used': 7, 'current': 7, 'reqId': '2026-12-18-6436374'}}
[semantic_scholar] HTTP 429; retrying in 3s (attempt 2/4)
[semantic_scholar] HTTP 429; retrying in 3s (attempt 2/4)
[semantic_scholar] HTTP 429; retrying in 6s (attempt 3/4)
[semantic_scholar] HTTP 429; retrying in 12s (attempt 4/4)
[semantic_scholar] Error on query 'robot catching trajectory prediction uncertainty': 429 Client Error:  for url: https://api.semanticscholar.org/graph/v1/paper/search?query=robot+catching+trajectory+prediction+uncertainty&offset=0&limit=10&fields=title%2Cauthors%2Cyear%2Cabstract%2CcitationCount%2Curl%2Cvenue%2CpublicationDate%2CexternalIds&year=2024-2026
```
