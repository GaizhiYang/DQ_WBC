# 动态目标接近与抓取 ｜ 检索和借鉴清单

想直接看可落地的实验，请跳到[跨领域借鉴](#transfer)或[五篇阅读路线](#reading)。[回到 Level02 结论](../../Level02_提前跟上与稳定抓取_实验复核和跨领域借鉴_20261218.md)。

## 近期检索记录

per-source hits: arxiv=40, dblp=0, open_alex=40, openreview=0, semantic_scholar=0, crossref=40 · 90 unique (30 cross-source duplicate records merged) · 23 filtered as irrelevant

按原排名保留 67 条。OA、CR 分别指 OpenAlex、Crossref。分数是关键词匹配分。引文数来自本次接口快照，0 可能是接口未返回。按题名与可得摘要筛查，缺摘要时从宽保留。[未过滤的元数据](papers.json.gz)含原始和排序结果，未复制摘要。

DBLP 返回内容解析失败，Semantic Scholar 和 OpenReview 遇到限流，三者本次均未贡献条目。[原始错误](#failures)附后。#26/27、#35/44、#42/64 可能是同一研究的不同版本。#70 是数据，#79、80、90 是同行评审材料。#82 无可核摘要，保留记录但不据此推论。#25 与本地的 `Learning_Dynamic.pdf` 分属不同工作。

| # | Title | Date | Venue | Citations | Score | Sources |
|---:|---|---|---|---:|---:|---|
| [1](https://doi.org/10.1371/journal.pone.0308642) | Visuomotor predictors of interception | 2024-09 | PLoS ONE | 16 | 8 | OA |
| [2](https://doi.org/10.1167/jov.25.12.20) | Keeping your eye, head, and hand on the ball: Rapidly orchestrated visuomotor behavior in a continuous action task | 2025-10 | Journal of Vision | 12 | 8 | OA |
| [3](https://doi.org/10.1167/jov.24.10.1343) | Rapid adaptation to acceleration during interceptive hand movements | 2024-09 | Journal of Vision | 0 | 7 | OA |
| [4](https://doi.org/10.5281/zenodo.17629807) | Grasping moving objects through human-like motions | 2025-10 | Zenodo (CERN European Organization for Nuclear Research) | 0 | 7 | OA |
| [5](https://arxiv.org/abs/2411.09904v1) | Self-Supervised Learning of Grasping Arbitrary Objects On-the-Move | 2024-11 | arXiv | 0 | 7 | arXiv |
| [6](https://doi.org/10.1111/ejn.16628) | A continuum from predictive to online feedback in visuomotor interception | 2024-11 | European Journal of Neuroscience | 17 | 6 | OA |
| [7](https://doi.org/10.1109/lra.2024.3495333) | GAP-RL: Grasps as Points for RL Towards Dynamic Object Grasping | 2024-11 | IEEE Robotics and Automation Letters | 13 | 6 | OA, arXiv |
| [8](https://doi.org/10.1609/aaai.v40i22.38908) | Whole-Body Coordination for Dynamic Object Grasping with Legged Manipulators | 2026-03 | Proceedings of the AAAI Conference on Artificial Intelligence | 13 | 6 | OA, arXiv |
| [9](https://doi.org/10.1109/sii58957.2024.10417201) | Real-Time Motion Generation and Data Augmentation for Grasping Moving Objects with Dynamic Speed and Position Changes | 2024-01 | IEEE/SICE International Symposium on System Integration (SII) | 13 | 6 | OA, CR |
| [10](https://doi.org/10.1152/jn.00067.2025) | Predictive fixations to target bounces in an interception task | 2025-11 | Journal of Neurophysiology | 8 | 6 | OA |
| [11](https://doi.org/10.3389/fncir.2026.1848603) | Predictive interception across speed profiles | 2026-07 | Frontiers in Neural Circuits | 1 | 6 | OA |
| [12](https://doi.org/10.48550/arxiv.2606.25295) | DynaMOMA: Instantaneous Prediction of Grasp Poses for Mobile Manipulation of Dynamic Objects | 2026-06 | arXiv | 1 | 6 | OA, arXiv |
| [13](https://doi.org/10.82444/warw.33644314) | Rapid manual interception of accelerated moving objects | 2026-09 | University of Warwick | 0 | 6 | OA |
| [14](https://doi.org/10.1038/s41598-026-62736-4) | Reaching fails where saccades succeed: nonrigid motion reveals a dissociation between saccadic and limb pathways in predicting future target position | 2026-07 | Scientific Reports | 0 | 6 | OA |
| [15](https://doi.org/10.31234/osf.io/56jsn_v1) | Look, predict, intercept: Visual exposure seeds model-based control in moving-target interception | — | — | 0 | 6 | CR |
| [16](https://doi.org/10.1109/lra.2024.3354615) | Reactive Base Control for On-the-Move Mobile Manipulation in Dynamic Environments | 2024-01 | IEEE Robotics and Automation Letters | 42 | 5 | OA |
| [17](https://doi.org/10.1167/jov.24.6.4) | The role of prediction and visual tracking strategies during manual interception: An exploration of individual differences | 2024-06 | Journal of Vision | 17 | 5 | OA |
| [18](https://doi.org/10.1037/xge0001510) | Directional uncertainty in chase and escape dynamics. | 2024-02 | Journal of Experimental Psychology: General | 16 | 5 | OA |
| [19](https://doi.org/10.3390/s24051518) | Quantifying the Impact of Motions on Human Aiming Performance: Evidence from Eye Tracking and Bio-Signals | 2024-02 | Sensors | 6 | 5 | OA |
| [20](https://doi.org/10.5204/thesis.eprints.250817) | Manipulation on-the-move: Mobile manipulation in dynamic, unstructured environments | 2024-01 | Queensland University of Technology | 6 | 5 | OA |
| [21](https://doi.org/10.3389/fpsyg.2024.1433803) | Angle-of-approach and reversal-movement effects in lateral manual interception | 2024-11 | Frontiers in Psychology | 5 | 5 | OA |
| [22](https://doi.org/10.3390/brainsci16050435) | Mechanisms of Visuomotor Interception | 2026-04 | Brain Sciences | 5 | 5 | OA |
| [23](https://doi.org/10.17605/osf.io/897be) | Investigating How Target Distance and Target Speed Shapes Affordances for Interceptive Actions in Soccer | 2025-03 | — | 0 | 5 | OA |
| [24](https://arxiv.org/abs/2503.16935v2) | Reachability-Guaranteed Optimal Control for the Interception of Dynamic Targets under Uncertainty | 2025-03 | arXiv | 0 | 5 | arXiv |
| [25](https://arxiv.org/abs/2610.14848v1) | Learning Dynamic Grasping | 2026-10 | arXiv | 0 | 5 | arXiv |
| [26](https://doi.org/10.31234/osf.io/78ntk_v3) | Perceiving Interceptive Affordances: How Target Distance, Target Speed and Additional Load Shape Interception Decisions in Football | — | — | 0 | 5 | CR |
| [27](https://doi.org/10.31234/osf.io/78ntk_v2) | Mastering the Moment: How Target Distance, Target Speed and Additional Load Shapes Affordances for Interceptive Actions in Footballing Scenarios | — | — | 0 | 5 | CR |
| [29](https://doi.org/10.1109/icra57147.2024.10610125) | GAMMA: Graspability-Aware Mobile MAnipulation Policy Learning based on Online Grasping Pose Fusion | 2024-05 | Proceedings - IEEE International Conference on Robotics and Automation/Proceedings | 64 | 4 | OA |
| [30](https://doi.org/10.1152/jn.00153.2025) | Corticospinal excitability during timed interception depends on the speed of the moving target | 2025-07 | Journal of Neurophysiology | 6 | 4 | OA, CR |
| [31](https://doi.org/10.3390/machines13100973) | Vision-Based Reinforcement Learning for Robotic Grasping of Moving Objects on a Conveyor | 2025-10 | Machines | 6 | 4 | CR |
| [32](https://arxiv.org/abs/2506.13106v1) | Autonomous 3D Moving Target Encirclement and Interception with Range measurement | 2025-06 | arXiv | 5 | 4 | arXiv, CR |
| [33](https://doi.org/10.1109/icra55743.2025.11127936) | Adaptive Grasping of Moving Objects in Dense Clutter via Global-to-Local Detection and Static-to-Dynamic Planning | 2025-05 | 2025 IEEE International Conference on Robotics and Automation (ICRA) | 4 | 4 | CR |
| [34](https://doi.org/10.1123/mc.2024-0036) | Toward an Operational Dynamical Model of Lateral Manual Interception Behavior | 2024-11 | Motor Control | 3 | 4 | OA |
| [35](https://doi.org/10.1016/j.robot.2026.105401) | Reactive grasp controller for dynamic grasping of moving objects | 2026-06 | Robotics and Autonomous Systems | 3 | 4 | CR |
| [36](https://doi.org/10.1016/j.aei.2026.104367) | Spatio-temporal motion-aware intelligent robotic grasping with velocity estimation for moving objects 〔索引缺摘要〕 | 2026-01 | Advanced Engineering Informatics | 2 | 4 | OA |
| [37](https://doi.org/10.1109/lra.2026.3703240) | Grasping on Time: A Time-Controlled Dynamic Grasp Planning With Limited Jerk and Online Adaptation for Moving Objects | 2026-08 | IEEE Robotics and Automation Letters | 2 | 4 | CR |
| [38](https://doi.org/10.1177/00315125261495207) | Target Selection and Action Control in Interception Tasks | 2026-10 | Perceptual and Motor Skills | 0 | 4 | OA |
| [39](https://arxiv.org/abs/2512.20769v1) | A General Purpose Method for Robotic Interception of Non-Cooperative Dynamic Targets | 2025-12 | arXiv | 0 | 4 | arXiv |
| [40](https://arxiv.org/abs/2512.16456v2) | Prime and Reach: Synthesising Body Motion for Gaze-Primed Object Reach | 2025-12 | arXiv | 0 | 4 | arXiv |
| [42](https://doi.org/10.31857/s0131164624060041) | Manual Interception of Moving Target in Persons with Parkinson's Disease after a Course of Dry Immersion Sessions | 2024-12 | Fiziologiâ čeloveka | 0 | 4 | CR |
| [43](https://doi.org/10.33140/ijmn.02.10.03) | Algorithmic Implementation of Visually Guided Interceptive Actions: Enhancing Motion Perception in Virtual and Augmented Reality Systems | 2024-10 | International Journal of Media and Networks | 0 | 4 | CR |
| [44](https://doi.org/10.2139/ssrn.5340154) | Reactive Grasp Planner for Dynamic Grasping of Moving Objects | — | — | 0 | 4 | CR |
| [45](https://doi.org/10.26583/sv.18.1.07) | Neural Network-Based Dynamic Grasping of Moving Objects with Robotic Manipulators | 2026-03 | Scientific Visualization | 0 | 4 | CR |
| [46](https://doi.org/10.48550/arxiv.2403.12421) | Dexterous Functional Pre-Grasp Manipulation with Diffusion Policy | 2024-03 | arXiv | 29 | 3 | OA |
| [47](https://doi.org/10.1016/j.neuroscience.2025.01.047) | Entrainment of visuomotor responses to target speed during interception 〔索引缺摘要〕 | 2025-03 | Neuroscience | 10 | 3 | CR |
| [48](https://doi.org/10.1007/s10957-024-02487-2) | Computing the Minimum-Time Interception of a Moving Target 〔索引缺摘要〕 | 2024-08 | Journal of Optimization Theory and Applications | 3 | 3 | CR |
| [49](https://doi.org/10.1109/icuas65942.2025.11007858) | Synthesized Control for In-Field UAV Moving Target Interception Via Deep Reinforcement Learning and Fuzzy Logic | 2025-05 | 2025 International Conference on Unmanned Aircraft Systems (ICUAS) | 3 | 3 | CR |
| [50](https://doi.org/10.1016/j.automatica.2024.111795) | Minimum-time interception of a moving target by a material point in a viscous medium 〔索引缺摘要〕 | 2024-09 | Automatica | 1 | 3 | CR |
| [51](https://arxiv.org/abs/2507.01447v2) | A Path Planning Model for Intercepting a Moving Target with Finite Obstacle Avoidance | 2025-07 | arXiv | 0 | 3 | arXiv |
| [53](https://arxiv.org/abs/2402.05918v1) | Consensus-driven Deviated Pursuit for Guaranteed Simultaneous Interception of Moving Targets | 2024-02 | arXiv | 0 | 3 | arXiv |
| [55](https://arxiv.org/abs/2508.08046v1) | Aerial Target Encirclement and Interception with Noisy Range Observations | 2025-08 | arXiv | 0 | 3 | arXiv |
| [56](https://arxiv.org/abs/2505.07259v1) | A Framework for Joint Grasp and Motion Planning in Confined Spaces | 2025-05 | arXiv | 0 | 3 | arXiv |
| [59](https://arxiv.org/abs/2606.10639v2) | Planar-Sector LOS Guidance for Interception of Agile Targets with Lifting-Wing Quadcopters | 2026-06 | arXiv | 0 | 3 | arXiv |
| [62](https://arxiv.org/abs/2504.12512v2) | Practical Insights on Grasp Strategies for Mobile Manipulation in the Wild | 2025-04 | arXiv | 0 | 3 | arXiv |
| [63](https://doi.org/10.1109/ccdc65474.2025.11090306) | Global Interception Control for Marine Surface Vehicle on a Moving Target Whose Velocity is Unknown | 2025-05 | 2025 37th Chinese Control and Decision Conference (CCDC) | 0 | 3 | CR |
| [64](https://doi.org/10.1134/s0362119724701056) | Manual Interception of a Moving Target in Persons with Parkinson’s Disease after a Course of Dry Immersion | 2024-12 | Human Physiology | 0 | 3 | CR |
| [65](https://doi.org/10.1016/j.humov.2026.103486) | Human infants are able to combine visual and proprioceptive target information in reaching 〔索引缺摘要〕 | 2026-06 | Human Movement Science | 0 | 3 | CR |
| [68](https://doi.org/10.5220/0012346400003660) | Using Fitts' Law to Compare Sonification Guidance Methods for Target Reaching Without Vision | 2024 | Proceedings of the 19th International Joint Conference on Computer Vision, Imaging and Computer Graphics Theory and Applications | 1 | 2 | CR |
| [69](https://doi.org/10.1101/2025.07.02.662728) | The Contribution of Audition and Proprioception in Unisensory and Multisensory Target Reaching | — | — | 1 | 2 | CR |
| [70](https://openalex.org/W7112483354) | VISUOMOTOR_PREDICTORS_INTERCEPTION | 2025-09 | OSF Preprints (OSF Preprints) | 0 | 2 | OA |
| [71](https://doi.org/10.1016/j.humov.2026.103501) | The interaction of biomechanical demands and the speed-accuracy trade-off for the control of multi-directional, three-dimensional targeted reaching movements | 2026-06 | Human Movement Science | 0 | 2 | OA |
| [74](https://arxiv.org/abs/2504.07430v1) | Nonlinear Optimal Guidance for Intercepting Moving Targets | 2025-04 | arXiv | 0 | 2 | arXiv |
| [79](https://doi.org/10.1111/ejn.16628/v3/response1) | Author response for "A continuum from predictive to online feedback in visuomotor interception" 〔索引缺摘要〕 | 2024-10 | — | 0 | 2 | CR |
| [80](https://doi.org/10.1111/ejn.16628/v1/decision1) | Decision letter for "A continuum from predictive to online feedback in visuomotor interception" 〔索引缺摘要〕 | 2024-07 | — | 0 | 2 | CR |
| [82](https://doi.org/10.2139/ssrn.4861170) | Reaching Carbon Emission Target with Multi-Transportation Modes in Evolving Demand Forecast 〔索引缺摘要〕 | — | — | 0 | 2 | CR |
| [85](https://doi.org/10.2514/1.g008538) | Three-Dimensional Intercept-Angle-Constrained and Field-of-View-Constrained Guidance for Maneuvering Target 〔索引缺摘要〕 | 2024-11 | Journal of Guidance Control and Dynamics | 14 | 1 | OA |
| [90](https://doi.org/10.1111/ejn.16628/v1/review1) | [survey] Review for "A continuum from predictive to online feedback in visuomotor interception" 〔索引缺摘要〕 | 2024-02 | — | 0 | 2 | CR |

## 补充检索（Model Knowledge，7 项）

以下工作在主表之外，按作者页、原文或摘要复核。预印本和技术报告按链接版本标明。

| # | Title | Year | Venue | Notes |
|---:|---|---:|---|---|
| [A](https://link.springer.com/article/10.1007/s00221-025-07108-6) | How a target’s speed influences the extent to which the time or place at which it is intercepted is adjusted | 2025 | Experimental Brain Research | Bertonati 等，分开动作时间和空间补偿。同样的时差在高速时造成更大位移。 |
| [B](https://arxiv.org/abs/2605.15713) | Learning Dynamic Pick-and-Place for a Legged Manipulator | 2026 | [RA-L](https://doi.org/10.1109/LRA.2026.3688092) | Jung 等，重点是运动中完成全身取放。本文要增加外界物体变速所需的重调。 |
| [C](https://arxiv.org/abs/2606.02658) | Fixed-Time Dynamic Landing of Quadrotors using Adaptive Unscented Kalman Filtering and Nonlinear Model Predictive Control | 2026 | arXiv | Izadi 等，预定触地时间。适合借作给定抓取时限的对照。 |
| [D](https://arxiv.org/abs/2606.02486) | Intercepting the Future: Latent-Space Predictive World Model for Dynamic VLA Manipulation | 2026 | arXiv | Syed 等，用预测补动作执行时滞。先在动捕位姿上验证时间戳补偿。 |
| [E](https://www.merl.com/publications/TR2026-146) | DYNAMIT: Dynamic Zero-Shot Manipulation via Instruction-Grounded Visual Tracking and Interception in Industrial Conveyor Environments | 2026 | MERL TR2026-146 / IROS Workshop | Singh 等，把末端移动需要的时间放进拦截规划，提醒要测简单解析对手。 |
| [F](https://arxiv.org/abs/2609.29020) | Outcome-Sensitive Motion Search for Impact-Aware Dexterous Catching | 2026 | arXiv | Pei 等，通过干预研究接触前哪些动作足以改变接取结果，适合借分段测试。 |
| [G](https://arxiv.org/abs/2611.07964) | Time-Indexed Skill Success Models for Latency-Aware Skill Selection and Timing in Dynamic Manipulation | 2026 | arXiv | Omidi 等，用不同启动延迟下的整局成败训练预测器。它和“何时有机会抓稳”很接近。 |

## 1. 概览

检索日为 2026-12-18（北京时间），主检索覆盖 2024–2026。四组检索词为 `interception moving target human reaching`、`visuomotor interception moving target`、`interceptive reaching target motion`、`mobile manipulation dynamic grasping moving objects`。每个来源每词最多取 10 项，得到 120 条原始记录、90 条合并后记录、67 条宽口径保留记录。这是选读索引，含预印本、非论文材料和相关度较低的条目。正文另做不限制年代的定向检索。

## 2. 趋势

按索引年份，2024、2025、2026 各 26、20、15 条，另有 6 条缺年。样本受来源限流和截取条数影响，不能据此推算全领域增长。IEEE RA-L 与 ICRA 可看运动规划和抓取表征，Journal of Vision 等关注动作与知觉。Márquez、Treviño 等多篇工作把速度、方向不确定性和短时视觉缺失分开操纵。机器人方向值得留意的变化是从编码当前抓姿延伸到连续预测和延迟下的动作选择。

## 3. 主题

| 想弄明白什么 | 可用的实验设计 | 例子（原排名） |
|---|---|---|
| 何时使用预测 | 分时段遮挡或只扰动预测通道 | [1](https://doi.org/10.1371/journal.pone.0308642)、[6](https://doi.org/10.1111/ejn.16628)、[11](https://doi.org/10.3389/fncir.2026.1848603) |
| 何时开始调整 | 同速度异加速度，比较变速后位移 | [3](https://doi.org/10.1167/jov.24.10.1343)、[14](https://doi.org/10.1038/s41598-026-62736-4)、[21](https://doi.org/10.3389/fpsyg.2024.1433803) |
| 表征本身有多强 | 分开当前抓点、跨帧融合和未来轨迹 | [7](https://doi.org/10.1109/lra.2024.3495333)、[12](https://doi.org/10.48550/arxiv.2606.25295)、[29](https://doi.org/10.1109/icra57147.2024.10610125) |
| 到达时间能否在线修正 | 跑启停、缓变和突变，记录重规划代价 | [9](https://doi.org/10.1109/sii58957.2024.10417201)、[35](https://doi.org/10.1016/j.robot.2026.105401)、[37](https://doi.org/10.1109/lra.2026.3703240) |
| 复杂目标是否可达 | 比较有界扰动、有限视场和已知轨迹的假设 | [24](https://arxiv.org/abs/2503.16935v2)、[39](https://arxiv.org/abs/2512.20769v1)、[48](https://doi.org/10.1007/s10957-024-02487-2) |
| 身体和时限如何共同限制任务 | 左右反向、目标高度与底盘限速交叉测试 | [19](https://doi.org/10.3390/s24051518)、[26](https://doi.org/10.31234/osf.io/78ntk_v3)、[71](https://doi.org/10.1016/j.humov.2026.103501) |

## 4. 标题关键词频次

按条目计数，每个英文词每条最多计一次，合并规则词尾，去除通用词。

| Keyword | Count |
|---|---:|
| interception | 36 |
| target | 28 |
| moving | 22 |
| grasp | 18 |
| object | 15 |

## 5. 有明确会议或期刊记录的高被引条目

仅按检索的出版字段筛选，排除只标 arXiv、仓库和评审材料的条目。同引文数时按原排名。

| Rank | Title | Year | Citations |
|---:|---|---:|---:|
| 1 | [GAMMA: Graspability-Aware Mobile MAnipulation Policy Learning based on Online Grasping Pose Fusion](https://doi.org/10.1109/icra57147.2024.10610125) | 2024 | 64 |
| 2 | [Reactive Base Control for On-the-Move Mobile Manipulation in Dynamic Environments](https://doi.org/10.1109/lra.2024.3354615) | 2024 | 42 |
| 3 | [A continuum from predictive to online feedback in visuomotor interception](https://doi.org/10.1111/ejn.16628) | 2024 | 17 |
| 4 | [The role of prediction and visual tracking strategies during manual interception: An exploration of individual differences](https://doi.org/10.1167/jov.24.6.4) | 2024 | 17 |
| 5 | [Visuomotor predictors of interception](https://doi.org/10.1371/journal.pone.0308642) | 2024 | 16 |

## 6. 第一作者被引合计

按原索引作者名汇总，剔除数据和评审记录。可能保留同研究的版本，不用于评价作者。

| Rank | Author | Papers in set | Total citations |
|---:|---|---:|---:|
| 1 | Jiazhao Zhang | 1 | 64 |
| 2 | Ben Burgess-Limerick | 1 | 42 |
| 3 | Inmaculada Márquez | 4 | 39 |
| 4 | Mario Treviño | 3 | 34 |
| 5 | Tianhao Wu | 1 | 29 |

<a id="reading"></a>

## 7. 五篇阅读路线

1. [Menon、Cohen、Likhachev，2014](https://www.cs.cmu.edu/~maxim/files/planforsmoothpick_icra14.pdf)。先看它怎样定义最早能平滑拾取的时刻。规划里已有“最早可行”，你的贡献要落在全身策略如何从时间信号学习。
2. [Ji 等，空中附着](https://arxiv.org/pdf/2203.01061)。看切向相对速度与法向接近速度的区别。沿带跟住时，手还要能向下接近。
3. [Márquez 等，2024](https://onlinelibrary.wiley.com/doi/full/10.1111/ejn.16628)。用运动可预测性和视觉可见性拆开预判、反馈。本次变速和删预测输入的思路与之相关，实验装置不同。
4. [Yu 等，DynaMOMA §3.3](https://arxiv.org/pdf/2606.25295#page=5)。移动抓取里最直接的对手。它已有预测轨迹和前瞻奖励。应比较同输入下，用距离决定看多远与用全身到达能力决定看多远。
5. [Omidi 等，算法 1](https://arxiv.org/pdf/2611.07964#page=3)。学习不同启动时刻的整局成功率。借同状态分支，先测推迟一步是否改变最终举稳，再决定是否训练新模型。

<a id="transfer"></a>

## 8. 跨领域借鉴

下表的中列是原工作的观察或设定，右列是给 D1 + Piper-L 的实验建议。相关性由“能否改变下一项实验”来判断。各领域任务条件不同，成功率没有可比性。

### 三本适合按问题翻的教材

- **想分清路径和时机**，先读 LaValle 的 [Planning Algorithms §7.1](https://lavalle.pl/planning/node311.html)，重点看 [§7.1.3](https://lavalle.pl/planning/node317.html)。同一几何路径可以有不同的执行时序。可以先从已成功的末端路径出发，保持空间几何，再改变合爪执行时间。路径和时序分开优化有局限，不等于找到了全局最优解。
- **想区分接近、接触和捕获**，看 Fehse 的 [Automated Rendezvous and Docking of Spacecraft](https://www.cambridge.org/core/books/automated-rendezvous-and-docking-of-spacecraft/73C7A1056AF42242D7B5549E8BB1FE17)，按[目录](https://assets.cambridge.org/97805210/89869/toc/9780521089869_toc.pdf#page=2)读 §2.4、§2.4.2、§2.5.2。对应地把“进到 20 cm、手指对准、抓住、举稳”分开，先找瓶颈再改奖励。
- **怀疑 EKF 跟不上变速**，看 Bar-Shalom、Li 和 Kirubarajan 的 [Estimation with Applications to Tracking and Navigation](https://onlinelibrary.wiley.com/doi/book/10.1002/0471221279) 中有关机动目标自适应估计的部分。先在相同动捕记录上测变速后 0.3 / 0.6 / 0.9 s 预测偏差和恢复用时，再决定是否引入多模型估计。这里给的是章节导读，未逐页通读三本书。

### 先找出什么时候需要改道

| 来源 | 原工作解决什么 | 在你的实验里怎么用 |
|---|---|---|
| [JHU APL 导弹制导基础教程](https://www.jhuapl.edu/sites/default/files/2024-09/29-01-Palumbo_Principles_Rev2018.pdf)、[游隼轨迹](https://www.pnas.org/doi/10.1073/pnas.1714532114)、[哈里斯鹰](https://www.nature.com/articles/s41467-019-10454-z) | 可以用视线方向变化区分追着目标走和走向交会位置。不同动物的轨迹适合不同组合。 | [本次实测](README.md#bearing)在世界系跟踪同一个抓点，联合看距离缩短量、连线转动和横移。连线不转也可能只是平行跟随。靠近时改看水平距离，避免角度失真。 |
| [蜻蜓拦截，Nature](https://www.nature.com/articles/nature14045) | 自身姿态变化会造成视野里的目标运动。 | 给定相同物体轨迹，单独改变底盘转向。比较当前相对位姿外推与先扣自身运动再推目标。不能对现有相对 EKF 重复扣除底盘。 |
| [机动目标跟踪综述](https://arxiv.org/abs/1503.07828)、[跨飞行器、地面车和航天器的研究](https://arxiv.org/abs/2512.20769) | 运动模型会失配，遮挡也会让状态估计变差。 | 分开测真实变速、延迟和观测丢失。若只在变速后 EKF 残差大，才试匀速与变速模型切换。匀速任务先保留现有滤波器。 |
| [人的预测与在线反馈](https://onlinelibrary.wiley.com/doi/full/10.1111/ejn.16628)、[不同速度曲线](https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/fncir.2026.1848603/full) | 越难预测，在线反馈越重要。局部配速接近也可能累积空间误差。 | 本次在仿真中途变速。下一轮在相同当前速度下比较正在加速、正在减速与持续匀速，再分别遮掉短期和长期预测。 |
| [人类速度扰动试验](https://link.springer.com/article/10.1007/s00221-025-07108-6)、[足球拦截](https://doi.org/10.31234/osf.io/78ntk_v3) | 改动作时间和改出手地点都能补偿。能力还取决于负载与距离。 | 在相同位移扰动下，同时记录手移动了多少、合爪推迟了多少、底盘做了多少。再降低底盘限速，看距离相同、能力不同的两组会不会做出不同调整。 |
| [心脏运动补偿，Yuen 等](https://bpb-us-e1.wpmucdn.com/sites.harvard.edu/dist/1/512/files/2024/01/3D-Ultrasound-Guided-Motion-Compensation-System-for-Beating-Heart-Mitral-Valve-Repair-39d2ee9f1b40599c.pdf) | 预测过滤器把迟到的测量推到执行时刻，其对象近似周期运动。 | 在动捕实机分别记录采样、推理、下发和开度实际变化时刻。先用实测总延迟补偿，和固定前瞻比较。传送带没有心跳的周期假设。 |

### 再决定在哪儿、什么时候相遇

| 来源 | 原工作解决什么 | 在你的实验里怎么用 |
|---|---|---|
| [最短时间拦截](https://link.springer.com/article/10.1007/s10957-024-02487-2)、[HJ 可达性教程](https://arxiv.org/abs/1709.07523) | 给定模型与目标运动，问何时能到达目标集合。高维精确计算困难。 | 先用匀速点模型和距离法做低成本对手。当前学到的 T 来自实际轨迹，不能宣称给出了最短时间的数学保证。 |
| [翻滚航天器对接](https://www3.diism.unisi.it/~giannibi/research/papers/jgcd21.pdf)、[有界不确定性下的可达性](https://arxiv.org/abs/2503.16935) | 目标在旋转，对接点、对接耗时和可行条件相互关联。 | 在 Level03 对同一物体比较原点速度和抓点速度。旋转时不同抓点有不同速度，记入角速度叉乘偏移。比较扰动下仍合格的候选数。 |
| [匝道汇入](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/itr2.12308)、[路径规划 SIPP](https://www.cs.cmu.edu/~maxim/files/sipp_icra11.pdf) | 前者同时选择汇入时间与地点，后者按连续可行时间段规划。 | 同一抓点上，优先能覆盖夹爪实际闭合时长的时间段。物体不会像协作车辆一样主动让行。SIPP 的无碰撞区间也不直接保证稳抓。 |
| [乒乓球击球规划](https://www.ias.informatik.tu-darmstadt.de/uploads/Publications/Online_optimal_trajectory_generation.pdf)、[机械臂定时会合](https://www.mdpi.com/2218-6581/13/10/145) | 相遇任务还约束末端速度。击球需要选对击球状态。 | 固定同一到达时间，仅改变末端沿带速度。允许向下接近，观察是否减少推歪。击球要求传递动量，抓取要留出合爪时间。 |
| [DYNAMIT 技术报告](https://merl.com/publications/docs/TR2026-146.pdf)、[PAF-Grasp §3.4](https://arxiv.org/pdf/2610.17843#page=5) | 前者用运动时间更新接触位置，后者把平移、转向和延迟放入可行性判断。 | 测一次前瞻 ONE、固定 0.9 秒和解析时间。ONE 用当前 T 查最近未来网格，再算一次 T。这些是针对本仓库的简化对照。 |
| [动态距离学习](https://arxiv.org/abs/1907.08225)、[势函数塑形](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) | 可以从轨迹估计到达代价。满足条件的势函数差有策略不变性。 | 在相同训练预算看学习曲线与成功率。理论不保证 PPO 学得更快。当前 T 在线改变，也需核查折扣、终止、超时和相邻步潜势是否衔接。 |

### 最后决定相遇后能否抓住

| 来源 | 原工作解决什么 | 在你的实验里怎么用 |
|---|---|---|
| [NASA 对接接口报告](https://ntrs.nasa.gov/citations/19930012240)、[国际对接标准表 3.3.1.1-2](https://ntrs.nasa.gov/api/citations/20220011643/downloads/IDSS%20IDD%20Rev%20F%20Final_07262022.pdf#page=50) | 将横向偏移、轴向与横向速度、角度误差同时列为初触条件。 | 沿抓点的接近轴分解速度。先按夹爪宽度和物体形状统计成功范围，不能移植航天器阈值。 |
| [无人机附着](https://arxiv.org/abs/2203.01061)、[移动平台着陆](https://link.springer.com/article/10.1007/s10514-024-10162-8) | 靠近运动表面时要减少切向滑移，接触方式影响法向要求。 | 第一版只记录沿带、横跨带、竖直三轴。若速度在位置相近时仍能区分成败，才加入训练信号。 |
| [NASA 空中加油飞行试验](https://ntrs.nasa.gov/citations/20080003275) | 相对位置维持与真正接合分别考查，还检查接合失败后的脱离。 | 同报跟上、发出合爪、首次举起和举稳。把错过后是否恢复、是否碰侧桌记录在案。 |
| [人类单手接球](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0158606)、[机械臂软接取](https://www.jstage.jst.go.jp/article/mej/advpub/0/advpub_14-00074/_article/-char/en) | 合指速度峰值与接触的相位、接触后的缓冲都会影响接取。 | 实机对齐命令、实测开度和物体相对手的运动，避免把负命令当成手指接触。接球杯会删除合指环节，可用来单测空间会合。 |
| [Grasping on Time](https://doi.org/10.1109/LRA.2026.3703240)、[变化速度的数据增强](https://arxiv.org/abs/2309.12547) | 一个显式控制到达时间与平滑度，一个改变示教速度和抓取时机。 | 做缓变、骤停再起和来回换速。把训练只见匀速和训练见过变速分开报告，避免把泛化与训练覆盖混淆。 |
| [GAP-RL](https://doi.org/10.1109/LRA.2024.3495333)、[GAMMA](https://pku-epic.github.io/GAMMA/)、[DQ-Net](https://arxiv.org/abs/2508.08328) | 抓姿表示、跨帧稳定性和全身协调本身可以贡献收益。 | 固定编码器、历史和 critic 再替换奖励。先查电钻和罐子的候选覆盖。GFM + EKF 与原论文 DQ-Net 要分列。 |
| [接取的敏感时间段](https://arxiv.org/pdf/2609.29020)、[带延迟的技能选择](https://arxiv.org/pdf/2611.07964#page=3) | 同一状态改变一段动作或启动时间，整局成败可能改变。 | 从相同历史分支，分别改变沿带跟随量和合爪时间，比较各组最终举稳。分支采样和延迟成功预测已有先例，论文要证明连续全身策略中的时间塑形带来额外价值。 |


### 还有哪些领域给了不同的解法

| 来源 | 原工作的启发 | 对 D1 + Piper-L 的检验 |
|---|---|---|
| [倍福工业飞锯手册，位置同步与速度同步](https://infosys.beckhoff.com/content/1033/ts5055_tcnc_flyingsaw/3457951627.html) | 锯要在材料运动中加工。可以尽快匹配带速，也可以要求在指定位置同时对准并同速，再维持同步一段时间。 | 固定同一抓点，分别画沿带错位和沿带滑移。统计从两者同时合格到首次失配的时长，检查能否覆盖实际合爪。这个类比最贴近传送带，飞锯本身不需要抓住物体。 |
| [Lee 的时间耦合理论](https://www.tandfonline.com/doi/abs/10.1080/10407413.1998.9652683)与[改变任务条件的拦截实验](https://pubmed.ncbi.nlm.nih.gov/25270986/) | 间隙按**当前**速度闭合还需多久，与机器人**最快可能**多久到达，是两个物理量。人的拦截中，固定的耦合系数不一定能分开任务条件。 | 同时画剩余高度和夹爪还差的开度，检验两者是在最后几拍才协调，还是始终保持固定比率。速度趋零或方向反转时标为不可用，直接看位移。别把感知学的 τ 当成文中的最早可达时间。 |
| [蝙蝠拦截，Ghose 等](https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.0040108)与[运动目标视觉伺服](https://www.dis.uniroma1.it/~labrob/pub/papers/IROS13_VS_MT.pdf#page=2) | 追逐者自身会转弯，观察到的方向变化也受参考系影响。运动目标的速度估计是独立问题。 | 从动捕数据直接重建物体在世界系的轨迹，同时在底盘系重建。对同一段转弯录像检查误差来自自身转动、时钟错位，还是外推模型。 |
| [Todorov 与 Jordan，最优反馈控制](https://homes.cs.washington.edu/~todorov/papers/TodorovNatNeurosci02.pdf#page=3) | 与任务无关的动作变化可以被允许。 | 底盘左转和手臂右移可以互相抵消。保持末端相对抓点的轨迹相同，改变底盘与手臂分工。先惩罚实际导致失败的偏差，避免把唯一示范轨迹当成标准动作。 |
| [Berenson 等，任务空间区域，图 4](https://personalrobotics.cs.washington.edu/publications/berenson2011task.pdf#page=6)和[Johns 等，夹爪位姿不确定性](https://arxiv.org/abs/1608.02239) | 抓取允许一片相对位姿。好的抓姿还应容得下周边误差。前者用罐子和水壶示意坐标偏移，后者讨论了邻近抓姿的得分。 | [大罐、电钻的复测](nearest_objects.csv)提示要校验候选覆盖。用物体系表达夹指中心、开度和接近方向，对同一物体实测成功分布。结合[±1 cm 和 80 ms 的实测干预](README.md#close)，再比较统一半径与按形状定义的合格区。 |

**我会先借工业飞锯的同步段，再借任务空间区域。** 前者告诉你要观察多长时间，后者告诉你这段时间里允许什么误差。两者都能从现有轨迹和小扰动开始检验。本次[回看 120 ms 同一候选](sync_conditional.csv)几乎没有给出额外判别信息。下一步须把可容忍范围与物体形状、实际合爪过程联系起来，先在留出轨迹上验证，再决定是否改训练。

<a id="failures"></a>

## 检索报错原文

```text
[dblp] Error on query 'interception moving target human reaching': Expecting value: line 1 column 1 (char 0)
[dblp] Error on query 'visuomotor interception moving target': Expecting value: line 1 column 1 (char 0)
[dblp] Error on query 'interceptive reaching target motion': Expecting value: line 1 column 1 (char 0)
[dblp] Error on query 'mobile manipulation dynamic grasping moving objects': Expecting value: line 1 column 1 (char 0)
[openreview] Error on query 'visuomotor interception moving target': {'name': 'RateLimitError', 'message': 'Too many requests: You have made 7 requests, surpassing the limit of 3 requests. Please try again in 11 seconds (2026-12-17-20580651)', 'status': 429, 'details': {'limit': 3, 'remaining': 0, 'resetTime': '2026-12-17T17:43:51.474Z', 'used': 7, 'current': 7, 'reqId': '2026-12-17-20580651'}}
[openreview] Error on query 'mobile manipulation dynamic grasping moving objects': {'name': 'RateLimitError', 'message': 'Too many requests: You have made 7 requests, surpassing the limit of 3 requests. Please try again in 7 seconds (2026-12-17-20593896)', 'status': 429, 'details': {'limit': 3, 'remaining': 0, 'resetTime': '2026-12-17T17:44:51.625Z', 'used': 7, 'current': 7, 'reqId': '2026-12-17-20593896'}}
[semantic_scholar] Error on query 'interception moving target human reaching': 429 Client Error:  for url: https://api.semanticscholar.org/graph/v1/paper/search?query=interception+moving+target+human+reaching&offset=0&limit=10&fields=title%2Cauthors%2Cyear%2Cabstract%2CcitationCount%2Curl%2Cvenue%2CpublicationDate%2CexternalIds&year=2024-2026
[semantic_scholar] rate limit detected; skipping remaining queries.
```
