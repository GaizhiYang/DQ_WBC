# Wide 的局部修正怎么学、怎么评价

2026-12-21 · [直接看实验和决策](doc/Level02_Wide为何没有动作评分器_论文核查与下一步_20261221.md)

## 一、数据库检索

保留原检索排名便于复核，序号有间隔。检索条目根据标题和摘要筛选，细读的论文见后文。引用数、日期与刊会名沿用各索引返回的元数据。

per-source hits: arxiv=20, dblp=0, open_alex=20, openreview=1, semantic_scholar=0, crossref=20 · unique papers: 51 (10 cross-source duplicate records merged) · 8 filtered as irrelevant

未筛选记录见 [search.json](doc/assets/wide_literature_20261221/search.json)。DBLP 返回解析错误，OpenReview 与 Semantic Scholar 限流。错误原文附后。

| # | Title | Date | Venue | Citations | Score | Sources |
|---|---|---|---|---:|---:|---|
| [1](https://doi.org/10.1109/icra57147.2024.10611431) | Learning Extrinsic Dexterity with Parameterized Manipulation Primitives | 2024-05 | Proceedings - IEEE International Conference on Robotics and Automation/Proceedings | 21 | 6 | open_alex |
| [2](https://doi.org/10.1109/lra.2024.3495333) | GAP-RL: Grasps as Points for RL Towards Dynamic Object Grasping | 2024-11 | IEEE Robotics and Automation Letters | 13 | 6 | open_alex |
| [3](https://doi.org/10.3390/fi17100437) | Deep Reinforcement Learning for Adaptive Robotic Grasping and Post-Grasp Manipulation in Simulated Dynamic Environments | 2025-09 | Future Internet | 13 | 6 | open_alex, crossref |
| [4](https://doi.org/10.1109/case59546.2024.10711690) | Dynamic Grasping with a Learned Meta-Controller | 2024-08 | IEEE International Conference on Automation Science and Engineering (CASE) | 9 | 6 | open_alex |
| [5](https://doi.org/10.1109/tase.2025.3629383) | Dynamic Grasping Based on Reinforcement Learning and Differentiable MPC | 2025-01 | IEEE Transactions on Automation Science and Engineering | 3 | 6 | open_alex |
| [6](https://doi.org/10.48550/arxiv.2410.23701) | Get a Grip: Multi-Finger Grasp Evaluation at Scale Enables Robust Sim-to-Real Transfer | 2025-01 | Conference on Robot Learning | 25 | 5 | open_alex |
| [7](https://doi.org/10.48550/arxiv.2509.22149) | DemoGrasp: Universal Dexterous Grasping from a Single Demonstration | 2026-04 | International Conference on Learning Representations | 21 | 5 | open_alex |
| [9](https://openreview.net/forum?id=WI8rrwYJdT) | STAIR: Addressing Stage Misalignment through Temporal-Aligned Preference Reinforcement Learning | 2025-04 | NeurIPS.cc/2025/Conference | 0 | 5 | openreview |
| [10](https://doi.org/10.2139/ssrn.7483301) | A Continuous Passion Fruit Harvesting Strategy Integrating Multi-Pose Grasping, Reinforcement Learning, and Imitation-Guided Path Planning | — | — | 0 | 5 | crossref |
| [11](https://doi.org/10.1109/lra.2024.3498776) | DexDiffuser: Generating Dexterous Grasps With Diffusion Models | 2024-11 | IEEE Robotics and Automation Letters | 125 | 4 | open_alex |
| [12](https://doi.org/10.1109/icra57147.2024.10611601) | Towards Feasible Dynamic Grasping: Leveraging Gaussian Process Distance Field, SE(3) Equivariance, and Riemannian Mixture Models | 2024-05 | Proceedings - IEEE International Conference on Robotics and Automation/Proceedings | 15 | 4 | open_alex |
| [13](https://doi.org/10.1109/tmech.2024.3450269) | Reinforcement Learning Grasping With Force Feedback From Modeling of Compliant Fingers | 2024-09 | IEEE/ASME Transactions on Mechatronics | 13 | 4 | open_alex |
| [14](https://doi.org/10.1109/tase.2025.3541768) | Dexterous Pre-Grasp Manipulation for Human-Like Functional Categorical Grasping: Deep Reinforcement Learning and Grasp Representations | 2025-02 | IEEE Transactions on Automation Science and Engineering | 13 | 4 | open_alex, crossref |
| [15](https://doi.org/10.1109/icra55743.2025.11127792) | Composing Dextrous Grasping and In-Hand Manipulation via Scoring with a Reinforcement Learning Critic | 2025-05 | Proceedings - IEEE International Conference on Robotics and Automation/Proceedings | 12 | 4 | open_alex |
| [16](https://doi.org/10.1109/icra57147.2024.10610402) | 6-DoF Grasp Pose Evaluation and Optimization via Transfer Learning from NeRFs | 2024-05 | Proceedings - IEEE International Conference on Robotics and Automation/Proceedings | 5 | 4 | open_alex |
| [17](https://doi.org/10.1109/icac65379.2025.11196276) | Reinforcement Learning-based Pushing-Grasping Tasks with Grasp Success Prediction | 2025-08 | 2025 30th International Conference on Automation and Computing (ICAC) | 1 | 4 | crossref |
| [18](http://arxiv.org/abs/2610.10283v1) | Temporal Visuo-Tactile Learning for Dexterous Grasp Stability | 2026-10 | arXiv | 0 | 4 | arxiv |
| [19](https://doi.org/10.2139/ssrn.7274279) | DCR-Net: Lightweight Dual-Stage Context Refinement for Visual Grasp Perception in Autonomous In-Space Assembly | — | — | 0 | 4 | crossref |
| [20](https://doi.org/10.1109/iccv51701.2025.01085) | Evolvinggrasp: Evolutionary Grasp Generation Via Efficient Preference Alignment | 2025-10 | IEEE/CVF International Conference on Computer Vision (ICCV) | 14 | 3 | open_alex |
| [21](https://doi.org/10.1109/lra.2024.3443593) | DiPGrasp: Parallel Local Searching for Efficient Differentiable Grasp Planning | 2024-08 | IEEE Robotics and Automation Letters | 11 | 3 | open_alex |
| [22](https://doi.org/10.15607/rss.2026.xxii.059) | DexEvolve: Evolutionary Optimization for Robust and Diverse Dexterous Grasp Synthesis | 2026-07 | Robotics: Science and Systems | 5 | 3 | open_alex |
| [23](https://doi.org/10.1109/crc60659.2023.10488656) | Stable Robotic Grasping with Center-Guided Grasp Pose Estimation | 2024-12 | 2023 8th International Conference on Control, Robotics and Cybernetics (CRC) | 1 | 3 | crossref |
| [24](https://doi.org/10.48550/arxiv.2611.29907) | UnderGrasp: Envelopment-Oriented Grasp Refinement for an Underactuated Gripper | 2026-11 | arXiv | 0 | 3 | open_alex |
| [25](https://doi.org/10.5302/j.icros.2025.25.0128) | Grasp Pose Refinement via Object-centric Scoring | 2025-10 | Journal of Institute of Control Robotics and Systems | 0 | 3 | open_alex |
| [26](https://doi.org/10.48550/arxiv.2611.07651) | GraspBench: Execution-Aware Cross-Robot Evaluation of 6-DoF Grasp Generation in MuJoCo | 2026-11 | arXiv | 0 | 3 | open_alex |
| [27](http://arxiv.org/abs/2404.04643v2) | Constrained 6-DoF Grasp Generation on Complex Shapes for Improved Dual-Arm Manipulation | 2024-04 | arXiv | 0 | 3 | arxiv |
| [28](http://arxiv.org/abs/2502.16311v1) | Supermarket-6DoF: A Real-World Grasping Dataset and Grasp Pose Representation Analysis | 2025-02 | arXiv | 0 | 3 | arxiv |
| [29](http://arxiv.org/abs/2607.03557v2) | CoorGrasp: Coordinated Contact Control for Adaptive Dexterous Grasping Under Uncertainty | 2026-07 | arXiv | 0 | 3 | arxiv |
| [30](https://doi.org/10.2139/ssrn.5340154) | Reactive Grasp Planner for Dynamic Grasping of Moving Objects | — | — | 0 | 3 | crossref |
| [31](https://doi.org/10.1109/ecmr65884.2025.11163001) | Image-based 3D Grasp Pose Estimation for Efficient Targeted Grasping | 2025-09 | 2025 European Conference on Mobile Robots (ECMR) | 0 | 3 | crossref |
| [33](https://doi.org/10.2139/ssrn.7694038) | A lightweight Grasp Prior-Guided Imitation Learning for Ambiguous Dual-Arm T-Shirt Grasping and Spreading Under Limited Demonstrations | — | — | 0 | 3 | crossref |
| [34](https://doi.org/10.1109/tmech.2025.3593513) | Anthropomorphic Grasp Motion Planning for Humanoid Robots via Learned Riemannian Metric and Dextrous Grasp Evaluator | 2026-02 | IEEE/ASME Transactions on Mechatronics | 2 | 2 | crossref |
| [35](https://doi.org/10.48550/arxiv.2608.00946) | GraRe: Grasp Candidate Re-Ranking for Frozen 6-DoF Grasp Detectors | 2026-08 | arXiv | 1 | 2 | open_alex |
| [39](http://arxiv.org/abs/2501.02149v1) | Attribute-Based Robotic Grasping with Data-Efficient Adaptation | 2025-01 | arXiv | 0 | 2 | arxiv |
| [40](http://arxiv.org/abs/2409.14403v1) | GraspMamba: A Mamba-based Language-driven Grasp Detection Framework with Hierarchical Feature Learning | 2024-09 | arXiv | 0 | 2 | arxiv |
| [41](http://arxiv.org/abs/2511.13247v1) | Force-Aware 3D Contact Modeling for Stable Grasp Generation | 2025-11 | arXiv | 0 | 2 | arxiv |
| [42](https://doi.org/10.15607/rss.2025.xxi.105) | Dexonomy: Synthesizing All Dexterous Grasp Types in a Grasp Taxonomy | 2025-06 | Robotics: Science and Systems XXI | 20 | 1 | crossref |
| [44](https://doi.org/10.1109/ro-man63969.2025.11217855) | HI-Grasp: Human-Inspired Grasp Network for Intuitive and Stable Robotic Grasp | 2025-08 | 2025 34th IEEE International Conference on Robot and Human Interactive Communication (RO-MAN) | 3 | 1 | crossref |
| [45](https://doi.org/10.1109/oceans55160.2024.10753754) | Clustered Grasp Volumes for Improved Grasp Selection | 2024-09 | OCEANS 2024 - Halifax | 2 | 1 | crossref |
| [46](https://doi.org/10.1109/airc64931.2025.11077518) | Grasp-Sym: A Neuro-Symbolic Approach to Robust Grasp Classification | 2025-05 | 2025 6th International Conference on Artificial Intelligence, Robotics and Control (AIRC) | 1 | 1 | crossref |
| [47](http://arxiv.org/abs/2511.07418v1) | Lightning Grasp: High Performance Procedural Grasp Synthesis with Contact Fields | 2025-11 | arXiv | 0 | 1 | arxiv |
| [49](http://arxiv.org/abs/2607.25049v3) | FIRMGrasp: A Friction-Informed Risk Margin for Robust Grasp Synthesis | 2026-07 | arXiv | 0 | 1 | arxiv |
| [50](https://doi.org/10.32920/25417264.v1) | Grasp Taxonomy and Grasp Synthesis of Continuum Robots | — | — | 0 | 1 | crossref |

## 二、补充文献（Model Knowledge 与定向查找）

为解释最初的 PPO 设计，补入早于检索窗口的基础论文。下列论文另查过原文，链接放在阅读路线和[具体分析](doc/Level02_Wide为何没有动作评分器_论文核查与下一步_20261221.md)中。

| 编号 | 论文 | 第一作者 | 年份与来源 | 选择理由 |
|---|---|---|---|---|
| A | Proximal Policy Optimization Algorithms | John Schulman | 2017, arXiv | 策略用优势和采样动作的概率比更新。 |
| B | QT-Opt: Scalable Deep Reinforcement Learning for Vision-Based Robotic Manipulation | Dmitry Kalashnikov | 2018, CoRL | 用动作价值函数和搜索挑选控制动作。 |
| C | Hybrid Actor-Critic Reinforcement Learning in Parameterized Action Space | Zhou Fan | 2019, IJCAI | 离散和连续策略可以共用状态价值网络。 |
| D | 6-DOF GraspNet: Variational Grasp Generation for Object Manipulation | Arsalan Mousavian | 2019, ICCV | 静态候选评分与迭代细化。 |
| E | Goal-Auxiliary Actor-Critic for 6D Robotic Grasping with Point Clouds | Lirui Wang | [CoRL，PMLR 2022](https://proceedings.mlr.press/v164/wang22a.html) | 用已有成功轨迹产生目标姿态标签。 |
| F | DynaMOMA: Instantaneous Prediction of Grasp Poses for Mobile Manipulation of Dynamic Objects | Zhinan Yu | 2026, arXiv | 以当前和未来抓姿共同引导全身控制。 |
| G | GraspTune: Tactile-Driven Execution Refinement for Robust Grasping | Juntao Li | 2026, arXiv | 根据残差动作序列预测接触，再用 PPO 训练执行。 |
| H | The Mirage of Action-Dependent Baselines in Reinforcement Learning | George Tucker | 2018, ICML | 区分降低梯度方差与直接给动作排序。 |

## 三、检索总结

### 1. 范围

2024–2026 年，查询词为 “dynamic grasping reinforcement learning grasp pose” 和 “grasp refinement grasp evaluator”。去重后 51 条，保留 43 条，另列 8 篇补充阅读。以下统计仅用保留的数据库记录。

### 2. 趋势

2024 年 12 篇、2025 年 17 篇、2026 年 9 篇、日期缺失 5 篇。主要来源包括 arXiv、RA-L、ICRA。2024 年已有研究用预标注抓姿训练动态抓取，较新的工作还考察跨机器人执行与接触稳定性。按返回的姓名原文，保留集没有重复署名，无法据此判断哪个团队主导。检索有条数上限，年份数量不能代表领域发文趋势。

### 3. 主题

| 主题 | 主要问题 | 表中编号 |
|---|---|---|
| 动态抓取 | 在何时选用目标姿态、何时重规划 | 2、4、5 |
| 评分和重排 | 抓姿本身的几何、物理可行性和相对排序 | 6、16、35 |
| 局部调整 | 从初始抓姿出发优化位置和方向 | 21、24、25 |
| 执行后果 | 双指接触、稳定性和抓稳反馈 | 13、18、29 |
| 联合决策 | 给动作原语和后续操作选择合适参数 | 1、15、17 |

### 4. 标题关键词

按包含该词族的标题篇数计，每篇每项最多一次。

| Keyword | Count |
|---|---:|
| grasp / grasping | 41 |
| learning | 13 |
| reinforcement learning | 8 |
| dexterous / dexterity | 8 |
| robot / robotic | 7 |

### 5. 已发表论文引用数前五

| Rank | Title | Year | Citations |
|---|---|---|---:|
| 1 | [DexDiffuser: Generating Dexterous Grasps With Diffusion Models](https://doi.org/10.1109/lra.2024.3498776) | 2024 | 125 |
| 2 | [Get a Grip: Multi-Finger Grasp Evaluation at Scale Enables Robust Sim-to-Real Transfer](https://doi.org/10.48550/arxiv.2410.23701) | 2025 | 25 |
| 3 | [Learning Extrinsic Dexterity with Parameterized Manipulation Primitives](https://doi.org/10.1109/icra57147.2024.10611431) | 2024 | 21 |
| 4 | [DemoGrasp: Universal Dexterous Grasping from a Single Demonstration](https://doi.org/10.48550/arxiv.2509.22149) | 2026 | 21 |
| 5 | [Dexonomy: Synthesizing All Dexterous Grasp Types in a Grasp Taxonomy](https://doi.org/10.15607/rss.2025.xxi.105) | 2025 | 20 |

### 6. 第一作者累计引用数前五

| Rank | Author | Papers in set | Total citations |
|---|---|---:|---:|
| 1 | Zehang Weng | 1 | 125 |
| 2 | Tyler Ga Wei Lum | 1 | 25 |
| 3 | Shih-Min Yang | 1 | 21 |
| 4 | Haoqi Yuan | 1 | 21 |
| 5 | Jiayi Chen | 1 | 20 |

### 7. 建议阅读路线

1. [H-PPO §3](https://arxiv.org/pdf/1903.01344) 先看为什么两个策略分支可以共用一个 V(s)。
2. [6-DOF GraspNet §3](https://arxiv.org/pdf/1905.10520) 看静态评分器需要怎样的正例和负例。
3. [GA-DDPG §3.5–3.6](https://arxiv.org/pdf/2010.00824) 看成功抓取怎样形成辅助标签。
4. [GAP-RL §IV-E](https://arxiv.org/pdf/2410.03509) 对照移动目标的姿态距离、辅助任务和抓稳奖励。
5. [GraspTune 式 12–13、18](https://arxiv.org/pdf/2609.24180) 区分训练时预测接触后果和执行时直接输出修正。

补充对照可看 [PPO](https://arxiv.org/pdf/1707.06347)、[QT-Opt](https://arxiv.org/pdf/1806.10293)、[DynaMOMA](https://arxiv.org/pdf/2606.25295) 和 [Tucker 等对动作相关基线的分析](https://proceedings.mlr.press/v80/tucker18a.html)。

## 四、检索异常原文

```text
[dblp] Error on query 'dynamic grasping reinforcement learning grasp pose': Expecting value: line 1 column 1 (char 0)
[dblp] Error on query 'grasp refinement grasp evaluator': Expecting value: line 1 column 1 (char 0)
[openreview] Error on query 'grasp refinement grasp evaluator': {'name': 'RateLimitError', 'message': 'Too many requests: You have made 5 requests, surpassing the limit of 3 requests. Please try again in 17 seconds (2026-12-21-4756440)', 'status': 429, 'details': {'limit': 3, 'remaining': 0, 'resetTime': '2026-12-21T07:00:40.495Z', 'used': 5, 'current': 5, 'reqId': '2026-12-21-4756440'}}
[semantic_scholar] Error on query 'dynamic grasping reinforcement learning grasp pose': 429 Client Error:  for url: https://api.semanticscholar.org/graph/v1/paper/search?query=dynamic+grasping+reinforcement+learning+grasp+pose&offset=0&limit=10&fields=title%2Cauthors%2Cyear%2Cabstract%2CcitationCount%2Curl%2Cvenue%2CpublicationDate%2CexternalIds&year=2024-2026
[semantic_scholar] rate limit detected; skipping remaining queries.
```
