# Contact-Guided Exploration 与 Wide 的数据核查

[精读及建议](../../papers/Contact-Guided-Exploration.md) · [本地原文](../../papers/Contact-Guided-Exploration.pdf)

## 数据来源

- [stages.csv](stages.csv) 来自已存的 [45 件物体配对评估](../wide_v3_xdown_20261221/README.md)。`w3_30` 是 Wide V3 XDown 30k，`a3_30` 是同库 Aligned，`w3_15` 只含原 26 件。每件 60 个首回合。all、26、19 和各物体是同一批数据的不同汇总，不能相加。贴限取 J1–J6 任一离限位不足 5°，累计时长使用物理步采样的 any_ms。
- [training.csv](training.csv) 来自 Wide V3 XDown 训练种子 44 的 TensorBoard。每隔 240 步一条，每行是截至指定步数前 10 条的等权均值。奖励列是乘过权重的每步贡献，total 是 SuccessRate / total，按近期结束的回合计。与固定权重评估的物体等权抓稳率不同。
- [bank.csv](bank.csv) 是当前 V4 Mixed 文件中 45 × 30 个 `piper_tcp` 的几何量。每件分别求 TCP 距物体原点的距离、TCP +Z 与指向原点方向的夹角、原点到 +Z 所在直线的垂距的中位数。selection_pass_all 是建库时筛选集通过数，独立试抓结果见[另一次静态评估](../../Level02_45件混合候选V4_20261221.md)。
- [measurements.csv](measurements.csv) 和 [ranking.csv](ranking.csv) 是探索分析，来自[原有 0、−15°、+15° 三路回放](../wide_twist_20261221/README.md)，评估种子 32500。只比较成败不同、三路在指定时点都可观测且尚未抬升达标的场景。每个起点先平均成功与失败的成对比较，再给各起点等权。record_proxy 用高层记录模拟锁定后接近距离刷新项，未还原底层每次状态更新。
- 新回放用相同训练种子 44 的 [15k](episodes_15000.csv) 和 [30k](episodes_30000.csv) 检查点。Level02，评估种子 62101，每件 20 个起点，共 900 个起点 × 2。核对初始高层观测、带高、带速、关节和静置高度逐项相等。仅取每个环境首回合。15k 日志中环境 531、666、661 在第 54、57、61 步报 PhysX 异常，分别晚于其首回合结束的第 50、55、51 步。两组统计中均无物理异常终止。它们只检验同一训练过程的已见物体，未检验跨训练种子或 V4 性能。

## 测量细节

[评估器](../../../DQ_high-level/eval_level03_multi.py#L613)按执行后距物体 20 cm 以内、闭爪指令由开转闭记录 closure_found。抓稳要求达到相对静置高度 20 cm、闭爪且距离小于 20 cm，连续保持 10 个高层步。闭爪后分析用[策略模式](../../../DQ_high-level/modules/hybrid_grasp.py#L230)首次进入 POST 的触发动作作为第 1 步。其判断依据是动作前的距离和本步闭爪指令，两个时间定义有差别。要求在首回合结束前能观察到 POST。

- [before.csv](before.csv) 和 [before_summary.csv](before_summary.csv) 在触发动作之前比较实测 TCP。origin 是到物体原点的距离，nearest 是到当前帧最近名义候选的距离，selected 用当步编号对应的当前名义候选，未加未来外推和修正。jaw_pair 将 TCP 沿 Y 轴向两侧各移 3 cm 作为虚拟指点，取允许交换左右指的最小均方根距离。只是几何比较。
- [holdout.csv](holdout.csv) 保存触发后第 1、2、3 步末的结果，后两步要仍在首回合内。每个高层步包含 7 或 8 个 20 ms 低层周期。step_stable 是最近一个高层步中物体原点在 TCP 坐标系的位移取负值，第一步没有前一个闭爪观测，故留空。stable 用最后 100 ms。tcp_near 和 min_distance_score 分别是当前和历史最短 TCP 距离的负值。距离单位为米。height 为物体相对初始静置高度。both1 是从触发至指定时点保持闭爪且两指合力各超过 1 N 的低层帧占比，both05 和 both2 使用 0.5、2 N。both_last 只看窗口末帧，both_once 表示至少连续两帧成立。close_kept 表示全窗口指令均为闭合。这里合力是各指净接触力向量的模，不能分辨碰到了什么。
- [holdout_summary.csv](holdout_summary.csv) 排除观察窗结束前已经抬升达标的回合。每个物体内穷举一成一败的组合，看哪个信号更偏向成功一方，打平计 0.5，再给有成败两种结果的物体等权。within10mm 指两场当时 TCP 到物体原点的距离相差 ≤10 mm，并非要求 TCP 离原点 ≤10 mm。只代表较窄距离范围内的补充信息。all 为不作距离筛选的结果。组合会共用回合，区间按物体整组重采样 10,000 次，非独立回合或跨训练种子的置信区间。
- [marker.csv](marker.csv) 和 [marker_objects.csv](marker_objects.csv) 在第 2 步末、尚未抬升达标时统计。闭爪指令维持两步且末帧双指各超过 1 N，另要求相对位移不超过给定阈值。precision 是标中回合中最终抓稳的比例，recall 是成功回合中被标中的比例。窗口后允许策略重新尝试，标签是整回合最终结果，不认定第一次夹持就成功。10 mm 是解释用阈值，同时报告 5、15、20 mm。它不是部署条件。

## 复算

从仓库根目录执行，第一段只读已存轨迹和候选库，不调用仿真。下面的脚本会刷新本目录对应 CSV。

```bash
a=doc/assets/contact_guidance_20261221
py=/home/hehui/miniconda3/envs/isaac/bin/python
"$py" "$a/bank.py"
"$py" "$a/diagnose.py"
"$py" "$a/before.py"
```

需要从本地检查点重放时，使用以下命令。第一次读取已有训练日志，随后运行两份固定权重，不更新策略。最后两条可选，用于重建更早的三个腕部偏置组。

```bash
conda activate dqwbc
a=doc/assets/contact_guidance_20261221
py=/home/hehui/miniconda3/envs/isaac/bin/python
python "$a/training.py"
export OUT=$(mktemp -d)
bash "$a/evaluate.sh"
"$py" "$a/diagnose.py" --holdout "$OUT"
"$py" "$a/before.py" --raw "$OUT"

export OUT=$(mktemp -d)
bash doc/assets/wide_twist_20261221/replay.sh 0 -15 15
"$py" "$a/diagnose.py" --raw "$OUT"
```
