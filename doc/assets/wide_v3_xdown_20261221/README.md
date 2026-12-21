# Level02 回放与数据复核

仓库版本 `87dcce0`。只读加载训练记录和检查点，没有更新模型参数。脚本名中 w 是 Wide，a 是 Aligned，3 对应 V3 XDown，2 对应 V2。文件名最后两个数字为训练千步数和评估物体数。45 件结果合并 26 与 19 两批，不能再次与两批累加。

## 数据

- [训练窗口](windows.csv) · [完整曲线](training.csv) · [各记录点各物体成败数](training_objects.csv)。按训练保存的 YAML 检查候选文件哈希，核对各物体与总窗口计数。每 240 步一个点。15k 截止到 14,880 步，30k 截止到 30,000 步，各取最近 10 个点。
- [回放总表](summary.csv) · [逐关节统计](joints.csv) · [配对结果](pairs.csv) · [终止原因](outcomes.csv) · [逐物体](by_object.csv) · [30k 首次近距闭爪前位姿量](closure.csv.gz)。目录内 8 份带实验编号的 csv.gz 均为逐回合明细。
- [抓稳判定](../../../DQ_high-level/utils/pick_success.py)使用比静置高度高至少 20 cm、末端距物体小于 20 cm、夹爪指令为闭合，连续保持 10 个高层步。近距闭爪取[评估器](../../../DQ_high-level/eval_level03_multi.py)首次在 20 cm 内从开变闭的指令。闭爪前姿态取执行这条指令之前的测量，指令与真实接触可能存在时差。
- `init` 包含初始 TCP 位置、物体与机器人根状态、关节、带高、带速、桌壁位置。不同策略逐一核对物体、序号、初态，45 件均匀计权。配对差值为左减右，在每件物体内部按同一场景四种成败组合重采样 10,000 次，报告 2.5% 与 97.5% 分位数。区间描述这组固定物体和权重下的场景抽样波动。训练随机种子均为 44。
- 每 5 ms 读取实测关节角并和模拟器六轴上下限取最小距离。闭爪数据只看有该指令的回合，全程数据仅统计首次回合，多个关节同时贴限时合并时间。1 秒是累计值，未要求连续。车轮接触复用[前次轮缘位置和反作用力判据](../wheel_joints_20261220/README.md)，车身撞桌按环境终止标志单独计数。关节角接近限位不能直接换算为 IK 失败。PhysX 异常按首回合是否已经结束复核。
- `success_first_before/during/lift/hold` 分别表示在成功回合中，首次贴限出现在近距闭爪指令之前、执行该指令的控制步、之后到首次抬升达标、首次抬升达标以后。没有贴限的成功回合计入 `success_clear`。
- 抓盒时把 TCP 的 Y 轴变换到物体坐标系，取与最短边无向夹角。白糖盒用物体 Z，立顿茶盒用物体 Y。俯角从世界竖直向下量起，+X 仰角从水平面量起。闭爪相对速度取评估器控制步末值。

## 复现

在仓库根目录执行。使用本机 dqwbc 环境与 isaac 分析环境。复用仓库[采集脚本](../wheel_joints_20261220/sense.py)和[回放设置](../shapes26_hard_20261219/sweep.py)，缩小 PhysX 缓冲区。每组每件 60 个环境各计第一个回合，原 26 件用种子 32001，新增 19 件用 32002。每条策略加载各自保存的配置。大体积原始轨迹仅临时保留，整轮约需 10 GB。GPU 仿真重复运行可能有少量差异。

```bash
conda activate dqwbc
d=doc/assets/wide_v3_xdown_20261221
py=/home/hehui/miniconda3/envs/isaac/bin/python
scratch=$(mktemp -d)
bash "$d/replay.sh" "$scratch"
"$py" "$d/check.py" "$scratch"/[wa]*_??
cp "$scratch"/*.csv.gz "$d/"
"$py" "$d/geometry.py" "$scratch"
```

已有逐回合明细时，直接执行下面三条命令。

```bash
"$py" "$d/train_stats.py"
"$py" "$d/summarize.py"
"$py" "$d/figures.py"
```
