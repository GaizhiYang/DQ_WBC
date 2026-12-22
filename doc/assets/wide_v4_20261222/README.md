# Wide V4 的复核数据

[返回分析](../../Level02_WideV4_五组实验与修正评分_20261222.md) · 仓库版本 `26527b2` · 2026-12-22

## 文件索引

- [objects.csv](objects.csv) 每件 1 行，另有 [便于阅读的精简表](objects.md)。W 代表 Wide + limit，A 代表 ESRA aligned（无贴限项），N 代表 nearest，T 代表 no_margin，P 代表 no_pose，D 为降低目标的额外对照，R 为平滑旋转的额外对照。train_pct 是 10 个训练记录点上的分物体均值，wins 是固定权重的抓稳次数，满分 40。W/A/N/T 的训练区间是 22,800–24,960 步，P 为 16,320–18,480 步。pass3 和 none5 取自 [V4 静态试抓和摆位测试](../../Level02_45件混合候选V4_20261221.md)。
- [train.csv](train.csv) 训练曲线。[windows.csv](windows.csv) 各阶段最后 10 个记录点的平均。除 macro_pct 以百分数表示外，保留 TensorBoard 原始单位。每条原始记录用最近 4,500 个完成回合，先用各物的计数复算，再对照 SuccessRate。不能把 4,500 当成每个物体恰好 100 个独立测试。
- [eval.csv](eval.csv) 评估总表，[episodes_by_object.csv](episodes_by_object.csv) 分物体结果，[pairs.csv](pairs.csv) Wide 与三个对照的配对差。scene 区间对固定 45 件内的 40 个配对场景分别重采样，obj 区间以物体为单位重采样，各 10,000 次。训练种子只有 44，这些区间只度量本批测试的变化。
- [phase.csv](phase.csv) 按实际控制模式统计，[turn.csv](turn.csv) 以第一次进入 POST 的触发步为 0，对齐此前十个控制步。角度使用度数。目标与实测的差按同一样本的两根接近轴计算，再取中位数。对照相邻目标的单步转角时，先将两者各自转入当时的臂座系，使用相对旋转向量最大绝对分量，对照 0.06 rad 上限。
- [高度对照](paired_score_D.csv) 和 [旋转对照](paired_score_R.csv) 每行同一初始场景下两条回放，success 为原策略，alt_success 为修改后的结果。W_44 等为留出折预测值，后缀是评分器初始化种子。rank_margin 为另一种成对排序的打分差，大于零选择修改分支。
- 每个代码对应一个压缩的逐回合 CSV，另有 W_repeat 复现检查。首次近距闭爪用评估器定义，开度命令由非负变负且动作后距离小于 20 cm。enter 指触发 POST 的动作，要求动作前距离小于 20 cm 且开度命令为负。两种统计的事件和分母略有不同。top 为近距闭爪这步执行前的实测角度分类。横向距离和相对高度也取动作前，闭爪相对速度取动作后。dz_cm 相对物体原点，不能跨物体当作绝对抓取高度。书立等非对称物体的中心偏差也不能直接当作对准误差。
- 贴限按每一高层控制步开始时的六个臂关节实测余量判断，再乘实际步长。单关节可重叠，整臂取并集。stable_clear 是抓稳且累计贴限不足 1 秒。hit 为环境判定的底盘撞桌，fall 为物体高度越过环境判定阈值。两项标志可重叠，互斥的终止分类看 outcome。R 的 rot_lock、rot_enter 对应网络原始采样幅度，target_* 为实际平滑后的目标。

## 复现

在仓库根目录执行。下列命令使用本机的 dqwbc 和 isaac 两个 Python 环境。评估结果放进新临时目录，不续训、不写原训练目录。脚本使用 [仓库评估器](../../../DQ_high-level/eval_level03_multi.py) 和 [消融入口](../hybrid_grasp_20261219/ablation.py)，按各自训练方式恢复，调小 PhysX 缓冲区以适配本机显存。

```bash
out=doc/assets/wide_v4_20261222
scratch=$(mktemp -d)
py="$HOME/miniconda3/envs/isaac/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" "$out/read.py" "$scratch"
bash "$out/eval.sh" "$scratch" W A N T P D W_repeat R
"$py" "$out/measure.py" "$scratch" W A N T P D W_repeat R
"$py" "$out/summary.py" "$scratch"
"$py" "$out/check.py" "$scratch"
"$py" "$out/score.py" "$scratch" D
"$py" "$out/score.py" "$scratch" R
"$py" "$out/plot.py"
```

主评估种子 42201，每个环境只统计第一次回合。W_repeat 与 W 的逐步轨迹和回合结果在本机完全一致。check.py 做严格复现核对。其他硬件可能有仿真数值差异。summary.py 列出 PhysX 报警的环境、报警步以及首回合步数，便于排查空闲环境的后续报警。评分器的同一对轨迹在分支前要求观测、动作、关节余量和首次锁定后的选项一致，比较容差见 [score.py](score.py)。
