# Level02 旋转修正诊断复现

[解读与下一步](../../Level02_Wide为何没有动作评分器_论文核查与下一步_20261221.md) · [配对统计](rotation.txt) · [逐场景数据](paired_rotation.csv) · [分物体统计](swap_objects.csv)

基于仓库内 Wide V3 XDown s44 的 30k 权重、Level02、种子 32500，每件物体 20 个环境，只取每个环境首回合。沿用[既有评估器](../shapes26_hard_20261219/sweep.py)。代码仅在独立评估进程中临时替换解码函数，不写训练目录。运行时从仓库根目录执行。

```bash
conda activate dqwbc
export OUT=$(mktemp -d)
l=doc/assets/wide_literature_20261221
py=/home/hehui/miniconda3/envs/isaac/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash "$l/replay.sh" 0 self zero fixed swap swap2 swap3 swap_y swap_swing post_only
"$py" "$l/report.py" | tee "$l/rotation.txt"
"$py" "$l/linear_probe.py" | tee "$l/linear_probe.txt"
"$py" "$l/pair_audit.py" | tee "$l/pair_audit.txt"
```

- 0、self 分别为原策略与读取自己的三维旋转序列重新执行，检查首回合每一步完全一致。zero 删除候选系旋转修正，fixed 固定在首次锁定值。只干预首次锁定至近距闭爪指令，后续抬升、重试继续用策略。候选仍随物体运动，位置修正、退距、闭爪和底盘继续按当前状态输出。接近方向改变会影响退距路径。
- swap、swap2、swap3 在同物体、同抓姿编号、锁定时同参考时刻内循环打乱索引，各用随机种子 44、45、46。无同伴组保持原样且不计入交换统计。从锁定起逐步使用另一回合的三维旋转输出，供体较短时保持最后值。对应的原始供体索引在 donor 列。这是三次重排，同一训练权重和同一批场景。
- swap_y、swap_swing 沿用第一次的供体。将候选系四元数拆为 swing × twist_y，前者改变两指开合轴方向，后者绕该轴转腕。一次只换一个分量。两者重新合成后仍限制在原 60° 内，必要时只缩短 twist。报告中的 fraction clipped 是交换时发生截断的控制帧比例。
- 匹配要求首回合锁定有效，初态、锁定前动作、锁定步、当步状态、特征、原输出和原候选严格相同。打印开头是全部 900 次，正文引用 full common、all swaps、parts 的共同有效子集。按物体整组重采样 20,000 次给出差值的描述性区间。未跨训练种子。俯抓取近距闭爪指令前的实际 TCP 接近轴与竖直向下夹角不超过 30°。近限步取实测 J1–J6 任一离上下限小于 5°，扣分量按当前配置的 10° 起算、0.1 系数逐步重算。原模型训练未用这笔扣分。
- [特征测试](linear_probe.txt)与[旧评分器复核](pair_audit.txt)只读前一批[已保存数据](../wide_twist_20261221/README.md)。特征测试按每件物体的场景序号模 5 分折，用训练折统计量标准化输入，线性层预测候选系接触平移和旋转向量。无干预的 572 个正样本中，407 个能在训练折找到同物体同候选。标签只用于离线测试。
- [距离测试](distances.txt)依赖上一批回放的原始轨迹。在新的临时目录单独生成。报告按物体重采样 10,000 次。每个起点先平均成功与失败的成对比较，打平计半分。

```bash
export OUT=$(mktemp -d)
bash doc/assets/wide_twist_20261221/replay.sh 0 -15 15
"$py" "$l/distances.py" "$OUT" | tee "$l/distances.txt"
```

post_only 额外测试独立的闭爪后动作头。首次锁定触发后，仅在 POST 模式下令三轴旋转增量归零，其余量仍闭环执行。核对切换之前的动作完全一致。near_s、post_near_s 在每个高层动作末按 J1–J6 任一距限位不足 5° 判断，并用该控制步实际持续时间累加。一次有多关节贴限也只计一次。该时间是采样估计。
