# 首次锁定时选择局部修正规则

[设计和实测结论](../../Level02_自适应局部位姿修正评分与PPO_20261221.md)

## 用已有特征复算评分器

仓库根目录运行，需要 NumPy、SciPy、pandas 和 PyTorch。运行使用临时目录，不覆盖本次结果。

```bash
a=doc/assets/score_20261221
py=/home/hehui/miniconda3/envs/isaac/bin/python
export OUT=$(mktemp -d)
cp "$a"/{features.npz,pairs.csv} "$OUT/"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" "$a/screen.py"
```

[features.npz](features.npz) 包含 896 个严格配对场景的 164 维决策前特征和环境编号。[screen.py](screen.py) 使用 64、32 两层隐藏层，五折，AdamW，学习率 0.001，每折 60 次全批次更新，随机种子 44 加折号。按场景使用每物体内的 slot 对 5 取余，按物体使用字母排序编号对 5 取余。两个任务的决策都取分数较高的分支，平局选原修正。没有对测试折调阈值。

[validate.txt](validate.txt) 汇总留出结果。[held_out.csv](held_out.csv) 每行对应一个场景。列名中的 preference 为胜负交叉熵，outcome 为各自结果的二元交叉熵。正的 local_minus_full 表示选择小偏转。这里的差是网络原始分数之差。

## 从头回放

需要本地 Wide V3 XDown 的 30k 权重、Isaac Gym 和 GPU。所有改动只在诊断进程内生效，输出写到新的临时目录。

```bash
conda activate dqwbc
a=doc/assets/score_20261221
py=/home/hehui/miniconda3/envs/isaac/bin/python
export OUT=$(mktemp -d)
bash "$a/replay.sh" full local no_rot no_pos no_pose
"$py" "$a/compare.py"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$py" "$a/screen.py" --extract
```

[probe.py](probe.py) 复用[腕部回放](../wrist_20261221/probe.py)，五组都执行 8° 保护。full 保留 Wide、local 限制相对偏转 15°，no_rot、no_pos、no_pose 分别关闭旋转、位置和两者。仅在首次锁定当步到首次 POST 之前执行干预，保留退距。no_pose 回放同时通过前向钩子取出锁定时原 Actor 的 128 维特征，在本步干预前提取。

[compare.py](compare.py) 复用[逐物理步统计](../wrist_20261221/report.py)，按环境编号配对，检查起点、锁定前控制指令、锁定时策略观测、参考候选、时刻、连续样本及 TCP 指令。GPU 物理仿真重跑可能有细微差别，不完全匹配的对剔除。统计基于可观测输入和指令，未比较物理引擎全部内部状态。

- [summary.txt](summary.txt) 保存回放汇总和不一致字段。[episodes_all.csv.gz](episodes_all.csv.gz) 保存 4500 个回合的结果。
- [paired_counts.csv](paired_counts.csv) 中 gains 表示换规则后救回，losses 表示换规则后损失。每行配对数各自计算。
- [pairs.csv](pairs.csv) 中 locked 表示原策略触发了锁定。各规则的 paired 表示能和 full 严格配对。grab 是抓稳，long 是累计贴限满 1 秒，ok 是抓稳且未长时间贴限。角度单位为度，nominal、goal、cmd、tcp 依次为原候选、原修正目标、已有指令、实测夹爪的倾角。swing 为候选与修正后接近轴之间的实际夹角，qdeg 为六轴最小关节余量。以上角度均取首次锁定当步。horizon_id 的 0、1、2、3 对应 0、0.3、0.6、0.9 秒。
