# ITG 评审复核材料

[评审正文](../../ITG_顶会审稿与拦截时间诊断_20261213.md) · [离线交互页](explore.html) · [检索附录](allinone.md)

## 数据来自哪里

- 已有的 [9,000 回合归档](../itg_hold_20261213/review.zip)属于 a907473，训练种子 44，评估种子 2026。由 audit.py 只读解包，按 wave、env_id 对齐，逐行验证 object、时间和事件。breakdown.csv 是互斥失败分解与 5 秒结果，archive.json 是配对诊断。
- 本目录的 early 和 level03 分别对应 10k 和 25k。两次均在 1e6b9c8 上用同一位置版训练 run，种子 44，评估种子 2026，30 个物体各 34 回合。每次 1 波，使用相同的原始场景种子。两个检查点仍是同一训练，和历史补测的第一波可能重叠。不要合并当作更多独立样本。重复仿真可能有细小的物理差异。
- grid_probe.py 在当前进程给仓库评估函数增加旁路记录。没有改动项目的 Python 源码或已有数据。使用检查点中对应的 reach_learner.target，按 0.075 秒重查全身到达模型。动作、任务回报、执行顺序和终止逻辑仍来自原始评估器。日志里训练专用 esra_schedule 未载入的警告在两次评估都出现。实际评估不计算辅助更新，归一化冻结检查通过。
- 两组目录中 episodes.csv 由评估器导出，summary.json 为其自动汇总。grid_0.npz 中 h 为 61 个时域，m、cand 为每个时域的最优裕度和候选编号。tau 与 phi 为环境原记录，dist 为末端距物体原点距离。前三维可理解为状态时刻、环境号、时域。flags 为每个转移的存活、举升、本步是否第一次触发合爪记录。状态数组含 reset 初态，多一行。停止后的无效状态填 NaN，候选编号填 255。
- audit.json 中 4、2、1 是网格抽取步长，分别对应 0.30、0.15、0.075 秒。alternatives.json 的 single 采用最近的 0.30 秒网格点，读取一次未来耗时。只比较信号，不能代替新策略的学习曲线。spikes.csv 是 $|F|>0.2$ 的非终止首次合爪切片，剔除了已达举升的回合状态。
- penalty.csv 中 all 含复位后第一步，skip_first 去掉第一步。两者都只取首次举升之前未终止的转移，不含举升当步。n_effect_over_1s 是在同一预动作状态将全部耗时加减 20 毫秒，任意一次输出变动超过一秒的状态数。jumps_over_1s 是沿原仿真轨迹相邻两步变化超过一秒的转移数。两者不能混用。
- 当前仓库忽略 doc 里的 JSON，附带 [原始与派生 JSON 备份](records.zip)，如只复制受版本管理的文件，可在本目录按需解压。运行早期与后期诊断需要两组 grid_0.npz 和 episodes.csv。没有打包模型权重或训练日志。

## 离线复算

在本目录运行，无需 GPU。使用本机 dqwbc 环境的 Python 3.8、NumPy 1.24.4。绘图另需 Matplotlib 和系统 Noto Sans CJK 字体。

```bash
P=/home/hehui/miniconda3/envs/dqwbc/bin/python
"$P" -B audit.py early
"$P" -B audit.py level03
"$P" -B compare.py early
"$P" -B compare.py level03
"$P" -B penalty.py
"$P" -B plot.py
"$P" -B explorer.py
```

## 重新运行无训练仿真

在当前目录执行，输出目录须为不存在的绝对路径。脚本使用 DQ_high-level 中的原始检查点与普通 Level03。每组只支持这里用的一波 1,020 个回合。复算程序按同一结构读取。下面两个命令应先后运行。

```bash
R="$(mktemp -d)"
STEP=10000 bash run_grid.sh "$R/early"
STEP=25000 bash run_grid.sh "$R/level03"
```

已有汇总以本次保存的数据为准。合成测试在 penalty.py 中，覆盖静止退化、斜率条件和对网格预测误差的扰动上界。新评分没有进入在线训练，也没有进行真机实验。
