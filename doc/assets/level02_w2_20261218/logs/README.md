# 两次 Level02 训练的日志复算

在仓库根目录使用 dqwbc 环境。先从 TensorBoard 读取并校验各项数据，再画图。可用 `--out` 让两个脚本指向同一新目录。

```bash
D=doc/assets/level02_w2_20261218/logs
python "$D/analyze.py"
python "$D/plot.py"
```

- [训练曲线](training.png) · [数据](curves.csv) · [窗口汇总](windows.csv) · [达标步数](thresholds.csv) · [45 类物体](objects.csv)
- [在线到达时间模型](time_model.png) · [15 次验证](reach_validation.csv) · [动作、奖励和损失](metrics.csv) · [配置差异](config_diff.csv)

## 数据怎么读

`GFM` 和 `W2` 分别取自 `gfm_ekf_level02_shapes45_s44_new` 与 `esra_itg_w2_level02_shapes45_s44_1`。两个 `old_` 行组仅用于与上次旧传送带实验对照。旧实验的带宽、侧桌宽度与台面高差配置有变动，不能据此单独估计把时间奖励权重从 1 改成 2 的作用。

两份新日志各有 125 个同步记录点。每 240 步，`total` 记录最近结束的 4,500 个回合中成功的比例，`macro` 先按物体分组算成功率，再对 45 类等权平均。全体回合与单类回合的成功数和总数都已校验。每种物体结束回合数不同，因此两套数值会有差异。按[环境记录规则](../../../../DQ_high-level/envs/b1z1_pickmulti.py#L825)，超时和失败均进入统计。按[稳抓判定](../../../../DQ_high-level/utils/pick_success.py#L76)，需要高度达静置高度加 20 cm、夹爪距物体小于 20 cm、夹爪命令为负，连续 10 步满足且未发生中断。

表内成功率使用 0–1 之间的小数。`objects.csv` 每个步数列取截至该步最近 10 个记录点的平均，`mean_n` 是同一物体在各窗口中的平均回合数，`delta` 是 W2 减去 GFM。`thresholds.csv` 取首次连续三个记录点达标的第一步，同时保留第三步作为确认。窗口标准差只描述一条训练曲线内的波动。两次实验都是一个训练种子，运行主机也不同，训练效率按采样步数比较。

`metrics.csv` 中的奖励分项已包含权重。末 10 点 W2 的时间塑形均值为 −0.03986，举起成功奖励均值为 0.88260。时间塑形每步按 `0.99 × 下一状态势 − 当前状态势` 计算，终止状态势归零，故不能凭平均分正负判断塑形价值。[时间塑形](../../../../DQ_high-level/utils/margin_task.py#L590) · [动作超出限幅的定义](../../../../DQ_high-level/envs/b1z1_base.py#L2186)

`Reach / validation` 通过[留出部分仿真环境](../../../../DQ_high-level/modules/reachability.py#L603)验证模型，同一物体在训练和验证环境中均可出现。标签是后续真实末端位置与到达它花的时间。模型采用 0.1 的非对称平方损失权重，倾向拟合较快的轨迹，耗时标签是最短可达时间的上界。第 28,800 步验证的 3,729 对样本中，模型平均偏差 −0.288 s，实际用时 3 秒及以上的组绝对误差均值 1.074 s。[误差计算](../../../../DQ_high-level/modules/reachability.py#L716)

`ESRA / tau MAE (s)` 来自[另一个辅助头](../../../../DQ_high-level/modules/esra.py#L388)。这次没有开启选择监督，`ESRA / lambda` 全程为零，不宜拿这个值衡量上面的在线到达时间模型。
