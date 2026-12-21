# Level02 腕部余量和俯抓回放

只读加载 Wide V3 XDown 30k 权重。沿用保存的任务参数，设置种子 32500，每个物体 20 个环境各跑首回合。比较前逐项核对初始物体、带高、带速、底盘及关节状态。所有干预只在回放进程生效。

- `base` 原策略。
- `cap` 将每次 IK 算出的 J5、J6 目标限制在各自上下限内 8°，再走原有 1 rad/s 的关节目标变化率限制。
- `postcap` 只在 Wide 的 POST 模式启用同一限制。POST 从近距发出闭爪指令后的下一步开始，松爪后可退出。
- `hold` 把 POST 旋转增量置零，保留此前臂座系指令姿态。移动底盘仍会改变世界姿态。
- `tilt` 仅在 POST 之前，将修正后目标接近轴绕最短方向转到离竖直向下至少 35°，随后按原速率发旋转指令。位置和退距指令照旧。表里的俯抓按闭爪指令执行前实测 TCP 判定。诊断文件中的 `goal` 是此次干预之前的网络输出，POST 阶段不统计候选姿态。
- `caplocal` 在 `cap` 上增加 15° 相对偏转限制，保留绕接近轴的旋转。
- `capnorot` 在 `cap` 上只关闭近距闭爪前的旋转修正。和 `caplocal` 一样，仍然按修正后的接近轴计算退距。
- `capmean` 在 `cap` 上保留候选选择和预测时刻，使用该时刻 30 个候选的局部旋转输出的算术平均值，随后执行原有的 60° 压缩和解码。平均作用在压缩前的三维旋转向量上。只替换闭爪前的旋转部分。
- `capchoices` 重复 `cap`，额外固定当前观测和预测时刻，逐一替换送进修正头的候选编号，包括已锁定时不允许重新选择的候选。只执行原动作。检查初态、逐回合结果和原编号的角度是否一致。数据见 `choices.csv`，不重复计入八组回放。

每 5 ms 读取六轴实测角度。任一关节距任一侧限位小于 5° 就累计一次。每个高层步结束的额外刷新会重复读取一次末帧，用下一步开始时的实测角度扣除；终止步保留最多 5 ms 的上下界，逐回合见 `near_ms_lo/hi`。判断累计是否达到 1 秒时，同时报告上下界。IK 精确解指在当前指令下至少一个解析分支满足关节范围。无精确解时仍调用原有近似求解。

[汇总](summary.txt) · [逐物体](by_object.csv) · [逐回合](episodes_all.csv.gz) · [原策略闭爪前角度](angles.csv) · [候选替换](choices.csv) · [时序变化](transitions.csv) · [V4 静态摆位可选方向](availability.csv)

用 `object,slot` 匹配同一场景，`offset` 以高层步计，0 为首次近距闭爪指令，−5 和 −10 分别提前约 0.76 秒和 1.5 秒。`transitions.csv` 的角度列后缀是提前的步数，`nominal`、`goal`、`cmd` 和 `tcp` 依次为候选、修正后的目标、当前动作下发前已有的指令和实测角度。`same_id` 表示最后 5 步至闭爪时一直锁定相同编号。

## 复现

在仓库根目录运行，需要本地检查点、Isaac Gym 和 GPU。V4 可选方向统计可独立用 CPU 运行。

```bash
conda activate dqwbc
r=doc/assets/wrist_20261221
export OUT=$(mktemp -d)
py=/home/hehui/miniconda3/envs/isaac/bin/python
tags=(base cap hold tilt postcap caplocal capnorot capmean)
bash "$r/replay.sh" "${tags[@]}" capchoices
"$py" "$r/report.py" "${tags[@]}"
"$py" "$r/timing.py"
"$py" "$r/choice_check.py"
OMP_NUM_THREADS=1 python "$r/availability.py"
```

回放明细和角度统计输出到 `$OUT`。最后一条命令更新同目录下的 `availability.csv`，沿用定稿后种子 2026 的 11,520 个随机摆位和三点 5° 余量检查。该项只检查静态可达性。
