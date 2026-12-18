# 合爪与举升数据口径

主目录为 30k 自然带速评估，种子 31001。check25 为 25k 自然带速评估，种子 31002。slow 和 fast 是 30k 的固定带速对照，种子 31003。G 代表 GFM，I 代表 ITG 权重 2。所有配对按各组内的环境编号进行，脚本核对初始底盘、末端、物体、关节、候选位置、带速和高层控制时钟。

- [events.csv](events.csv) 按全部指定起点计数，Gonly 和 Ionly 分别表示仅一侧达到该事件。各事件独立统计，不要求按先后顺序发生。
- [paired.csv](paired.csv) 仅比较双方都能测到该指标的起点。G_med 与 I_med 是两边各自的中位数，median_pair 为逐对取 I 减 G 后的中位数。I_less 表示 I 的数值更小，G_less 同理。若有相同值，两列之和会小于 n。
- [episodes.csv](episodes.csv) 为主评估逐回合记录。[failures.csv](failures.csv) 中 close_no_lift 表示有近距合爪代理且从未达到正式举起条件的失败回合，wide 只在成功回合计数。训练难度组基于[训练尾窗](../logs/objects.csv)的 W2 各类训练成功率，30k 和 25k 分别用截止 30,000 和 24,240 的窗口。lt04 为绝对带速低于 0.40 m/s，ge04 为其余，plus 和 minus 指世界 Y 方向。
- [solver_audit.csv](solver_audit.csv) 对照控制台 PhysX 警告及正式回合结束步数。warning_step 是日志中的全局计数器减模型步数，物理子步中的计数器在高层步结束才递增。after_end 仅在计数器严格超过结束步数时为真。二者相等时可能已进入下一个高层步，正式结局以评估器逐回合输出为准。exclude_solver 排除任一策略被判求解失败的整对，exclude_warned_id 进一步排除控制台曾警告的整对，包括回合已结束的情况。

## 时间与位置

每 20 ms 取一次末端和物体位置及两个夹指净接触力。force_1 表示夹爪距物心小于 15 cm 且至少一个夹指的净力模长超过 1 N，force_2 要求两指同时满足。force_2_120ms 要求连续 6 个采样点。净力可能来自桌面或传送带。force_minus40 取首次 force_1 前 40 ms，另有提前 120 和 240 ms。rise5 指末端在物心 20 cm 内且物体比复位高至少 5 cm。

close_time 是首个满足评估器近距合爪条件的高层步结束时间。该步结束时末端离物心小于 20 cm，开度指令从非负跨到负值。pre 是执行该指令前的高层状态，prev 再早一个高层步，post 为执行后的状态。实际门限是半开，不能据此断言夹指已接触。

cand_cm 将同一时刻的末端转入物体坐标系，取到 30 个候选位置的三维最短距离。cand_abs_y_cm 先选三维最近点，再计算世界 Y 方向的绝对偏差。候选可逐帧切换，未判断朝向。lag_cm 按带速符号乘目标 Y 减末端 Y，正值为落后，负值为超前。无 cand 前缀的目标是物体中心。vxy 是过去 120 ms 内末端相对物心平均水平速度的模，单位 m/s。

## 稳抓质量

lift 和 held 由评估器判定。对成功回合取最后连续 10 个高层采样点，把物体位姿转换到当时的夹爪坐标系，相对第一个采样点求最大平移 slip_mm 和最大旋转 rotation_deg。可用 slip20_angle20 统计同时符合官方稳抓、平移至多 20 mm、旋转至多 20° 的数量。bilateral8 在成功回合中要求至少 8 个高层采样点两指同时超过 1 N。上述补充门限用于检查结论稳健性。

## 复算

需要上一级评估脚本产生的原始波形目录，设为环境变量 OUT。在仓库根目录运行下面的命令。需要 NumPy 和 SciPy。

```bash
N=doc/assets/level02_w2_20261218/near
python "$N/near.py" "$OUT"
python "$N/near.py" "$OUT" "$N/check25" 25000
python "$N/near.py" "$OUT" "$N/slow" 30000 slow
python "$N/near.py" "$OUT" "$N/fast" 30000 fast
python "$N/speed.py" "$OUT"
```

speed_crossover.csv 只保留两组策略在两种带速下都测得该指标的同一起点。对成功、举起等事件全部保留。interaction 为快带的 I 减 G 再减慢带的 I 减 G，按起点求平均；二元事件乘 100 得百分点。lo 与 hi 是按 45 种物体有放回重采样 10,000 次的 2.5% 和 97.5% 分位数，保留同一物体内全部配对。时间和位置用原始单位。控制带速时复位物体会额外沿带前进约 1 mm，脚本核验其余起始差异。
