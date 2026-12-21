# 原始 ESRA 闭合方向复核

[分析和改进建议](../../Level02_原始ESRA为什么抓不好长盒_20261221.md)。本次复用原 ESRA 30k 回放，没有更新权重。上游数据见[受控摆角和随机回放](../shapes26_hard_20261219/README.md)及[闭爪快照](../shapes26_joint_20261219/README.md)。

在仓库根目录复算，使用已有的首次近距状态、碰撞凸包平面参数和轨迹快照，不需要 GPU。第二条脚本重新生成同目录里的图。

```bash
a=doc/assets/esra_shape_20261221
p=/home/hehui/miniconda3/envs/isaac/bin/python
export OUT=$(mktemp -d)
"$p" "$a/measure.py"
"$p" "$a/diagram.py"
```

如果按照上游说明重新生成了五批 traces.npz，且已具备原机对应的 VHACD 缓存，给 measure.py 追加原始回放父目录作为第一个参数即可重新提取 near.csv.gz 和 planes.npz。需在仓库根目录运行，物体凸包与原文件的哈希必须一致。控制组为 front、left、right、offset，另有 random 自然随机起点。

- [near.csv.gz](near.csv.gz) 是每回合首次进入 20 cm 的高层帧。near_short_deg 取实际夹爪 Y 轴与物体短边之间的三维夹角，两指互换等价。糖盒用模型局部 Z，立顿用局部 Y，小蓝盒不指定短边。near_no_force 表示到这一帧为止在已有低层采样中均未检测到任一手指的净力大于 1 N。测量可能包含桌面作用力，也可能漏掉短暂接触。
- [angles.csv](angles.csv) 保留控制组的 A 和 B 两种摆向，略去长轴正好平行或垂直于带速的情况。角度、距离、余弦和指间距取中位数。gap_mm 取自后续闭爪结束后两个高层步，有缺失时只统计可用数据。
- [checks.csv.gz](checks.csv.gz) 每个回合可有两行。lag=1 表示首次近距闭爪指令执行前，lag=3 是更早两个高层步。quiet 为截至该帧未检测到超过 1 N 的手指净力。截面只使用当帧相对位姿、指间距和 [planes.npz](planes.npz) 中的物体凸包。根据 Piper 手指几何，取夹爪系 X 为 −10、0、10 mm，Z 为 10、20、30、40 mm 的 12 条 Y 方向直线。与凸包各半空间求交，检查入口和出口是否都在指间以及相对面法向。fit30、45、60 改变法向容许角，fit_max 固定最大开口 100 mm、法向 45°。
- [fit.csv](fit.csv) 分组汇总，yes_ok/yes 和 no_ok/no 分别是通过与未通过几何检查的抓稳次数和样本量。near_candidate 仅取当帧末端距最近候选中心小于 3 cm。只对三个单凸包盒子进行了复算。
- [turn90.csv](turn90.csv) 在闭爪前同一帧给 TCP 右乘绕本地 Z 轴 90° 的旋转，并保持其余数据不变，复算 fit45。这是离线几何对照，未重新模拟运动。图中取 front 第 1089 号环境的一条中心截线，宽度取两个交点之差。右图指间距沿用左图。
