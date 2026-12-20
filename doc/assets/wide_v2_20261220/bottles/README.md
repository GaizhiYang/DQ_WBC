# 高瓶与薯片筒回放复核

[主报告](../../../Level02_WideV2_对照与模块诊断_20261220.md)中使用两批独立场景。模型均为 Shapes26、种子 44、15k 权重，使用 Level02 传送带和 inputs_v2.npz。

- [approach.csv.gz](approach.csv.gz) 来自原报告中 Wide 和 Aligned 的 1,560 对场景，场景种子 32001。每个物体 60 次。按 case 和 env_id 读数。
- [masks.csv.gz](masks.csv.gz) 来自新增的 4 组 Wide 测试，每组 720 个相同初态，场景种子 41419。每件 180 次。四组依次是自由选择 full、排除近俯抓 exclude_top、只留近俯抓 top、只留侧抓 side。薯片筒没有近俯抓，前三组均保留 30 个候选，第四组剩 4 个。四组薯片筒依次成功 177、178、177、125 次。相同初态下 GPU 仿真仍有少量波动。
- check.py 核对权重步数、候选、各组初始状态、时间戳、计分回合物理异常和实际选择的编号。每个环境只统计首次结束的回合。成功率计入所有回合，闭爪指标只取确实发出近距闭爪命令的回合。full 中三瓶共 540 次，有 2 次没发出近距闭爪指令。

## 列的含义

- wrist_100、wrist_60、wrist_30 分别为末端第一次进入距物体中心 100、60、30 cm 时夹爪 Z 轴偏离世界竖直向下的角度。path 取 30 cm 到闭爪前这一段内，末端减去物体位置后的净位移方向与竖直向下的夹角。
- bank 为直立物体候选库中的角度。nominal、target、previous、hand 分别是预测候选、局部修正后目标、上一步命令和实际夹爪朝向，均转换到世界系。30cm、2steps、close 对应进入 30 cm、闭爪前两步、开始闭爪。
- 以首次近距闭爪控制步执行前为 0 ms。tilt 为物体长轴偏离直立的角度，axis 为夹爪 Z 轴与物体负 Z 轴的夹角，jaw 为两指闭合轴与物体横截面的夹角。radial_mm 是末端 TCP 到物体局部 Z 轴的垂距，z_cm 是 TCP 在物体系内的 Z 坐标。both 表示两个手指的净接触力都大于 0.15 N，opening_mm 为手指开口。角度与距离取中位数。
- figure.py 从四个物体的 collision.obj 读取三角面并按训练初姿摆放，在带面上方 100 mm 处切片，沿 180 个水平方向分别计算投影宽度。图中散点只使用 full 组，筛选条件为 45° < tilt_0ms ≤ 60°。夹爪中心到长轴的垂距包含深度偏差，不能直接拿来与单侧开口余量比较。

## 复现

从仓库根目录运行。已有压缩数据时，最后一行即可重画图。重新回放需要本地权重和 Isaac Gym。脚本会在临时目录保存原始轨迹。

~~~bash
conda activate dqwbc
d=doc/assets/wide_v2_20261220
scratch=$(mktemp -d)
bash "$d/bottles/replay.sh" "$scratch/four"
bash "$d/replay.sh" "$scratch/all" wide aligned
p=/home/hehui/miniconda3/envs/isaac/bin/python
"$p" "$d/bottles/check.py" "$scratch/four" "$scratch/all"
"$p" "$d/bottles/figure.py"
~~~
