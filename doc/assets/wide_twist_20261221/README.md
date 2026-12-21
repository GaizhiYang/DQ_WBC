# Wide V3 XDown 诊断复现

[修改方案与结论](../../Level02_Wide自适应位姿修正方案_20261221.md)

所有仿真用 Level02、Wide V3 XDown、训练种子 44、30k 检查点，回放种子 32500。每种物体 20 个环境，每个环境只统计首回合。操作仅发生在诊断进程，没有更改训练入口、IK 或原权重。原策略没有关节贴限惩罚。回放的 cost 是对每步末实测 J1–J6 重算的未折扣扣分量，使用 10° 起算、系数 0.1。它不等于贴限时长。

## 数据

- [八组汇总](replay.txt) 和 [逐回合配对](pairs.csv) 按环境编号比较。899 个场景在首回合内触发锁定。核对初态、锁定前控制、锁定步、实测状态、归一化观测、隐藏特征、动作样本、所选候选与目标。干预后的轨迹随状态闭环变化。每组总成功数包含全部 900 次。唯一未配对样本没有计入救回或损失。
- 0 为原策略。−15 和 15 分别给第一次锁定到首次进入 POST 前的每个原始转腕角加 −15° 或 +15°，保持当步两指开合方向，保持当步修正后的 TCP 中心。总旋转仍在 60° 范围内，剩余角度不足时截到可用角域。退距方向随接近轴改变。TCP 旋转也会移动指垫，所以这项干预不能解释成固定了实际接触点。
- median 用同物体其余场景锁定角的中位数替换本场景初始角，shuffle 换成该物体另一条轨迹的初始角。随后保留策略每步转角相对初始角的变化。hold 维持锁定当步的绕 Y 转角，仍允许改变夹持方向和位置。三个实验都沿用总旋转上限。脚本只用于同批输入诊断。
- direct 和 single 分别将五折留出预测的分角度模型、单输出模型的物体系接触目标直接交给原解码器。第一次锁定起，到首次进入 POST 前固定该局部目标，跟随物体和预测时刻更新。退距标量、闭爪、底盘与 POST 控制仍由 Wide 输出。这两组未微调 PPO。
- [接触样本](contacts.csv) 与 [提取记录](contact.txt) 中 usable 表示同一次抓取持续至成功，接触时刻有双指力，位置和角度均在 Wide 范围内。x/y/z 是候选系平移，单位 m。rx/ry/rz 是相对候选的旋转向量，单位 rad。turn_deg 用四元数分解得出。物理力只帮助定位时间，指尖合力可能含桌面接触。
- [三种偏置的分类](screen.txt) 和 [共享评分网络](rank.txt) 用抓稳作标签，先按场景留出，再按物体留出。各自的折外选择保存在 [heldout.csv](heldout.csv) 和 [ranked.csv](ranked.csv)。评分网络的五次初始化都在同一批数据上。几何特征来自锁定当步，使用候选库宽度和静止支撑面近似。扫碰计数和固定底盘三点 IK 仅作输入，实际可达性会随底盘和手臂运动变化。
- [接触目标预测结果](intent.txt) 和 [逐场景预测](predictions.csv) 的 original 行只看原策略合格的 572 个样本，all 行看有任一有效样本的 654 个场景。在多个成功接触中，以位置误差/60 mm 加旋转误差/60° 最小的同一条为参照。within 表示有一条有效接触同时满足 10 mm 和 15°。跨物体留出仅针对新预测头，原策略已训练这些物体。
- 预测头的 155 维输入在 [features.npz](features.npz)。包含原策略隐藏向量 128、确定性连续输出 10、候选旋转矩阵 9、实测六关节、预测时刻与原修正的绕 Y 角。[geometry.npz](geometry.npz) 是三种偏置的几何描述。它们都没有未来成功、接触或未来实测姿态。场景折用 slot 对 5 取余，物体折用物体名称排序后的编号对 5 取余。同一场景的所有动作分支始终在同一折。
- [立顿盒静态高度扫描](lipton_height.csv) 用环境 462 的锁定快照，沿开合轴每 1° 检查网格、桌面和三点逆解。指垫接触深度按该候选估为 25 mm。每行选用三点 IK 求解器返回的各可行解中最小关节余量最大的一项。此项不执行轨迹。

## 如何复算

在仓库根目录使用原环境。离线小网络可以只用本目录的文件复算。执行以下命令会在临时目录写入结果。

```bash
a=doc/assets/wide_twist_20261221
py=/home/hehui/miniconda3/envs/isaac/bin/python
export OUT=$(mktemp -d)
cp "$a"/{features.npz,geometry.npz,contacts.csv,pairs.csv} "$OUT/"
"$py" "$a/screen.py"
"$py" "$a/rank.py"
"$py" "$a/intent.py"
```

从头回放还需本地检查点和 Isaac Gym。以下顺序先生成训练样本，再做留出预测，最后实际执行预测结果。

```bash
conda activate dqwbc
a=doc/assets/wide_twist_20261221
py=/home/hehui/miniconda3/envs/isaac/bin/python
export OUT=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash "$a/replay.sh" 0 -15 15 median shuffle hold
"$py" "$a/report.py"
"$py" "$a/contact.py"
python "$a/geometry_features.py"
"$py" "$a/screen.py"
"$py" "$a/rank.py"
"$py" "$a/intent.py"
bash "$a/replay.sh" direct single
"$py" "$a/report.py"
python "$a/lipton_height.py" > "$OUT/lipton_height.csv"
```
