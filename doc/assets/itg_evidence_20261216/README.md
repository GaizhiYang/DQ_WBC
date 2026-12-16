# ITG 证据与复核说明

2026-12-16，上海。配套[方法优化与实验决策](../../ITG_顶会潜力判断与方法优化方案_20261216.md)及[文献借鉴与创新边界](../../ITG_文献借鉴与创新边界_20261216.md)。建议先读前一份的 §0 和 §7，再根据要核实的问题查表。

工作树基于 `9b56c9846980faba9f63f7fe0226aeb71a159527`，包含原有未提交的资料和日志。原始任务、训练程序、资产、配置、已有训练日志与检查点都没有被这些实验改写。新方法通过单独的 Python 进程接入。计算环境见[版本表](software.txt)，本文的新增机器人实验全部在本地 Isaac Gym 仿真进行。没有运行真实硬件，也没有新增正式训练 seed。

## 快速复核

从仓库根目录使用已装好的 `dqwbc`。命令中的输出目录默认是新建的临时目录。只有 `simulate` 需要显卡和明确指定一个尚不存在的路径。

```bash
cd /home/hehui/DQ_WBC
conda activate dqwbc
export PYTHON_BIN="$(command -v python)"
ev=doc/assets/itg_evidence_20261216
bash "$ev/reproduce.sh" check
bash "$ev/reproduce.sh" offline
bash "$ev/reproduce.sh" all
python "$ev/verify_report.py"
```

| 子命令 | 依赖与实际工作 | 如何判断 |
|---|---|---|
| `check` | 只需 Python 标准库和 `sha256sum`。校验附件指纹，独立重数原始回合、稳持时限、折扣量、设计分组和部分结果 | 末尾显示 71,424 个新增回合、93,504 条归档记录。另查入口短跑的独立记录 |
| `offline` | 附件内的压缩轨迹、训练表、NumPy 和 SciPy。重算配对、物体与运动、评分回放、拟合、通道互换、随机干预、时机规则、物体干预、上下包络与未来运动分支 | 以 CSV 的列、行、键和值同原表比较。绝对容差 $2\times10^{-7}$，相对容差 $10^{-6}$，同时报告逐字节一致数 |
| `all` | 另需当前仓库、旧分析附件、训练日志、配置、检查点和对应 Python 包。检查源文件指纹，重读日志并解析启动参数，检查资产和 8 个新评分，重建图表 | 不执行 PPO 或 Isaac Gym。图形依赖 Noto Sans CJK，可设 `ITG_FONT`。重画结果写到新目录，CSV 和来源有自动比对 |
| `simulate <新路径>` | 逐个执行 13 个仿真进程，需 GPU、Isaac Gym 和本仓库对应权重 | 产生新的评测日志、非压缩表和回放数组。只复现新增冻结策略实验，不启动训练，不覆盖归档 |

[文档复核](verify_report.py)另外从附件表格读取数据，检查方法方案中的 674 个数值、三条原生启动命令，核对两份文档和附件的本地链接、行号、代码块和标题跳转。使用 `bash -n` 检查命令语法，不会运行文档中的训练命令。安装 Python Markdown 时还检查表格和插图是否被解析。外部链接只作引用，脚本不联网。

本次用以上环境复核，`offline` 的 44 张表、`all` 的 60 张表均与原件逐字节一致，另比对了全部 8 张新生成的 PNG。源文件和检查点共检查了 115 份指纹。

若仓库日志或配置后来改变，`all` 会指出指纹失配。用 `offline` 可复算当时的记录。文件指纹用于发现变化，没有外部可信时间戳。脚本依赖 Python 的断言，请勿启用 `-O`。重算 CSV 从归档输入读取，中间表也逐一对照归档，不能据此声称不同机器的仿真会逐行相同。

## 哪些数据进了统计

| 归档目录 | 训练设定或用途 | 总行数 |
|---|---|---:|
| [v1](raw/v1/) | I45 / C45，既有 25k 原生 Level03，每边 45×100 | 9,000 |
| [std](raw/std/) 与 [hard](raw/hard/) | I30 / B30，既有 compact 20k 原生及困难预设，每边每条件 30×34 | 4,080 |
| [legacy](raw/legacy/) | 旧非 compact，位置、位姿与 GFM，各 30×100 | 9,000 |
| [speed30 示例](raw/speed30_standard/) 与 [speed45 示例](raw/speed45_standard/) | 4 个冻结策略 × 7 种运动 × 1,440，评测 7311 与 7312 | 40,320 |
| [check45_fresh](raw/check45_fresh/)、[check45_hard](raw/check45_hard/)、[check45_early](raw/check45_early/) | I45，25k 原生、25k 困难、15k 原生，各 1,440，评测 9473 与 9474 | 4,320 |
| [check45_branch](raw/check45_branch/) | I45，20k 原生，评测 31871 与 31872。假想未来只改变 T 查询 | 1,440 |
| [transfer](raw/transfer/) | 同一 I30 宿主，6 种动作安排，评测 11621 与 11622 | 8,640 |
| [trial](raw/trial/) | 各自宿主，2 策略 × 6 波 × 720，I30 用 23171–23176，B30 用 24171–24176 | 8,640 |
| [fixture_standard](raw/fixture_standard/) 与 [fixture_still](raw/fixture_still/) | 2 策略 × 2 运动 × 4 件 × 168 槽位 × 3 波，评测 28361–28363 | 8,064 |

旧记录 22,080 条。本次运动、回放与通道互换 9 个进程共 38 个分组、54,720 条，两个开度随机试验进程有 8,640 条，两个物体干预进程有 8,064 条。相同场景、同一物体、同一训练权重会重复出现。**93,504 条归档记录包含重复测量，统计分析按设计分开进行。** 其他输入还包括旧版网格诊断、训练日志和 45 个冒烟评测回合，不计入这张表。

### 从原文数字找到数据

- 先查 [catalog.csv](catalog.csv) 确认轨迹来源和共同终点。[sources.csv](sources.csv) 与 [dependencies.csv](dependencies.csv) 记录文件指纹。[training.csv](training.csv)、[training_objects.csv](training_objects.csv)、[reach.csv](reach.csv) 由 [logs.py](logs.py) 从训练记录抽取。[windows.py](windows.py) 计算宏平均、对齐窗口和 AUC。
- [collect.py](collect.py) 里的 `NAMES` 给出四条主跑线的映射。45 件的原评测在各 run 的 `eval/level03_25000_s2026_20x100_20261215_buf10`，原说明见[12 月 15 日分析](../../ITG_45件物体_25k对照分析_20261215.md)。两份 compact 评测来自此前临时目录留下的 on/off，现已保存原 CSV、元数据和权重摘要。[旧非 compact 压缩包](../itg_hold_20261213/review.zip)只取各自的 `episodes.csv`。
- [study_protocol.csv](study_protocol.csv) 给出上述 38 个分组的相对路径、回合数、成功数、种子和哈希。可回查[进程摘要](run_receipts.csv)及[随机验证摘要](trial_receipts.csv)。同名 `.metadata.json.gz` 含配置、源记录及检查点摘要，旧 `legacy` 只有逐回合 CSV。按组内 `wave,env_id` 唯一，配对还核对 `slot,object`。`seconds` 用实际时钟，`steps` 用高层步数。
- [paired.py](paired.py) 用 `S` 成功、`L` 曾合格抬升后未成功、`C` 有开度标记却没合格抬升、`F` 其余失败四个互斥标签。参见[逐物体结果](per_object.csv)和[失败转移](transitions.csv)。`by6` 是在回合开始 6 s 内完成稳持的个数，`E8` 是论文方案里的 $R_8$。`G99` 只保留折扣后的成功事件。`closure_*` 是开度代理，`trigger_*` 仅代表动作发出前的干预条件，二者不可混用。
- [运动和选路分析](heterogeneity.py)使用[探索设计](diagnostic_design.txt)。[当时的运动与状态](probe.py)、[未来台面回放](forecast.py)和[误差分解](shadow_metrics.py)互相分离。`shadow_0.npz` 与 `shadow_1.npz` 是回放诊断数组，含第 4/5、8/9、12/13 步的恒速和回放查询等，不是完整物理快照。[拟合](calibrate.py)只用开发集得到[19 项系数](coefficients.csv)，[留出设计](heldout_design.txt)保存当时的脚本与系数指纹。[方向](direction.py)及[局部条件](regimes.py)核查幅度收缩、符号与斜率。旧网格来自[12 月 13 日审查](../itg_audit_20261213/)，由 [information.py](information.py) 读取。
- [包络计算](envelope.py)独立检查硬交点、受限灵敏度的上下界，以及[换路径和换评分的误差分解](envelope.csv)。[固定状态的分支试验](branch.py)另用 20k 权重，[试验说明](branch_design.txt)和[代码指纹](branch_pre.sha)在运行前保留。三条假想未来共享实际经历的转移，只在事后改变 T 查询。原始回放有额外的 `keep,half,stop,motion_record` 数组。后者列顺序是台面 xy、yaw、局部 vx 与 vy、偏航率、物体 xyz 与 xyzw 四元数。[分层重采样](branch_metrics.py)将同回合快照一起抽取，输出[九种评分](branch_scores.csv)、[脆弱性分组](branch_risk.csv)、[指定差值](branch_contrasts.csv)和事后补充的[二分支下界](branch_limits.csv)。
- [尾部样本与混合权重](tails.py)在原生和若干对照中拆分改进与退化，左图选择规则只看硬解的误差。混合测试只使用当前及过去 4 个高层步之前的特权速度命令，限定在有相应记录的端点。它是看过其他结果后的补充分析。
- [动作互换](transfer.py)与[分析](transfer_metrics.py)按[探索方案](transfer_design.txt)进行。另用[分块随机脚本](trial.py)与[分析](trial_metrics.py)检验一次性开度干预。试验前的[设计](trial_design.txt)和补充的[价值探索](value_design.txt)时点不同，见[相应指纹](trial_pre.sha)。[规则评估](trial_value.py)按[物体分组](families.csv)交叉拟合。主要终点使用整个随机分配样本，不能用规则评估替换。
- [几何筛查](clearance.py)核对了[网格与运动学来源](clearance_sources.csv)，提供[逐候选](table_clearance_poses.csv)、[逐物体](table_clearance_objects.csv)和[闭合扫描](closure_sweep.csv)结果。这里把候选当作要精确执行的 TCP，在两个开度端点筛查夹爪与台体的几何关系。完整无碰撞性、接触力和策略实际执行的姿态需另测。
- 物体干预采用[独立设计](fixture_design.txt)和[仿真脚本](fixture.py)，[运行前指纹](fixture_pre.sha)与[完成摘要](fixture_receipts.csv)一并保留。[统计脚本](fixture_metrics.py)复算物体内随机安排，核对逐槽位的原始、请求和回读质量、质心及惯量，输出[分组统计](fixture_totals.csv)、[质量对照](fixture_mass.csv)、[候选输入对照](fixture_frames.csv)。同一槽位的分配跨三波、两种策略和两种运动沿用。这里保持质心不变并同比例缩放惯量，处理改变了物体动力学。直接改候选只度量已训策略的敏感性。
- [文献检索附录](allinone.md)供追查题录、筛选范围和数据库异常。主文以出版页、机构页面和论文原文为准。

## 复跑新增仿真与新方法入口

```bash
# 需要 GPU。沿用上面设置的仓库目录、环境和 ev
runs="$(mktemp -d -t itg-rerun.XXXXXXXX)"
bash "$ev/reproduce.sh" simulate "$runs/new"
```

[复跑脚本](reproduce.sh)明确列出 4 组运动、3 组载体回放、1 组固定状态的分支试验、1 组通道互换、2 组开度随机化和 2 组物体干预进程的参数。训练 seed 为 44，评测种子按上表。 `ITG_MODES` 控制运动顺序，`ITG_FORECAST` 只控制额外记录。若新数据需要重做打包，先复制本附件到同一层级的新目录。仅在副本中给 `collect.py --extra`、`trial_metrics.py --pack`、`fixture_metrics.py --pack`、`protocol.py --capture` 提供新结果根目录，给 `transfer_metrics.py --pack` 提供其中的 `transfer` 子目录。这些选项会更新副本中的原始表或进程摘要，常规复核不需要。不要把新结果和旧的 `SHA256SUMS` 当成一套。

### 数值设置与取舍

- 原 45 件训练保存配置使用 `default_buffer_size_multiplier=100` 和 `max_gpu_contact_pairs=2097152`。此前 45 件 25k 评测记录说明仅把前者调为 10。本次新增仿真在 8 GB RTX 3060 Ti 上进行，多数进程用 720 个环境，4 件物体干预用 672 个环境。缓冲参数依次为 4 和 524288，修改仅存在于这些评测进程和独立短跑内。`--smoke` 用 90 个训练环境，重新加载用 45 个评测环境。
- 资源预试中 65536 接触对配置出现 PhysX 缓冲溢出并报 CUDA 错误，该进程弃用。另一次较大的缓冲尝试为了控制内存中止。动作互换首次启动的路径检查报错也在评测开始前修正。未使用这些尝试的任何分数。保留的 13 个进程均正常退出，日志核对了缓冲溢出、CUDA 错误、丢接触等信息。未见相关报错不能证明不同缓冲下物理结果完全一致。
- 部分评测日志提示普通评测 PPO 无法载入训练用的 `esra_schedule`，实际用确定性 actor，核对了归一化参数不变。没有恢复训练。GPU 接触、重置顺序、同时运行的其他环境和运动驱动可能令同种子轨迹分歧。通道试验按槽位配对，随机试验在同一批次内分配，所回答的问题不同。论文正式评测建议在目标服务器统一环境数与物理参数，复核运动带、初态和时钟。
- [配置解析](recipes.py)只生成拟议的训练命令和已存在标志，禁止用这些命令覆盖已有实验。[可选训练入口](variants.py)默认只检查参数。调用 `train` 才会显式训练。运行时替换奖励计算，原生 YAML 不包含全部改动，必须同时保留 `itg_variant.json`、对应的脚本和系数。

### 独立入口短跑

正式实验命令在[优化方案 §8](../../ITG_顶会潜力判断与方法优化方案_20261216.md)。如需只验证新方法入口、保存与加载，可执行下面的独立小规模检查。

```bash
# 需要 GPU。不会写到正式训练目录
(
  set -e
  export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
  lib="$(python -c 'import sys; print(sys.prefix+"/lib")')"
  torchlib="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"]+"/torch/lib")')"
  export LD_LIBRARY_PATH="$torchlib:$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export MALLOC_ARENA_MAX=2 CUDA_MODULE_LOADING=LAZY
  export ITG_ROOT="$(mktemp -d -t itg-test.XXXXXXXX)/smoke_runs"
  export ITG_MODES=standard
  unset ITG_FORECAST
  python "$ev/variants.py" train SOFT4 44 --smoke
  python "$ev/probe.py" --run_dir "$ITG_ROOT/smoke_SOFT4_s44" \
    --checkpoint 24 --seed 17253 --envs_per_object 1 --episodes_per_object 1 \
    --output_dir "$ITG_ROOT/../smoke_eval"
)
```

本机已完成同参数短跑，结果见[摘要及哈希](smoke_receipt.txt)，提取程序为 [smoke_receipt.py](smoke_receipt.py)。只保存入口核验摘要，未把一次短跑的临时权重当成候选模型交付。独立的[CPU 数值测试](test_variants.py)会复核 8 个评分、真实任务的奖励方法与合成 GAE 恒等式。文中报告的 SOFT4 改进都指指定回放参照上的误差，未经长程策略训练验证。
