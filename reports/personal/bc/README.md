# Table XIII 行为克隆与附录 C 视觉监督核验

2026-12-11，北京时间。对应 [v2 正文 IV-I](https://arxiv.org/html/2607.11734v2#S4.SS9)、[附录 F](https://arxiv.org/html/2607.11734v2#A0.SS6)、[正文 IV-J](https://arxiv.org/html/2607.11734v2#S4.SS10) 和 [附录 C](https://arxiv.org/html/2607.11734v2#A0.SS3)。本次在 WSL 的 CPU 上完成离线核验，未接入机械臂。

**Table XIII 等待原始材料和设备。** 从公开数据核对了 74,841 行主从臂记录，复用 7,239 步实测遥测前向，得到 7,176 对八帧窗口。两种策略接口完成前向及梯度检查。未启动策略训练，无自训练成绩、实机成功率或对应的论文差值。附录 C 已完成公式与素材核验，缺少论文实验所用图像、标定和监督，未得到可比 IoU。两者均不标 G。

| 证据类型 | 实际执行 | 输出 |
|---|---|---|
| 作者代码直接运行 | 固定版 OMX `infer_actuator.py --force_only`，两个任务各取头 16 步，逐值核对 CPU 接口 | [前端与窗口核验](bc.json) |
| 公开资产复核 | 两版作者代码、GitHub 资产、作者网页与 HF 数据及模型清单，9 对视频和轨迹 | [材料](materials.json) · [代码逐文件](source_scan.tsv) · [视频](camera.tsv) |
| `paper_reconstruction` | 附录 F 历史、同帧目标、平方误差及式 31，附录 C 式 22–30 的可编程部分 | [90 份指令审计](commands.tsv) · [9 份时序统计](windows.tsv) |
| 仅工程准备 | 双策略张量、冻结、求导、训练循环接口、硬件结果读取约束及视觉公式单测 | [测试记录](tests.txt) · [实现](../../../personal/bc/) |

## 1　原文实验和试验条件

[Table XIII](https://arxiv.org/html/2607.11734v2#S4.T13) 的指标为实机任务成功率。下列数值均为论文参考值，变化用百分点计算。

| 测试任务 | 纯位置 | 加预测力 | 原文变化 | 本机结果 |
|---|---:|---:|---:|---|
| 400 g 举起并保持 | 85% | 95% | +10 | 未做实机 |
| 500 g 抓取、搬运、放置 | 80% | 92.5% | +12.5 | 未做实机 |

原文表注给出 40 次试验的平均结果。没有得到逐条试验记录、重复试验分配、配对次序、目标高度与保持时长、落点容差、超时和失败归类规则，无法反向补造事件。`trial_summary` 仅在后续证据确认每个任务、每种策略各 40 次的情况下适用，要求逐试验唯一编号、实机标志、相同判据哈希和已判定的布尔结果。它不从电流或力误差推断成功。

- **训练条件。** 前端预训练覆盖 100、200、300、400、500 g。两种 BC 策略使用同一批 100、200、300、500 g 遥操作示教，夹持接触点高度近似匹配。400 g 仅对 BC 示教留出，500 g 抓放已在示教条件内。不能据此声称载荷完全未见。
- **输入与目标。** 位置分支每步为 $[q_{1:4,t},a_t]$，力分支再拼入冻结前端输出的三维 $\hat f_t$。策略读取 $t-7$ 到 $t$ 共八帧，分别为 $8\times5=40$ 和 $8\times8=64$ 维。两者预测同一 $g_t^*\in\mathbb R^5$，即四个臂关节的目标和夹爪目标开口。单样本损失为 $\sum_{j=1}^{5}(\pi_\psi(O_t)_j-g^*_{t,j})^2$。力输入只用预测，未把质量或真值力送给策略。
- **网络和规模。** 两个 Transformer 都是四层、隐藏宽度 128、四头，训练 5,000 轮。文中未唯一给出原策略投影、时序编码、前馈宽度、激活、归一化、池化、输出头、掩码、开头不足八帧的处理方式、轨迹数、批量、优化器、学习率、种子、模型选择及动作限幅。正文 IV-H 的 60 Hz 是系统控制速率参照。公开执行器配置 `data_dt=0.017` 秒，不能据此确定 BC 的动作下发频率或保持规则。
- **实时条件与失败。** 每个时刻用截至当时的遥测及实时电流重新计算 $\hat f_t$，前端参数始终冻结。图 20 展示载荷，图 21 展示超过 1,200 mA 引发保护停机的示例，图 22 展示含异形 500 g 的抓放过程。该示例未给出完整成功判据，定性展示也不计入本机试验。

## 2　示教来源与指令核查

[项目主页](https://frank-zy-dou.github.io/projects/NeuralActuator/index.html)和 [MIT 页面](https://people.csail.mit.edu/frankzydou/projects/NeuralActuator/index.html)展示实机对照、视频和结果，代码指向 [Dynamics-Modeling](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator)。本次读取作者固定训练提交 `3926da3` 和检索时的主分支 `541a93a`。两版 NeuralActuator 子树分别含 694 和 775 个文件，485 个 CSV 的路径与 Git 对象完全一致。逐文件检索 87 和 117 个脚本、配置及说明，并复核实际加载、采集和渲染代码。公开新增后端的内容没有提供表 XIII 的训练入口。

[GitHub Release](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/tag/neuralactuator-weights-v1.0) 含 35 个文件，[HF 模型库](https://huggingface.co/frankzydou/NeuralActuator/tree/cd58d48d465450ffb734ed8ba22e48266ccdb2f2) 含 11 个 pkl。[HF NAD](https://huggingface.co/datasets/frankzydou/NAD/tree/88838bce278e381a830a71af83e27dfbb1dac414) 含 485 个 CSV、430 个视频和 8 个重新打包的 Parquet。未找到 BC 专用示教清单、策略权重、独立训练代码或视觉优化包。检索结论限于上述版本和公开链接。

**公开 CSV 的目标有来源。** [采集循环](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/teleop/omx/dxl_arm.py#L1398-L1422) 读取主臂、施加第五轴跟随偏置、保存 `self.goal_pos` 并给从臂发送目标。[记录线程](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/teleop/omx/dxl_arm.py#L1553-L1565) 分开保存反馈与命令。`read_demo` 强制要求 `goal_pos1..5` 和 `goal_aperture`，不会使用作者通用加载器在缺列时的[反馈回退](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/evaluate_actuator.py#L104-L142)。第五轴角只用于数据核验与执行器特征，策略目标第五维使用记录的 `goal_aperture`。

| 公开 OMX 载荷目录 | 文件数 | 说明 |
|---|---:|---|
| 空载 | 20 | 抓放与举持 |
| 100 g | 0 | 公开目录与 HF 路径均缺失，附录 A 表 16 列过两种 100 g 任务 |
| 200、300、400 g | 各 20 | 每个质量有两种动作 |
| 500 g | 10 | 仅抓放 |

没有改动划分。训练、验证、测试分别为 72、9、9 份，59,870、7,723、7,248 行。90 份文件均通过 Git 对象、时间递增与输入有限性检查，命令五维向量逐行精确等于当帧或下一帧五维反馈的次数均为 0。这只能排查直接拷贝，不能证明这些文件就是 BC 的专家集。[公开载荷配置](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/configs/weight_all.yaml) 同样缺 100 g，不能确认它与原始冻结前端一一对应。


### 两处会影响复现的细节

1. **开口坐标。** 记录的 `aperture` 范围为 −11.08381 至 23.59890，`goal_aperture` 为 −11.08973 至 23.63132，分别有 65,698 和 65,520 行为负。[训练源码](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L148-L152) 按单指坐标 mm 解释，式 20 给出物理双指总开口。另将 [固定版 get_width 默认分支](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/teleop/omx/dxl_arm.py#L1433-L1445) 按其第 422–424 行常数逐值向量化，用 `pos5` 和 `goal_pos5` 单独代入，与记录值的最小绝对差分别为 11.95662、12.01055。现有代码不能直接解释这些存档坐标。保留原列，不猜测变换、偏置或夹持高度。
2. **时序与因果。** [执行器特征](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/evaluate_actuator.py#L174-L208) 包含本行 `goal_pos`、`goal_aperture` 与跟踪误差。记录线程与下发线程并行。若直接用同一行 $g_t^*$ 产生 $\hat f_t$，再让 BC 预测 $g_t^*$，目标可能已进入力通道。必须确认实机前端读到的是哪个周期已经下发的命令、每个时刻如何与决策对齐。现阶段同帧读取仅核接口，没有将未来反馈或移位命令作为监督。

## 3　已完成的离线计算

### 作者前端与两种策略接口

沿用 [R1-D 归档](../../phase1/supplement_20261210/raw/paired.json) 的 `omx_weight_all_ema.pkl`，文件 SHA-256 为 `e77c3c0cd9df65038be0037719037a33e1715c37c5950a24bddb572f6db2c62b`。与当时 CLI 一致，无 `--use_ema`，作者 [load_model](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/evaluate_actuator.py#L47-L92) 读取文件内 `params`，文件名标注的 EMA 与字典内的 `ema_params` 需分开。权重、配置、CSV、直接前向和 MJX 数组的摘要见 [bc.json](bc.json) 和 [windows.tsv](windows.tsv)。

[作者 _build_force_only](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/infer_actuator.py#L297-L364) 在每步输入 36 维遥测，使用检查点均值和标准差、裁剪到 ±10，搭配历史八帧及当前一帧，即九帧，初始历史为零。BC 使用的是**包含当前帧在内的八帧**。每份 CSV 有 $N$ 行而原推理有 $N-1$ 个力向量，严格按归档实际长度构造 $t=7,\ldots,N-2$ 的窗口，不跨轨迹。九条共 7,176 个窗口，其中 $t\ge15$ 的 7,104 个窗口内，全部八个力预测均已经具备九帧遥测历史。这些是重叠窗口，不作独立试验计数。

独立抽取两条测试轨迹开头 17 行真实数据，各产生 16 步，在 CPU 比较作者 CLI 与程序接口。每步三个分量都逐值相同。与原始完整轨迹 GPU 归档头 16 步则存在下列差异。沿用第一次检查的容差 $10^{-5}\,\mathrm N+10^{-4}|f_\mathrm{GPU}|$。

| 测试前缀 | CPU CLI 对接口 | CPU 与存档 GPU 最大绝对差 N | 超容差分量 |
|---|---|---:|---:|
| 举持 400 g | 48/48 一致 | 0.000741959 | 5/48 |
| 抓放 500 g | 48/48 一致 | 0.000003828 | 0/48 |

仅能确认跨运行存在差异，未单独隔离平台、编译形状与数值后端。保留 GPU 原结果。比较时没有修改容差或前缀。

`TransformerProbe` 对两个任务各取 $t=15$ 和末个有力预测的时刻，共四组。两分支使用相同时间与指令，得到输入 `[4,8,5]` 和 `[4,8,8]`，输出均为 `[4,5]`。前向和梯度均有限，前端参数树与检查点哈希前后相同，未进行任何参数更新。单测另确认对前端输入的反向梯度被截断。

**探针设置仅供检查张量和计算图。** 论文未给出完整策略实现。探针在已知维度上调用作者 [TransformerEncoderLayer、LearnablePositionalEncoding](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/models/transformer.py#L137-L190)，从 `weight_all.yaml` 读取执行器的前馈宽度 384、注意力门控与均值池化。前向关闭 dropout，使用固定测试键 0 与五维线性输出检查形状。它没有给 BC 设定归一化、训练超参数或输出成绩。`train_pair` 要求另行提供原始示教来源、时间和坐标约定、模型、优化与采样配置，两个分支共享每批时刻和监督，仅对策略参数求导。当前没有满足条件的输入。协议文件及模型身份仍需人工核实，程序不能仅凭填写字段验证其作者来源。

### 式 31 的可计算部分

对已有轨迹上的门控后预测逐条计算 $R_f=T^{-1}\sum_t\|\hat f_t\|_2^2$，单位为 N²。用全部 $N-1$ 个预测，既不截取稳定段，也不裁掉零历史。原文同步电流回放与本项目公开测试轨迹的身份尚未建立对应。以下仅是同一公式对 NAD 记录的诊断。测得电流不代表策略更改动作后将产生的电流。$R_f$ 不进入训练损失，不用于判定任务成功。

| 公开测试轨迹 | 步数 | 八帧窗口 | 实测遥测前向 N² | MJX 滚动 N² |
|---|---:|---:|---:|---:|
| 400 g 举持 | 795 | 788 | 12.65667 | 11.23651 |
| 500 g 抓放 | 718 | 711 | 9.19857 | 8.76461 |

## 4　视觉监督

[附录 C](https://arxiv.org/html/2607.11734v2#A0.SS3) 采用一段真实视频的六个非连续、姿态差异明显的帧。图 14 和图 19 展示对齐及优化过程，图 19 只示例至第 239 步。下表均为[原文表 18](https://arxiv.org/html/2607.11734v2#A0.T18) 和 [表 19](https://arxiv.org/html/2607.11734v2#A0.T19) 的参考值。

| 求解条件 | 软 IoU 均值 | 标准差 | 本机状态 |
|---|---:|---:|---|
| 初始相机与机器人 | 0.2589 | 0.0441 | 待原始样本 |
| 固定相机，只优化机器人 | 0.2974 | 0.0754 | 待原始样本 |
| 相机与机器人联合优化 | 0.8515 | 0.0065 | 待原始样本，论文 A6000 上 1,845 步耗时 180.23 秒 |

`visual.py` 实现下列可验证部分，正运动学和可微栅格器由原始实现接入。未合成实验用掩码，未运行新训练。

- 式 22–25。$\xi$ 为外参李代数，内部采用平移、转动顺序。$T_{cb}=\exp(\widehat\xi)$ 把基座坐标变换到相机坐标。使用仿真关节位置和可选修正 $\Delta q_i$，计算各连杆位姿、栅格化软轮廓，再逐像素饱和相加。
- 式 26–29。逐帧先累加像素误差平方，之后在六帧上平均。可选位置修正的平方正则以 $\lambda_q$ 加权，再以 $\lambda_\mathrm{visual}$ 将视觉项合入原轨迹损失。没有创建替代项或猜测权重。
- 式 30。每帧分别计算软交并比 $\sum M\hat M/\sum(M+\hat M-M\hat M)$，再对帧取均值。作者联合优化相机、执行器与可选状态修正，不能由软 IoU 推断执行器精度提升。

[HF 视频说明](https://huggingface.co/datasets/frankzydou/NAD#videos) 说明视频与遥测无逐帧同步。复核 9 对既有视频，逐对通过 CSV 原始 Git 对象、视频 LFS SHA-256 和首尾帧解码。24 fps 下视频帧数除以帧率，减去 CSV 末首时间差，范围为 −1.165 到 +8.756 秒，400 g 举持为 +2.564 秒，500 g 抓放为 +8.756 秒。这个时长差不能用作帧偏移。作者 [render_rollout.py](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/render_rollout.py#L264-L277) 对 NPZ 调用 MuJoCo Renderer 做展示，没有提供原视觉梯度计算。

**待补材料。** 需要原序列标识、六图编号和对应的控制步与同步电流、SAM3 二值掩码、映回原分辨率的 VGGT 内参、三点深度和机器人关键点或初始外参、相机和网格约定、原执行器快照、状态修正开关、两个正权重、可微栅格化配置、优化器和保留最低损失解的日志。收到后先用 `check_observations` 核对映射，再按三项设置运行，分别报告每帧软 IoU 和耗时。


## 5　复查方法

2026-12-11 18:50–19:00（北京时间），在个人分支根目录使用已有 Python 3.10、JAX 0.6.2、Flax 0.10.7、NumPy 2.2.6 及 OpenCV 5.1.0。起初用户目录下的旧 NumPy 抢先导入，按仓库原启动器隔离用户包后恢复。`JAX_PLATFORMS=cpu` 强制 CPU，隐藏 CUDA 设备，跳过无设备时不适用的 CUDA 插件版本查询。没有安装包或更改原环境。扫描 Git 对象时使用 `--no-filters` 保留 CSV 原始换行。

下面将计算结果写到新建复查目录，保留本次提交的结果。依赖之前的 R1、R1-D、元数据和作者文件。材料检查默认只读缓存，异机缺少本次新增的网页与代码缓存时才在 `personal.bc.assets` 命令末尾加 `--fetch`，仅补充公开文本。原始归档与源代码另按仓库 R0 和 R1 文档准备。

```bash
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
runs="$(realpath ../NA-runs)"
py="$runs/.na-py310/bin/python"
r1="$runs/NA-R1-fs5CvLBA"
direct="$runs/measured-21-20261210-2203"
cache="$runs/personal-20261211/bc"
mkdir -p "$cache"
export TMPDIR="$cache"
out="$(mktemp -d "$cache/recheck.XXXXXXXX")"
taskset -c 0-2 "$py" -B -m personal.bc.audit "$r1" "$direct" "$out"
taskset -c 0-2 "$py" -B -m personal.bc.assets "$r1" "$runs/records" "$cache" "$out"
taskset -c 0-2 "$py" -B -m unittest -v personal.bc.test_reconstruction
```

本次将 `out` 设为 `reports/personal/bc`。在 `audit.py` 内部，独立子进程对两份只保留表头和前 17 条真实记录的临时 CSV 调用如下命令，临时数据与数组仅用于同机交叉核对。

```bash
"$py" -B infer_actuator.py --robot omx --checkpoint checkpoints/omx_weight_all_ema.pkl \
  --config configs/weight_all.yaml --csv "$prefix" --force_only --out "$result"
```

[计算日志](audit.txt)、[材料日志](assets.txt)、[10 项测试记录](tests.txt) 和 [测试源码](../../../personal/bc/test_reconstruction.py) 可单独检查。单测固定小数组只验证公式、拒绝缺项与梯度路径，无模拟实验成绩。下一步先取得并验证专家示教与作者协议，再对两个分支用同一原数据运行 5,000 轮。真实硬件试验和成功率核验属于第二阶段。

[独立 Parquet 逐列核对](../materials/packing.json)已覆盖全部 485 条路径，确认重打包版本也未提供额外的 100 g 示教。
