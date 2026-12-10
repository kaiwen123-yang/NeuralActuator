# NeuralActuator 从原论文到 PiPER H 实机

> 历史技术资料。当前范围以[五阶段原始复现路线](reports/dev2/reproduction/route.md)和[执行状态](CODEX_START.md)为准。本文早期涉及的其他研究方向、重划分和时序修正均暂停。实机内容不构成运行授权。

**研究与复现实验手册 · 2026-12-10**  
[WSL2 快速启动与验收](WSL.md) · [Codex 指令](CODEX_START.md)

实验顺序为 WSL2 原平台离线复算及重训、PiPER H 连接 PC、同一台 PiPER H 连接 Jetson Orin NX 16GB。默认装配为官方平行夹爪、Orbbec DaBai DC1 腕相机及支架，台面固定安装。未确认本机固件与夹爪具体版本。

## 1. 技术决策

建议立项。首个实机试验要回答的问题很具体。对一条从未用于训练的抓放轨迹，系统能否在物体离桌后判断它是否仍在爪中，并在静止悬空时估计竖直载荷？下一步验证非竖直作用力，再验证行为克隆（BC）在相同任务下是否减少大电流和失败。最后把完全相同的推理链放到 NX 上。

原始复现必须以论文平台、原始数据、原始代码、原始划分和对应权重为准。单臂 PiPER H 可以迁移方法。若坚持连采集装置与原机结果一并复刻，还需要同构的 OpenManipulator-X（OMX）主从双臂、相应舵机、夹具、测力参考、示教和原控制程序。仅使用已发布数据复算不需购置原臂。作者的六轴测力设备标为实验室内部设备，无法保证完全同型号。

| 预期结果 | 现有资源能否支持 | 证据边界 |
|---|---|---|
| 复算作者在 OMX、SO-101、Franka 上的公开基准 | 可以启动 | 固定版本后用各自模型与数据，不能保证等于原表 |
| 从零训练、按作者多阶段流程微调 | 可以启动 | 部分依赖只给最低版本，需留环境和早停记录 |
| 逐项原样重现原论文全部补充实验、原机行为克隆 | 现有开源材料不足 | 缺项详见第 4 节，真实原机也未接入 |
| PiPER H 空载动力学、竖直载荷、抓空观察 | 具备条件 | 先查电流正负、时间、命令、工具质量，再采本体数据 |
| PiPER H 有量纲三维力与接触方向 | 有条件 | 训练和独立评估均须可信的多方向参考 |
| PiPER H 防过流 | 可验证策略收益 | 原保护始终独立，安全性不能由预测网络保证 |
| NX 独立运行 | 可行性高，时延待测 | 先离线逐帧比对，再旁路，再独立接管，运行时无需 MJX |

**本次实做**　核对 RSS 获奖页面、arXiv v2 全文及附录、上游 Git 两个版本、权重校验值、松灵 H 版手册及其协议表、官方 SDK、模型和 ROS 2 文档。检查 485 个 CSV 的 Git 对象记录，逐字节核验 23 个文件，运行标签覆盖统计，另以合成数据测试解码和指标。本文没有把作者数据当作本地模型输出。未进行 GPU 评估、训练、真实 CAN 采样、抓取或 NX 测速。

## 2. 论文真正实现了什么

论文为 Zhiyang Dou 等人的 [NeuralActuator: Neural Actuation Modeling for Robot Dynamics and External Force Perception](https://arxiv.org/html/2607.11734v2)，获 [RSS 2026 Outstanding Systems Paper in Memory of Seth Teller Award](https://roboticsconference.org/2026/program/awards/)。采用 7 月 17 日 v2 的方法、表号和附录，会议版另见文末。项目主体为 MIT，作者单位还包括 Amazon Robotics。

### 2.1 从电流反演转向多任务学习

经典估计先按关节拟合电流和力矩，再求运动方程残差，最后以末端平动雅可比矩阵的转置求解三维外力。以环境作用于机器人为正，忽略参考点处残余力矩时，

$$
M(q)\ddot q+C(q,\dot q)\dot q+g(q)=\tau_{act}+J_v(q)^T F_{ext}.
$$

电流系数、减速器摩擦、迟滞与重力估计都会进入残差。若某个姿态下雅可比条件差，这些误差会被放大。论文在 OMX 上做无约束线性回归，四个臂关节中两个斜率为负。这是固定映射在相应数据上的失配证据，不能推断电机物理常数为负，也不预言 H 版一定有同一现象。

OMX 每帧为 36 维。按 evaluate_actuator.py 的 build_features，顺序为 5 个电机位置目标、4 个臂角、单指滑块位置、5 路电流、5 路速度、5 路电压、5 路温度、目标滑块位置、4 个臂关节误差、1 个滑块误差。输入有已发命令。只记录电流或只保存 ROS 关节位置都不足。PWM 虽然有记录，原模型未使用。

当前帧和过去 8 帧组成 9 个时间步。4 层 Transformer 编码器、192 隐藏维、4 头、384 前馈维，使用门控注意力、归一化和时间均值池化。输出分别是仿真广义驱动量、三维原始力、接触概率和工况分数。接触概率与原始力相乘得到最终力。注意力内部的门和外力输出的门是两个不同结构。论文用 0.01 N 区分标签中的零与非零，只为生成训练目标。

- **动力学分支**　用预测广义驱动量推进 MJX，比较未来实测关节位置、指爪滑块与仿真轨迹，跨多个时间步反传。主方案直接预测驱动量、采用隐式耦合。真实关节力矩标签可以缺席，预测值也可能吸收外力和模型偏差。不要把它直接发给电机，或再把同一个外力的雅可比转置项叠加到隐式模型。
- **外力分支**　已知质量提供名义竖直力，夹具六维力传感器提供三维参考，统一到基座坐标系。重力竖直向下且仅靠爪支撑时，静止参考为负质量乘重力加速度。加速、制动、物体碰桌、滑动时，该值不足以标注瞬时合力。输出也不含三个力矩分量。双指对称挤压可以有很大夹紧力而净合力很小。
- **工况分支**　原实验仅监督 OMX 第 3 轴受限与正常，受限来自额外机械阻力。不能把其他轴输出当作健康概率，更不能直接拿来判断 Piper J2 即将过流。
- **策略分支**　冻结力觉前端，另训行为克隆预测位置目标。论文主策略不含视觉、语言或强化学习。附录的视觉轮廓实验单独估计相机外参和模型，IoU 0.8515 只评价轮廓。

主配置用 Smooth L1 或 Huber 监督连续量，二元交叉熵监督接触和工况。OMX 载荷主配置权重为位置 100、其中夹爪相对权重 0.02，外力 30，接触 1，工况 0。非零力样本权重 5，六方向传感器配置为 3。最后一阶段载荷微调启用有效分量掩码，工况实验启用工况损失。不同任务有专用检查点；架构具有四个输出并不保证单个权重的四项都被训练过。

### 2.2 必须分开的两种推理

| 模式 | 每一步实际使用的信息 | 可以得出的结论 |
|---|---|---|
| MJX 滚动 | 起始状态，仿真更新的姿态和速度，记录中的指令、电流、温压等 | 已知历史遥测条件下的动力学轨迹与外力表现 |
| 实测状态前向推理 | 每步已获得的真实位置、速度、已发命令、电流等，保持历史 | 在线虚拟力传感器可用性。官方 --force_only 提供 CSV 回放，仍需接现场驱动 |

模型不会预测一个尚未执行的候选动作将产生的未来电流。现有实现可以做在线观测，不能凭空为 MPC 的多条候选轨迹提供未来真实电流。发布的可微仿真以刚体传播为主，关闭碰撞检测与接触求解，不能直接解释为已经模拟了物体抓取接触。新动作预测和物体交互仿真应另立实验。

### 2.3 原文数字如何读

| 实验 | arXiv v2 结果 | 比较时的限制 |
|---|---|---|
| 表 IV，六向接触 | 100 步有接触的任务 0.36–0.39 N，500 步 0.38–0.57 N | 任务内仍可能有空闲帧。合并 6 条无接触对照的 100 步均值为 0.19 N |
| 表 V，已知载荷 | 100、300、600 步均值 0.12、0.08、0.11 N | 分量绝对误差对 XYZ、时间和任务平均，不代表持物段 Fz 或向量模长 |
| 表 VI，测力计 | 三个窗口 0.08、0.09、0.10 N | 沿已知轴的标量测力，其余分量设为零 |
| 表 VII，经典方法 | 100 步线性逆动力学 1.41 N、加摩擦 1.23 N、广义动量观测器 0.66 N | 论文适配实现，经典方法误报 33%–59%，不能外推到所有观测器或 H 版 |
| 表 VIII，同平台校准 | 12 条新轨迹、7810 帧、70 轮、356 秒 | 已有同平台模型，不能用来估计跨硬件所需样本和训练时间 |
| 表 IX，Franka | 100、500 步均值 0.34、0.28 N | 使用未来第 5 帧实测关节角乘 1.03 构造命令代理，限离线 |
| 表 X，SO-101 | 500 步 0.47–0.73 N | 五臂轴加夹爪，使用有符号负载寄存器，原文六个任务 |
| 表 XI，受限工况 | 准确率 91%，召回率 96.2%，AUC 0.95 | 四条保留轨迹。仅 J3，手工基线使用 64 步窗口 |
| 表 XII，计算 | 144 万参数，FP32 约 5.50 MiB，JIT 前向均值 0.25 ms，P95 0.31 ms | 默认工作站 RTX 5080，非 CAN 到动作总时延，非 NX 实测 |
| 表 XIII，实机 BC | 每策略每任务 40 次。举持 34→38 次，抓放 32→37 次 | 400 g 在前端学习范围内，500 g 也在 BC 示教中，不能证明未见重量外推 |
| 表 XIV、XV，消融 | OMX 空载直接预测平均 0.30°，残差 0.49°。500 步 Transformer 力误差 0.23 N，MLP 0.47、GRU 0.49、LSTM 0.41 N | 部分关节 GRU 更优，模型结构价值要在 Piper 重测 |

假定各组 40 次独立，仅作样本量敏感性检查，两侧 Fisher 精确检验分别约为 0.263 和 0.193。论文未给逐次配对结果，不能据此替代原实验的配对分析，也不能断言策略无效。对 Piper 应同时看连续的电流和轨迹指标，并保留每次失败原因。

## 3. 公开数据与代码审计

### 3.1 两个固定版本

- R1、R2 使用 [7 月 16 日提交 3926da3](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator)。时间接近 arXiv v2，未找到证明该提交就是所有原表生成环境的证据。
- 发布说明和后端参考用 [11 月 17 日提交 541a93a](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator)。比较前一版本 scripts、configs、robot 开头的模型目录、models、data、顶层 Python 文件及 requirements.txt 共 643 项，除 render_rollout.py 外 642 项 Git 对象一致。这个比较没有涵盖后来新增的所有目录。
- [原作者权重](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/tag/neuralactuator-weights-v1.0)单独下载。仓库内 weights.sha256 给出 11 个主要文件的校验值，不包含大体积权重。仅对来源可信、校验通过的文件反序列化。官方 GitHub 数据目录已包含 CSV，复算不依赖视频。
- 官方按实验复用说明统计，OMX 350 次任务分配对应 330 条不同轨迹，SO-101 为 100 条，另有 Franka 35 个文件。文件数、字节级去重数、物理采集次数是三个不同概念。OMX 和 SO-101 的常规划分为同一命令的 8 次训练、1 次验证、1 次测试，主要检验重复执行。

### 3.2 载荷窗口复核

采用 [weight_all.yaml](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/configs/weight_all.yaml) 指定的测试 CSV，按 [evaluate_actuator.py 第 683–691 行](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/evaluate_actuator.py#L683-L691) 从开头取窗口。下表在载入前统计 force_z 既非 -999 也非 0 的行。第一帧从 1 开始，不计表头。两条纯空载对照另存。

| 任务 | 首个带载标签（帧） | 时间（秒） | 前 100 帧 | 前 300 帧 | 前 600 帧 |
|---|---:|---:|---:|---:|---:|
| 举持 200 g | 1 | 0 | 100 | 300 | 600 |
| 举持 300 g | 1 | 0 | 100 | 300 | 600 |
| 举持 400 g | 1 | 0 | 100 | 300 | 600 |
| 抓放 200 g | 281 | 4.801 | 0 | 20 | 292 |
| 抓放 300 g | 254 | 4.317 | 0 | 47 | 347 |
| 抓放 400 g | 275 | 4.700 | 0 | 26 | 326 |
| 抓放 500 g | 307 | 5.257 | 0 | 0 | 262 |
| 总带载帧 / 总帧 | | | 300/700 | 993/2100 | 3027/4200 |

以上为当前公开文件配当前脚本的标签覆盖，不能倒推原论文生成时的截取起点或模型输出。原标签也不能代替独立验证的真实接触时刻。三轴分量均值还会稀释竖直误差。例如横向完全准确、竖直差 0.6 N，三轴平均只有 0.2 N。因此另报仅有持物标签时的 Fz、动作起止段、整段误报、真实静止段及动态段。作者发布版 EMA 在带载任务全程的三轴指标为每任务 0.005–0.231 N，单独 Fz 为 0.014–0.692 N，均值 0.310 N。该数也包含抓放中的无载段。

### 3.3 数据泄漏和混杂因素

1. 在 485 个 CSV 路径中按 Git blob 得到 474 个不同内容对象。跨目录名 train、validation、test 的精确重复有一组。Franka 的 [train/200_007.csv](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/data/franka/lift_hold/train/200_007.csv) 与 [test/200_006.csv](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/data/franka/lift_hold/test/200_006.csv) 各 1,020,944 字节，Git SHA-1 均为 699814736e609192b00311f6b319292ad35b5e3e。三阶段 Franka 配置均包含两者。原样线保留并标记，在独立对照中重新按内容分组、隔离验证与测试后重训。仅剔除一条测试结果无法消除按测试选权重的影响。此发现限于核查的公开快照。
2. 在 6 对方向测试轨迹中，每对五路目标位置几乎逐帧一致。接触组电机 1 全程平均温度均比对应空载组高，差 0.81–3.09 ℃。这是采集批次差异的线索，没有证明模型依赖温度。Piper 数据应交错采集正负样本，留出日期、冷暖机和姿态，并做去温度与去电流消融。
3. 上游 [训练脚本第 2148 行起](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/train_actuator_diffsim.py#L2148-L2361) 使用测试结果选择部分权重及早停。README 声明发布版主要采用 best_test，工况采用 best_train。复算原样保留，并列一条只看验证集的独立实验，后者应从最早训练阶段移除测试依赖。不可只在末轮改用 best_val。
4. 附录 B 指出，训练以 t 时刻输入监督 t+1 的力与门控，离线评估按 t 时刻的力计算。复现保留原时序，另报 t 与 t+1 的敏感性。不能在测试集挑选最有利的对齐偏移。
5. 发布载荷目录中没有找到论文所述 OMX 100 g BC 示教。真实受力与缺失标签应区分，原脚本某些阶段会把 -999 转成 0，最后载荷微调会掩码部分无效通道。Piper 数据应显式保存每轴有效掩码、接触有效性和标签来源。

## 4. 第一阶段 · 原始平台

### 4.1 逐项复现清单

| 表号或章节 | 先做什么 | 还需要什么 |
|---|---|---|
| I、附录 A | 统计各任务路径、时长、帧数、采集复用和划分 | 按轨迹身份复查，不用目录数替代真实轨迹数 |
| II | 固定训练批次和模型，按 64/128/256/320/500 步测梯度范数与夹角 | 需补测量代码、基准批次和检查点信息 |
| III | 两组空载脚本，8 条无夹爪运动及 2 条有夹爪运动，100/300/600 步 | 关节按度，滑块按单指毫米 |
| IV | force_sensor 权重，6 个接触方向及 6 个无接触对照，100/300/500 步 | 接触组和对照组分开报 |
| V | weight_all 评估 9 个任务，7 个载荷任务匹配论文，100/300/600 步 | 另报 9 任务全程和持物时段 |
| VI | 正向、上方各 3 个高度的测力计试验 | 看到读表程序，未找到完整对应轨迹和独立评估配方 |
| VII | 以原载荷任务复核 3 个经典基线 | 需按论文重建，含电流标定、滤波、雅可比和误报定义 |
| VIII | 12 条新轨迹的同平台校准 | 需同样新轨迹、初始权重及适配流程，不能拿 Piper 数据冒充 |
| IX、X | Franka 离线和 SO-101 六任务 | 独立披露未来条件和重复数据。扩展十任务不混入六任务 |
| XI | motor_condition 加 eval_motor_condition_baselines.py | 取 J3 的准确率、召回率、精确率及 AUC |
| XII | 热机后同步计时，batch=1 与 32 分开 | 分开记录编译、模型、进程和端到端 |
| XIII、附录 F | 冻结前端，重建两套相同容量 BC，保持原示教划分 | 未找到完整原策略、权重、100 g 示教和原机执行程序。原样硬件实验仍缺条件 |
| XIV、XV、视觉与其他后端 | 检查模型类、消融设置、种子和训练预算 | 模型类存在不代表完整实验可重跑，缺失配置与采集单列 |

### 4.2 实际启动

WSL2 首选仓库根目录中的 `bash run_wsl.sh all`。以下是手工管理环境时的等效入口，二选一即可。使用有 NVIDIA 驱动、Git、curl、conda 和外网访问的 Linux 工作站。优先用本地 RTX 5080 16GB 对照论文默认平台。本阶段在本机完成，若后续另做跨设备对照，记录硬件差异。只在专用环境中安装上游 requirements.txt。上游用 Python 3.10、JAX CUDA 12、Flax、Optax、MuJoCo/MJX 和 EGL。不要替换系统驱动，若包版本冲突，应记录并用独立兼容环境解决。

```bash
conda create -n neural_actuator_rss26 python=3.10 -y
conda activate neural_actuator_rss26
bash run_r1.sh "$HOME/research/NA-runs" 0 all
```

R1 每次建立新目录，打印路径，下载指定版本源码与 CSV，核对全量 Git blob，安装作者依赖，检查 GPU，核验所用发布权重，再依次执行公开评测。core 只运行载荷、单条实测状态回放和六方向，all 再加两类空载、工况和手工基线、SO-101 六任务及 Franka。all 指这 7 个主要权重的评估，未自动覆盖所有消融和全部论文。没有后台训练时限。若上游依赖或网络失败，保留运行目录和 console.log 后再定位。

R1 结果在运行目录的 upstream/NeuralActuator/outputs，补充结果在 weight_metrics。对照 [README 发布版表](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/README.md) 时按原显示精度核对，比如载荷全程 9 任务 J1–J4 为 0.41°、0.49°、0.59°、0.63°，单指 0.12 mm。初次复算差异优先核对权重与 EMA、窗口、归一化、数据划分、版本、亚步长和单位，不以改参数把结果调成原表。训练结果比较还应保留各随机种子的分布。

R2 在同一环境另开 Git 工作树。以下变量需要填入刚才打印的实际运行目录，切勿把上游仓库根目录当作 R1 路径。

```bash
R1="$HOME/research/NA-runs/替换为实际的NA-R1目录名"
bash run_r2.sh "$R1" weight 0
bash run_r2.sh "$R1" sensor 0
bash run_r2.sh "$R1" free 0
bash run_r2.sh "$R1" motor 0
bash run_r2.sh "$R1" so101 0
bash run_r2.sh "$R1" franka 0
```

- weight 依次为 weight_all → weight_all_ft1 → weight_all_ft2，另从最初 weight_all 分叉到 no_load_no_gripper_ft。载荷原主配置四个物理子步，128、256、320 步课程。三个载荷训练阶段初始学习率分别为 1e−4、5e−5、5e−6。训练上限 100000、30000、15000 轮，依原脚本早停和恢复路径。
- sensor、free、motor 对应方向力、两组空载、J3 工况。so101 用原文六任务，franka 保留三阶段。扩展任务可用 subsets 和 so101_extended。每个进程只看指定 GPU。96GB 单卡先测单链峰值、编译和吞吐，评估两链、三链后再扩并发。JAX 多进程可在独立运行前设置 XLA_PYTHON_CLIENT_PREALLOCATE=false，记录此运行差异。16GB 先单链。不要让独立试验共写 outputs。
- R2 只负责训练和产物校验。完成后进入该链 code/NeuralActuator，按 scripts/eval_*.sh 的第一个位置参数显式给出实际生成的检查点路径，第二个填 GPU 序号，分目录保存每次评估。原脚本默认可能取 best_val。不要用默认值冒充 best_test 或 EMA。另跑一个从训练开始就完全不接触保留集的版本。
- 核验视频可在有 ffmpeg 和 EGL 时从对应源码目录运行以下命令。画面为仿真对照记录轨迹。实际拍摄视频另见 NAD，不能假定相机与 CSV 天然逐行同步。

```bash
python render_rollout.py --rollout_dir outputs/force_sensor_rollouts --output_dir outputs/videos_force
python render_rollout.py --rollout_dir outputs/weight_all_rollouts --output_dir outputs/videos_weight
```

**进入 PC 前**　公开核心评估与重训分别落表。每一项标为已复算、偏差待解释、需重建、缺设备或缺数据。严格要求原机全部通过时，应先补齐上述缺项。若继续开展 H 版迁移，应永久保留这些缺项状态。

## 5. 第二阶段 · PiPER H 连接电脑

### 5.1 硬件与接口

据松灵官方 [PIPER H 用户手册](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/ay1awrn2hrhn1krg)，版本表 V.1.1.0，2026-01-25。第 1.2 节标称六轴、2 kg 有效负载、工作半径 636.65 mm、标准供电 DC 24 V。手册列出的选配两指夹爪重 500 g，开合 0–100 mm，额定夹合力 40 N。第 6 节列 CAN 2.0B、1000 kbit/s、MSB 在前。优先使用原配底座 USB-CAN，PC 和 NX 先后使用同一适配器。手册 2.1 节的末端 CAN 只适用于厂商自有设备，外部参考传感器应走独立采集通道。

2 kg 不能作为任意姿态、偏心和加速度下可追加的物体质量。本次读到了第 2.3 节负载曲线标题，未可靠辨认图内各点。执行带载动作前，实称现有夹爪、DC1、支架、转接件和物体，核对具体夹爪版本和组合重心相对法兰的偏置，并按手册曲线和厂商定义复核。固定工具作为机械臂模型的一部分，外力参考只计算外部物体及交互。若 J2 曾经过流，首次动作前查清故障是否消除，检查供电、线缆牵扯、限位、关节阻力和命令跳变，异常未排除时停在被动观测与离线试验。

[H 版 CAN 页面](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/lkvdwxrvwoymr3or) 链接到 [机械臂对外通信协议 2025010](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/qii9wce225nvworv?singleDoc#7305)。重点核对其外部网络 CAN 数据表第 433–468 行与 pyAgxArm。以下为标称定义，需在目标设备实测核验。

| 信号 | 来源、单位和频率 | 处理方式 |
|---|---|---|
| 实际关节角 | SDK get_joint_angles()，rad | 作主关节角；与驱动位置、编码器偏置、正方向及 FK 交叉核验 |
| 驱动速度、电流、位置 | 0x251–0x256，5 ms。get_motor_states(j) | 高速电流单位 A，协议刻度 0.001 A。要保留各轴时间戳与原始 8 字节 |
| 驱动电压、温度、状态 | 0x261–0x266，100 ms。get_driver_states(j) | 电压 0.1 V 刻度，温度 1 ℃，驱动状态含过流等。母线电流可能未采样，不能替代高速反馈 |
| 位置与夹爪命令 | 控制程序真实发出的目标和发送时间 | 必须保存经过裁剪、插值、限速后的下发量，标注当前模式；若只取得外部设定值需注明 |
| 夹爪 | 目标开度、实测总宽、夹持力标量、故障 | 宽度统一 m，另存几何换算。不将夹持力作 Fx、Fy、Fz。ROS 反馈速度固定 0 时标记不可用 |
| 相机、参考器、操作事件 | 各自时钟 | 画面用于确认离桌和滑落，记录同步误差。首次复现实验不把图像送入前端 |

**通信协议与 SDK 有一处重要差异。** 协议表第 440–441 行和 SDK 消息注释把高速电流写作 uint16，官方 [默认解析实现](https://github.com/agilexrobotics/pyAgxArm/blob/d90e234ba8e408cfa964b38aa9120b3131fc9f85/pyAgxArm/protocols/can_protocol/drivers/piper/default/parser.py#L97-L110) 对这两字节调用 [默认 signed=True 的转换函数](https://github.com/agilexrobotics/pyAgxArm/blob/d90e234ba8e408cfa964b38aa9120b3131fc9f85/pyAgxArm/utiles/numeric_codec.py#L82-L106)，同时对驱动位置乘 0.001。示例字节 FC E0 按有符号为 −0.800 A，按无符号为 64.736 A。先保存两种候选，结合实际安装 SDK 版本、厂商固件说明、已有正常日志和不同运动方向验证。没有高位为 1 的样本时不能宣布已验证符号。方向反转本身也不必然让重力补偿电流反转。不要仅凭解码候选修改保护。

**机型与版本**　记录铭牌、固件、控制模式、SDK 路径和确切提交。新版 pyAgxArm 型号选 ArmModel.PIPER_H。根据官方固件表，S-V1.8-2 及之前用 DEFAULT，1.8-3 至 1.8-7 用 V183，1.8-8 用 V188，1.8-9 起用 V189，现场以对应版本支持表为准。已有 piper_sdk 能可靠工作时，可留原驱动做对照，不为本实验直接刷固件或更换生产节点。

[官方系数](https://github.com/agilexrobotics/pyAgxArm/blob/master/pyAgxArm/api/constants.py#L866-L898)给出反馈估计为电流乘 k、b、c。对 J2，H 版系数为 1.65375×2.5×1 = 4.134375，标准版为 1.18125×4×1 = 4.725，误用会把同一电流的估算放大约 14.3%。J4–J6 也要逐轴核对。这种换算只能作标称基线，不能用作独立真值或倒推既往过流原因。

[松灵 ROS 2](https://github.com/agilexrobotics/agx_arm_ros) 的默认设置可能自动使能并接收控制。状态话题发布 30 Hz，关节与 TCP 默认 200 Hz，均不保证数据源同步更新。只做首轮接收时，不要为了录包启动另一个控制节点。确认总线已正常配置后，仓库内 piper_rx.py 只调用接收接口，不创建 SDK 连接、不配置接口、不发送用户帧。它不会让已有控制器停机，也不会配置适配器硬件的静默监听模式。

```bash
ip -details -statistics link show can0
python piper_rx.py capture can0 H_rx_001.csv
# 手动 Ctrl+C 结束记录，再运行下面一行
python piper_rx.py report H_rx_001.csv
```

脚本针对 64 位 Linux、标准默认 ID、经典 CAN。若使用 ID 偏移，先核对原帧。记录含单调接收时间、内核实时时钟、套接字丢包计数和所有收到的原始帧。report 只给高低速包间隔、符号位计数及状态位概览。没有真实的发送时间和独立参考时，这份日志还不能直接训练网络。两个时钟不能直接相减。主机调度、USB 缓冲也会造成间隔波动。

### 5.2 能否复用现有示教

先审计可用的历史示教和 ROS 记录。若保留原始 CAN、已发命令、时间、相应电流及工具配置，可将可确认的空载和持物区间接入。若仅有图像、关节位置、动作和夹爪，仍可用于路径复用、BC 与视频核对，不能补造电流真值。若历史 J2 日志存在，取事件前后至少一个完整动作，分别对齐命令、角度、速度、高速电流、过流位、电压、温度和夹爪状态。不要主动重现故障。

### 5.3 信号是否足够的低成本试验

以下为建议的工程试验量与门槛，均不出自论文。任何重量均先满足负载曲线、工具和现场安全条件。

1. **P0 通信与时间**　静态记录至少 60 秒，再复用已有正常低速动作日志。逐轴统计新报文频率、时间间隔 P50/P95/P99、最大间隙、重复时标、总线错误、丢包和新鲜度。不得按相同数值去重，静止时相同数值可能是真实新帧。先按 5 ms、100 ms 两档对比，确认缺失和合帧逻辑再训练。
2. **P1 载荷可分性**　初始建议 3 个可安全举持的姿态、空载及两档已称重物体（例如 100 g、200 g）、每条件 5 次，共 45 段独立静止记录，姿态和质量顺序随机交错。尽量保持外形、夹爪宽度、重心偏置、轨迹一致。使用轻质同形壳体加配重时计入壳体实重，另设空爪对照。固定工具定义不变。保持稳定数秒，只截取完全离桌、无碰触、无滑移、低加速度的稳定段。
3. **判定**　计算相同姿态的各轴电流增量、中位数和离散度。以静态雅可比转置乘名义重力判断哪个关节对该方向应当敏感。比较恒零、训练集均值、线性回归、加摩擦逆动力学和序列模型。45 段用于试探，不宣称完成训练。若跨姿态分不开，优先查信号、夹爪捷径、静摩擦、重心和时延，先别增加模型规模。
4. **P2 训练矩阵**　先匹配原 9 种轨迹，举持为空、200、300、400 g，抓放为空、200、300、400、500 g。每条件 10 次得到 90 次任务执行，按 8/1/1 记录原式可比结果。另采未见姿态和日期的盲测，不能复用挑模型的验证数据。增加 100 g 示教以匹配 BC，空载补充关节扫动、往返和圆周。预先测好轻型积木质量，小物体若低于 H 版可分辨范围，应单独说明。OMX 的约 50 g 噪声边界不能移植。
5. **P3 三轴标定**　优先借用经校准的外部六维力/力矩传感器，固定在夹具上、独立采集，做 ±X、±Y、±Z 六方向与六条匹配空载动作，每类先 10 次，共 120 条。记录零漂、坐标系标定、参考点、三方向力、接触时刻及同步误差。若仪器给出机械臂对夹具的力，换号并旋转到基座系。注意物体偏心引入的残余力矩。单轴测力计只能保证已标定方向的投影。完全无测力设备时先限于竖直准静态及已验证的单方向，三轴任意接触精度记未验证。
6. **P4 实测旁路**　前端实时输出外力和门控，仅记录与可视化。对比浮点离线重放、实时结果与独立参考。在未见姿态和日期上按整条轨迹统计误差。任何当前观测所用命令必须已实际下发。禁止将要预测的专家指令提前送给力觉前端。

**建议预登记的进入条件**　若目标是区分相邻 100 g，静态每段平均 Fz 的绝对误差应明显小于半档约 0.49 N。先以盲测段级 MAE ≤0.30 N、P95 ≤0.49 N、空载误报帧占比 ≤1%、连贯持物召回 ≥95% 作为候选目标，并且要优于简单基线。接触判定阈值和持续时间只在验证集决定，另报每分钟误报次数、接触起止延迟和置信区间。以上属于验收设计，不是厂商限值。若目标为识别更轻积木，应根据最小实际质量间隔重新设定，不能沿用 100 g 结果。

### 5.4 模型和时序移植

[H 版模型文件](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/glzd7a853owrmsk0)与[官方 URDF](https://github.com/agilexrobotics/agx_arm_urdf)可作为起点。官方仿真支持矩阵中未见 H 版 MuJoCo 对应勾选，需从 H 的 URDF 和带夹爪 Xacro 转 MJCF，校对轴方向、关节顺序、零位、惯量单位、夹爪联动、重力方向、腕部相机支架质量及 TCP。多姿态验证 FK、重力和空载运动时序，不直接套普通版模型。

- 可先用六轴已发目标、实测角、速度、高速电流、驱动电压、电机温度、目标减实测误差共 42 维，另加目标开度、实测开度、开度误差共 45 维。此为 H 版候选输入。若夹爪遥测不完整，先用实测夹爪运动回放，动力学头只建模 6 个臂关节。夹爪标量、温度和数据年龄另作消融，不能用补零冒充缺失电流。
- OMX 每步 17 ms，9 帧首尾跨度 136 ms。高速实际 200 Hz 时，连续 9 帧只跨 40 ms。先在每个查询时刻从过去数据抽取 9 个相隔 17 ms 的因果观测，按源时间保留最近可用值和年龄。比较连续 9 帧和原生连续 28 帧约 135 ms。28 帧需扩展位置编码和重训，不能改张量形状直接加载权重。慢速温压只取过去最近有效值，离线不得使用未来插值。不同采样率还要改仿真时间步并按相同秒数比较。
- 以 H 版数据从头训练主模型。只用竖直标签时，仅监督可信的 Fz 及已知接触区间，横向未验证分量不得交给策略。另设共享骨干初始化分支衡量样本效率，输入投影、归一化、关节输出和工况标签都按 H 重建。
- 训练集拟合归一化参数。按日期、物体实体、姿态、命令轨迹和温度区间分组，先分组再切窗。另做去电流、去温度、去夹爪、同轨迹换载、同载荷换轨迹、无动力学损失、直接电流输入策略对照。区分网络是否真正用到受力信息和是否仅学会动作进度。

### 5.5 从测力走到控制

附录 F 的原始复刻用相同 4 层、128 隐藏维、4 个头、8 帧策略历史、5000 轮和 MSE 位置目标。OMX 两组 40 维与 64 维输入，前端 9 帧。策略示教含 100、200、300、500 g；前端预训练还见过 400 g。举持测试 400 g，抓放测试 500 g。图 21 展示 1200 mA 保护触发，这是原设备案例，不得作为 H 版限流参数。

迁移到 H，位置组每帧为 6 关节加 1 开度，8 帧共 56 维。只加入已验证的 Fz 为 64 维。三维验证通过后加 XYZ 为 80 维。建议额外对照加入原始电流，判断外力表征是否优于更多输入。相同示教、分组、训练预算和动作执行器，随机化并交错试验顺序，定义离桌、保持时间、落点、滑落与停机判据。每策略每任务 40 次仅为对齐原文的目标，先通过少量低风险验证。

验收同时列成功次数及区间、每关节峰值和 P95/P99 电流、积分平方电流、超出已确认工作区间的持续时间、跟踪误差、动作耗时、保护事件和接触峰值。若原位置策略已全部成功，不人为制造过流。比较相同轨迹和成功率下的峰值与持续负荷。模型只作为策略输入。保留原厂电流、温度、限位、碰撞和急停功能，故障后不自动清错重试。机械臂失能可能下落，异常处置须考虑载物支撑，不能把直接断电当作常规动作控制。

## 6. 第三阶段 · PiPER H 连接 Orin NX 16GB

目标是让 NX 独立从 USB-CAN 读取实时信号、构造历史、推理、记录，最后让通过验证的策略发位置目标。PC 可旁观，但拔掉 PC 网络仍应正常执行事先验证过的本地流程。保持唯一的运动指令来源。先确认目标载板、NVMe、JetPack 和 CAN 适配器已稳定。

| 步骤 | 操作 | 验收 |
|---|---|---|
| N0 系统核对 | 保存系统版本、架构、JetPack/L4T、驱动、内存、功耗模式、USB 和 CAN 接口状态 | 能在厂商匹配的系统稳定接收。无需更换现有正常工作的系统 |
| N1 黄金样本 | PC 保存各阶段原始 CAN、已发命令、实际特征、历史缓冲、归一化统计、门控、外力、BC 输出及有效性 | 包含首帧、复位、升温、抓空、带载、丢帧及时间跳变。冻结同一模型、同一数据、同一单位 |
| N2 PC 推理转换 | 先核对 JAX 与 PyTorch FP32，再按需要导出 ONNX、在目标设备构建 TensorRT | 逐层比较，必要时保留正常运行的 FP32 后端。检查门控未重复相乘、归一化只做一次 |
| N3 NX 离线 | 在断开运动指令的状态下重放同一数据 | 首先比较输入，再比较每帧预测。建议初始 FP32 力差最大值 ≤0.001 N，FP16 的 P99 绝对差 ≤0.02 N；边界帧单列，检查接触决策及动作是否改变 |
| N4 NX 旁路 | 先 CAN 与记录，后加 DC1 图像采集、ROS 2 和拟并发的其他推理 | 测热稳态 P50/P95/P99、最长延迟、超期率、数据年龄、丢包、温度和降频。所有新阈值均需现场验证 |
| N5 独立闭环 | PC 退出控制，NX 单独连接适配器。先无物短动作，再轻载，再原任务 | 任务成功率、Fz、漂移、电流和超期同 PC 对照；异常时由独立控制器执行已验证的保持、支撑或受控停止策略 |

系统只读核对命令如下。未安装完整 jetpack 元包时，应同时看 L4T、CUDA 与 TensorRT 单项包。

```bash
uname -m
cat /etc/os-release
cat /etc/nv_tegra_release
dpkg-query -W 'nvidia-l4t-core' 'nvidia-jetpack' 'libnvinfer*'
ip -details -statistics link show
lsusb
```

[JetPack 6.2.2](https://developer.nvidia.com/embedded/jetpack-sdk-622) 是支持 Orin 的 Ubuntu 22.04 路线之一。具体适配以现有载板厂商 BSP 与现场版本为准。上游新增了 [PyTorch 对应模型和 Flax 映射](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/newton/torch_native/model_torch.py)，可参考 TransformerActuatorTorch 及 load_flax_params。需按 H 版本参数、位置编码和输出维度重新核对。移动的是模型和预处理定义，不能假定桌面 GPU 上生成的 TensorRT engine 能在 NX 加载。优先在 NX 构建并验证。

**端到端时间要量两次。** 第一条是最新一组有效快速反馈到力估计和策略结果产生的耗时；第二条由各轴源时刻到实际下发的总年龄单列，慢速温压另量。GPU 计时需同步，排除预热另报冷启动。若选择 60 Hz，周期约 16.67 ms，建议推理链 P99 先控制在 10 ms 内且逐次验证超期处理。200 Hz 只有 5 ms，应在总时延、反馈新鲜度和控制器稳定性均经验证后再考虑。按 200 Hz 采集不要求策略也以 200 Hz 运行。不得在掉帧时无限重发陈旧动作。上述目标为建议预算，未在 NX 实测。

## 7. 文件、验收与证据

| 仓库内文件 | 用途与验证状态 |
|---|---|
| CODEX_START.md | 第一阶段启动提示词，默认不触碰实机 |
| run_r1.sh、run_r2.sh | 原始发布权重与重训入口，检查过 Bash 语法及上游路径。未实际运行 GPU 作业 |
| weights.sha256、csv_git_blobs.txt | 11 个主权重 SHA-256 和 485 个 CSV 的 Git blob 标识 |
| audit_nad.py、audit/ | 已执行。summary.json、payload_windows.csv、direction_pairs.csv 为本次实测文件审计，非模型预测 |
| piper_rx.py | 只收帧与汇总。脚本不会配置 CAN、发送命令或使能。无硬件验证 |
| selftest.py | 合成的正负电流、温压、状态位与误差统计自测。依赖 NumPy |

在工具目录中执行以下检查，源码路径换成实际目录。输出目录需为空或不存在。

```bash
python -B selftest.py
python audit_nad.py "$R1/upstream/NeuralActuator" check_full --full
python audit_nad.py "$R1/upstream/NeuralActuator" check_pred --rollouts "$R1/upstream/NeuralActuator/outputs/weight_all_rollouts"
```

汇报保留五栏「原文数字、作者发布版、本地原样复算、本地从头训练、独立盲测」。每个结果带试验编号、版本、模型 SHA、数据划分、有效样本数、单位、信号对齐、训练预算、日志和视频。每日记录实际完成内容、失败原因、改动、证据和下一项。没有原始记录时，结论标为待验证。

### 关键证据索引

1. [RSS 会议论文条目](https://roboticsproceedings.org/rss22/p159.html) · [作者项目](https://people.csail.mit.edu/frankzydou/projects/NeuralActuator/index.html) · [arXiv v2](https://arxiv.org/html/2607.11734v2)。方法 III，实验 IV，局限 V，训练附录 B，策略附录 F。
2. [发布说明与权重口径](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/README.md) · [NAD 数据字典](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/docs/dataset.md) · [数据与视频](https://huggingface.co/datasets/frankzydou/NAD) · [预训练模型](https://huggingface.co/frankzydou/NeuralActuator)。
3. [原版训练](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py) · [评估](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/evaluate_actuator.py) · [推理](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/infer_actuator.py) · [Franka 配置](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/configs/franka_lift_hold.yaml)。
4. [松灵 H 手册](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/ay1awrn2hrhn1krg) · [H 通信协议入口](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/lkvdwxrvwoymr3or) · [固件适配](https://github.com/agilexrobotics/pyAgxArm/blob/master/docs/piper/firmware_reference.md) · [官方仿真支持表](https://github.com/agilexrobotics/agx_arm_sim) · [ROS 接口](https://github.com/agilexrobotics/agx_arm_ros)。
5. [NVIDIA Jetson Linux 36.5](https://developer.nvidia.com/embedded/jetson-linux-r365) · [TensorRT 引擎兼容性](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html)。
