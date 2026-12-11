# OMX 传统测力、工况基线与驱动量复核

2026-12-11，北京时间。使用 [论文 v2](https://arxiv.org/html/2607.11734v2) 和 [作者固定提交](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator)。本次复用个人电脑 R1 实验原始文件，新增计算全部为 CPU 离线计算，没有重训执行器或操作机器人。

| 论文项目 | 实际完成 | 验收边界 |
|---|---|---|
| [表 VII](#表-vii-传统测力) | ID-Linear 公式重建七项首 100 步得 0.70349 N，论文 1.41 N。另核对两条空载、六条无接触参考和十条自由运动 | C、F、H。标定细节与原作者参数未确认。ID-Friction、GMO 只有部分计算，正式成绩空缺 |
| [图 10](#图-10-电流和驱动量) | 原图两组输入电流分别匹配 −X、−Y 测试文件。用作者脚本补取驱动量，公开模型输出与图中曲线有差异 | A、B、F、H。输入可核，图中权重和处理流程缺失 |
| [表 XI](#表-xi-工况分类) | 直接调用作者三种分类器，保留每窗判决。12 个指标均符合原表显示精度 | 三种传统方法 A、G。网络按帧的结果为 B、H，整表没有通过数值一致性验收 |
| [图 13](#图-13-配对指令核查) | 逐一核对 40 份工况命令，筛查全部 350 份 OMX CSV | E、F。没有找到图示同命令往返试次，表 XI 四条测试轨迹不能替代 |

本页使用 A 官方可执行、B 公开权重已复算、C 公式重建、E 需原设备、F 原始材料不足、G 在所述范围通过、H 数值有差异。表内数字为各自真实口径，`NA` 或 `null` 表示不适用或证据不足。

## 表 VII 传统测力

[方法与约定](https://arxiv.org/html/2607.11734v2#S3.SS2) · [正文与表 VII](https://arxiv.org/html/2607.11734v2#S4.SS4) · [作者项目页](https://people.csail.mit.edu/frankzydou/projects/NeuralActuator/index.html) · [本次重建源码](../../../personal/baselines/force.py) · [逐项差值](vii/cells.tsv) · [前 100 步明细](vii/prefix.tsv) · [全程与分段](vii/scores.tsv)

作者在 IV-D 给出的三种方法均逐帧读取**实测状态**，用线性电流映射得到驱动力矩，将关节空间残差还原为基座系三维外力。NeuralActuator 则使用自身模拟的状态和记录的电流等遥测。作者仓库固定提交中，`git grep -I` 检查了 ID-Linear、ID-Friction、Stribeck、GMO、momentum observer、反动力学与雅可比相关实现。核对了 [作者后续发布树](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator) 的文件清单。可用内容包括 OMX 物理模型、数据、神经模型训练和评估程序、工况基线。未定位三种经典测力基线的完整适配程序。SO-101 模型的回差设定、力传感器标定和残差网络的 1.3 N·m/A 都没有用作该表的 OMX 标定。

### 量、符号和计算

采用环境作用于机器人的方向，重力标签向下。$q,\dot q,\ddot q\in\mathbb R^4$ 对应四个臂轴，角度用 rad，速度用 rad/s。$J_v\in\mathbb R^{3\times4}$ 在抓取参考点计算，只恢复三维力，忽略关于该点的外力矩。$M$ 为惯量矩阵，$C\dot q$ 为科里奥利与离心项，$g$ 为重力项。依据式 (4) 和 IV-D，

$$
\tau_{\rm ID}=M(q)\ddot q+C(q,\dot q)\dot q+g(q),\quad
\tau_{\rm lin}=\operatorname{diag}(K_t)i+b,\quad
\widehat f=(J_v^\top)^\dagger\widehat\tau_{\rm ext}.
$$

| 方法 | 能据实执行的部分 | 未确认的部分 |
|---|---|---|
| ID-Linear | $\widehat\tau_{\rm ext}=\tau_{\rm ID}-\tau_{\rm lin}$。本次在自由运动训练集按轴无约束拟合，实际执行伪逆和计分 | 对应图表的自由运动文件清单、标定数值、采样权重、求导滤波与端点规则、精确物理配置和测力报警条件 |
| ID-Friction | 共用逆动力学、电流映射和末端反解。`with_friction` 接受有符号的驱动力矩修正量，未提供时拒绝计算 | 原文仅说明加入 Stribeck 与回差。没有给出完整速度函数、辨识系数、换向历史状态及复位规则。无法解出该修正量 |
| GMO | 按原文参考文献 [11] 计算广义动量和与速度有关的项。`observer` 保留已知的残差代数关系 | 自动调节增益的目标、轨迹、实际增益、积分器、初始化、滤波与判定均未定位。未套用其他实现的默认增益 |

[De Luca 与 Mattone (2005)，第 2 页式 (3)–(6)](https://scispace.com/pdf/sensorless-robot-collision-detection-and-hybrid-force-motion-3f5tctu1zv.pdf#page=2) 给出 $p=M\dot q$ 和 $\alpha_i=g_i-\frac12\dot q^\top(\partial M/\partial q_i)\dot q$。在 $r(0)=0$ 下可写为

$$
r(t)=K\left[p(t)-p(0)+\int_0^t(\alpha-\tau_{\rm act}-r)\,\mathrm ds\right].
$$

这里 $K$ 是正对角增益，原论文把驱动项近似为线性映射。计算 $p,\alpha$ 不使用加速度。本次对 $M$ 在各关节做中心差分，数值步长取浮点双精度机器精度的立方根。用速度二次项的极化恒等式独立复核 $\alpha=g-C^\top\dot q$。七条带载和两条空载的前 100 步均已计算，[36 行动量输入](vii/gmo.tsv)给出每轴的初值和均方根。尚未执行缺少参数的闭环观测器积分，不能把动量或积分中的部分项直接记作外力。

### 具体执行选择

1. 从作者 [无夹爪](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/configs/no_load_no_gripper.yaml)和[有夹爪](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/configs/no_load_with_gripper.yaml)配置的 `datasets` 读取 64+16 条不同内容的自由运动训练轨迹，共 96,044 帧。未使用验证或测试数据求标定参数。所有相关 CSV 用 Git blob 核对，并排除了标定和测试文件的整文件重复。[配置、输入和输出来源](vii/check.json)
2. 本次 `paper_reconstruction` 没有作者的标定脚本。按帧等权、每轴带截距最小二乘，最小化 $\sum_t(\tau_{\rm ID,j}(t)-K_{t,j}i_j(t)-b_j)^2$。`current1–4` 从 mA 除以 1,000 转为 A。`pos1–4`、`vel1–4`、电流和力按同一行配对，不移动时间轴。各文件、各窗口分别对实测速度使用 `numpy.gradient(v, timestamp)`，内点按实际时间中心差分，边界用一阶单边差分。该离线求导使用窗内后继帧。没有平滑、去极值或调滤波参数。
3. 使用作者 [OMX MJCF](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/robot/open_manipulator_x.xml#L7-L53) 的质量、惯量、关节坐标和 `armature=0.1`。世界系与机器人基座轴向一致，重力为 $[0,0,-9.81]$ m/s²。滑块坐标均用该帧 `aperture/1000`，在四轴方程中固定滑块自由度。`mj_fwdPosition → mj_fwdVelocity → mj_fullM` 给出四轴惯量子矩阵与 `qfrc_bias`。式 (4) 不另加 MJCF 的被动阻尼、约束或接触力矩。`mj_rne` 独立加回转子惯量项后，50 条窗口记录中最大逐元素偏差为 $4.44\times10^{-16}$ N·m。
4. 采用[官方训练代码指定的抓取点](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L599-L605) `end_effector_target`。`mj_jacBody` 取前三维平动雅可比的臂轴列，`numpy.linalg.pinv` 用默认奇异值截断，不加阻尼。[数值核验](vii/checks.tsv)中没有秩亏样本，载荷组条件数最大 5.04。对真实构型用末端运动学差分独立核对雅可比。
5. [载荷任务清单](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/configs/weight_all.yaml)含两条空载和七条有载。沿用[作者评估器](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/evaluate_actuator.py#L641-L690)的第 0 行起点，前 100 步仅用行 0–99，全程用前 $N-1$ 行。力标签用当前行，`-999` 归零，标载时读取原 CSV 中的 −1.96、−2.94、−3.92、−4.90 N 等标称值。它们按 9.8 m/s² 赋值，独立于 MJCF 的重力。按 $F=(3NT)^{-1}\sum_{n,t,k}|\widehat f_{ntk}-f_{ntk}|$，先在每任务对三分量及时间求均值，再对七任务等权汇总。其余任务和全程统计单列。

### 结果

[标定结果](vii/calibration.tsv)只出现 J1 一个负斜率，论文报告两个。该差异和下表均值差异同时存在，没有据此调整标定或更换数据。

| 臂轴 | $K_t$（N·m/A） | $b$（N·m） | 电流与逆动力学项的 Pearson r | 标定残差 RMS（N·m） |
|---|---:|---:|---:|---:|
| J1 | −0.10694 | 0.00052 | −0.014 | 0.12665 |
| J2 | 1.16207 | −0.21108 | 0.624 | 0.16625 |
| J3 | 0.04618 | −0.32226 | 0.060 | 0.05637 |
| J4 | 0.44303 | −0.03158 | 0.191 | 0.05126 |

下表均为首 100 步三分量 MAE，单位 N。ID-Friction、GMO 的原文参考见[全部 32 格](vii/cells.tsv)，两种方法的本地成绩为空。

| 任务 | ID-Linear 原文 | ID-Linear 本次 | 差值 | 网络原文 | 个人电脑 R1-W |
|---|---:|---:|---:|---:|---:|
| 举持 200 g | 1.37 | 0.62013 | −0.74987 | 0.12 | 0.0077621 |
| 举持 300 g | 1.81 | 1.45075 | −0.35925 | 0.20 | 0.0265296 |
| 举持 400 g | 2.30 | 1.05876 | −1.24124 | 0.07 | 0.1908036 |
| 抓放 200 g | 0.72 | 0.28876 | −0.43124 | 0.24 | 0.0000028 |
| 抓放 300 g | 0.95 | 0.58252 | −0.36748 | 0.00 | 0.0001357 |
| 抓放 400 g | 1.22 | 0.55958 | −0.66042 | 0.19 | 0.0000006 |
| 抓放 500 g | 1.47 | 0.36395 | −1.10605 | 0.05 | 0.0000037 |
| **均值** | **1.41** | **0.70349** | **−0.70651** | **0.12** | **0.0321769** |

![表 VII 对照](vii/forces.png)

四条抓放的前 100 步均只有缺失力标签，按作者分数定义后均为零参考。七条任务的 700 步中，只有举持组 300 步为非零标签。**该窗口无法单独衡量抓放时的载荷估计。** 另看七条全程 5,616 步，ID-Linear 等权三分量误差为 1.23207 N，公开权重 0.10331 N。只取标载 3,914 步，每任务先求平均，ID-Linear 的三分量和 Fz 分别为 1.43487、2.16918 N，网络为 0.06959、0.20875 N。这些结果不代替表 VII 的前 100 步。

### 空载与无接触

[分母与误差明细](vii/zero.tsv)在各行内按帧汇总。网络的接触标签和门控沿用[作者门控训练](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L1320-L1395)，参考力模长大于 0.01 N 为正，预测门值大于 0.5 计开。两条纯空载和未标载片段来自 R1-W，六向参考来自 R1-S。自由运动对应模型没有力监督，门控不计。

| 全程分组 | 帧数 | ID-Linear 三分量 MAE（N） | ID-Linear 力模长 P95（N） | 网络门控开启 |
|---|---:|---:|---:|---:|
| 纯空载 2 条 | 1,623 | 0.47592 | 1.85730 | 0 |
| 六向无接触参考 6 条 | 3,899 | 0.37583 | 1.71133 | 2 |
| 自由运动测试 10 条 | 12,281 | 0.55710 | 3.06305 | 不适用 |
| 抓放的未标载区间 | 1,702 | 0.46866 | 1.85252 | 257 |

抓放的未标载区间可能已夹持、正在接触或卸载。论文提到传统方法误报范围 33%–59%，没有明确各方法的接触判据、阈值、滤波、持续时间和无接触样本清单。本次不套用网络门值，也不扫描力阈值。原论文的误报率和 GMO 相对网络的倍数均未验收。

## 图 10 电流和驱动量

[论文 IV-C](https://arxiv.org/html/2607.11734v2#S4.SS3) · [原图](https://arxiv.org/html/2607.11734v2/Figs/fig_current_torque.png) · [图像坐标定位程序](../../../personal/baselines/identify.py) · [驱动量对照程序](../../../personal/baselines/figure_trace.py) · [逐步数值](fig10/reference/trace.tsv)

### 原图输入定位

原图横轴是 0–499 步。先只读原 PNG 及 35 条 OMX 测试轨迹的电流，固定各 CSV 起点为 0。按图中刻度把四个关节的 500 个电流观测映射到原图像素坐标，计算各点到对应图内最近彩色曲线像素中心的平面距离。原图为 2,212 × 1,840 像素，RGB 通道最大与最小之差大于 32 的像素用于排除灰色背景和网格。全部测试文件共用同一组手读网格坐标，没有移动起点、重采样、拟合幅值、使用模型输出选文件或改动训练划分。[原图哈希、坐标和排名](fig10/reference/identification.json) · [全部候选记录](fig10/reference/current_match.tsv)

| 图中组别 | 匹配的 `data/force_sensor/` 下文件 | 输入点数 | 平均距离（px） | 最大距离（px） | 次近平均距离（px） |
|---|---|---:|---:|---:|---:|
| 上半组 | `force_x_minus/test/001.csv` | 2,000 | 0.391 | 0.678 | 22.109 |
| 下半组 | `force_y_minus/test/001.csv` | 2,000 | 0.373 | 0.677 | 14.561 |

原图上半组存在标注疑点。J1 的电流在第二排，J2–J4 的电流按原值和原刻度落在第一排，与左侧整排行标题冲突。下半组的四条电流都在第二排。上半组按行标题字面读取的对照也在候选记录中，直接套用 mA 会映射到那些小量程图框之外。这些结果支持公开试次的**电流输入身份**，像素距离没有物理单位，不能证明权重、归一化、模拟器设置或其他预处理完全相同。

### 官方脚本复算与输出差异

此前 R1 的 `evaluate_actuator.py` 存储位置、力、门控和工况，未存驱动量。因此对上述两条轨迹单独运行 [infer_actuator.py 的 _build_rollout_omx](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/infer_actuator.py#L31-L123)，载入 `configs/force_sensor.yaml` 和 `omx_force_sensor.pkl` 的 `params`，未加 `--use_ema`。全程分别 544 和 728 步，图中统一截取前 500 步。按 0.017 s/步、每步 4 个子步传播，输入归一化来自检查点，输出取进入仿真器的四臂轴控制量。直接前向曲线读取同一文件在旧 R1-D 中的输出，实测状态与模拟状态分列。

![按原图电流识别的两个测试试次](fig10/reference/current_torque.png)

| 同帧 Pearson r | J1 | J2 | J3 | J4 |
|---|---:|---:|---:|---:|
| −X，MJX 滚动 | −0.015 | 0.024 | 0.065 | 0.081 |
| −Y，MJX 滚动 | 0.091 | 0.106 | 0.092 | −0.107 |

[逐轴相关和幅值](fig10/reference/currents.tsv)显示，−X 的 J4 在相同电流读数下，驱动量最大跨度为 2.087。该统计只说明固定单轴电流不足以唯一描述这份模型的控制输出。目标、姿态、速度、其他轴和历史均同时变化，不能仅用相关系数区分这些因素，也没有物理力矩真值可供标定。

**公开权重没有重现原图的驱动量曲线。** 同一网格投影方法在对应的预测图上得到各轴平均图距 13.07–129.81 px。例如 −X 的 J2 在原图约有 −3 的低谷，公开模型的前 500 步最低为 −1.231。像素差随各图纵轴刻度变化，只用来检查可见曲线重合情况，不作 N·m 误差。未搜索其他检查点来匹配图形。[曲线图距](fig10/reference/distance.tsv) · [来源与输出 SHA-256](fig10/reference/check.json) · [−X 日志](fig10/reference/force_x_minus.txt) · [−Y 日志](fig10/reference/force_y_minus.txt)

另以原实验中重点观察的 400 g 举持、500 g 抓放作**载荷补充对照**，与图 10 的两条六向试次分开。调用 `infer_actuator.py`，以 `weight_all.yaml` 加载 `omx_weight_all_ema.pkl` 所发布的 EMA 版本，读取默认 `params`，未再次切换参数字段。两条各 795、718 步。还核对 R1-D 21 份文件的哈希和 15,037 步的四轴电流关系，未重新运行 21 条实测状态推理。[载荷曲线](fig10/current_torque.png) · [分轴统计](fig10/currents.tsv) · [哈希](fig10/check.json) · [举持日志](fig10/go_up_stay_400g.txt) · [抓放日志](fig10/pick_place_500g.txt)

两组共补取 4 条、2,785 步驱动量，任务已包含在 R1 中，不累加独立测试任务数。4 条记录的 `gt_q` 与 `force_gt` 分别和原 R1 逐元素一致。新 CPU `infer_actuator` 对旧 GPU `evaluate_actuator` 的逐元素力差异如下。入口与后端同时不同，不能单独归因于硬件。CPU 运行时主动隐藏 GPU，JAX 的 CUDA 插件打印未发现设备，另有网格提示和可选 Warp 缺失提示。4 次进程均正常返回，保存文件且数组有限，保留脱敏日志以便核对。[六向对照](fig10/reference/comparison.tsv) · [载荷对照](fig10/comparison.tsv)

| 轨迹 | 全程平均绝对差（N） | 全程最大绝对差（N） |
|---|---:|---:|
| −X | 0.00033084 | 0.00310415 |
| −Y | 0.00026488 | 0.00201069 |
| 400 g 举持 | 0.00019044 | 0.08260584 |
| 500 g 抓放 | 0.00004640 | 0.02473813 |

## 表 XI 工况分类

[论文 IV-G](https://arxiv.org/html/2607.11734v2#S4.SS7) · [作者算法](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/eval_motor_condition_baselines.py#L282-L505) · [采集与核算](../../../personal/baselines/motor.py) · [完整日志](xi/author.txt) · [原始输出](xi/official.json) · [逐格原文与差值](xi/cells.tsv)

作者 `eval_motor_condition_baselines.main` 直接执行一次，用 Python 追踪器只在函数返回时读取尚未写进原 JSON 的窗级预测、概率与特征，不替换分类器、不重置随机数。网络分数来自 `--ours_json` 关联到的 R1 原评估，并独立重读 4 个原始 NPZ 复算。没有重启第二平台的工况训练。

- **样本。** 每种任务与工况取训练 `001–004`，总计 16 个训练文件。`extract_window_features` 按 `range(0,N-64,32)` 生成重叠窗，包含起点、不含终点。训练 601 窗，测试 152 窗，正类为 J3 机械受限。神经网络训练清单为 32 条，测试使用同一批 4 条文件，按 8 帧历史加当前帧逐步预测，共 5,062 帧。重叠窗口及邻帧均非独立轨迹。
- **阈值。** 取每窗第三轴电流绝对值的均值。作者 `find_optimal_threshold` 在训练值的最小到最大间生成 100 个候选，保留首次达到最高训练准确率者。所选 431.53484 mA，严格大于才判受限。测试全部判为正常。AUC 用连续电流分数，精确率无预测正例时按作者定义为 0。
- **SVM 和随机森林。** 6 项电流统计、3 项跟踪误差、4 项时序特征、3 项频谱特征、3 项物理特征及 1 项半窗不对称，共 20 维。作者日志小标题仍写 21D，实际矩阵为 601×20 和 152×20。`StandardScaler` 只拟合训练样本，RBF-SVM 采用 C=1、gamma=scale，随机森林为 200 棵树、最大深度 15、随机种子 42。二者的分类用 `predict`，AUC 使用受限类概率。
- **神经网络。** [作者 J3 口径](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/evaluate_actuator.py#L750-L799)为 $c_3<0.5$ 时判受限，连续得分 $1-c_3$。准确率、精确率、召回率由 TP、TN、FP、FN 复核，AUC 单独复算。作者分母的保护项使浮点结果与整数计数相差小于 $10^{-8}$。

| 方法 | 粒度 | TP / TN / FP / FN | 准确率 | 精确率 | 召回率 | AUC |
|---|---:|---:|---:|---:|---:|---:|
| 阈值 | 152 窗 | 0 / 89 / 0 / 63 | 58.55% | 0.00% | 0.00% | 0.45086 |
| SVM | 152 窗 | 20 / 71 / 18 / 43 | 59.87% | 52.63% | 31.75% | 0.62119 |
| 随机森林 | 152 窗 | 33 / 69 / 20 / 30 | 67.11% | 62.26% | 52.38% | 0.72133 |
| 公开模型 R1-M | 5,062 帧 | 2,113 / 2,949 / 0 / 0 | 100.00% | 100.00% | 100.00% | 1.00000 |
| 论文神经网络 | 帧 | 未给出 | 91.0% | 84.5% | 96.2% | 0.95 |

以未舍入的本次结果与论文的显示精度比较，传统三法的 12 项全部相符。SVM 受限类概率校准没有固定随机种子，此次 AUC 0.62118780 与此前 0.62163367 有末位区别。网络在这四条测试轨迹上没有误判，无法据此推断对其他关节、采集日期或损坏类型的泛化能力。[逐轨迹窗口与帧数](xi/files.tsv) · [全部测试窗口](xi/windows.tsv) · [特征与混淆矩阵](xi/check.json)

## 图 13 配对指令核查

[原图](https://arxiv.org/html/2607.11734v2/Figs/fig_motor_condition.png)的正常与受限两条同命令曲线覆盖约 5–30 秒，J3 多次在约 ±0.5 rad 间往返。[原始命令检查](../../../personal/baselines/command_check.py)扫描了 40 条 `data/motor_condition` 记录。完整的 `goal_pos3` 与五维 `goal_pos1–5` 按小端双精度有序序列计算哈希，各有 40 个不同结果。8 条持续至少 25 s，没有一条实测 J3 同时到达 ±0.5 rad。扩大到全部 350 份 OMX 记录时，仅 `force_unlabeled/backward_forward/train/003.csv` 同时满足时长和幅度，且只跨越一次，不具备图中反复往返的模式。[逐文件记录](fig13/sources.tsv) · [筛查结果](fig13/check.json)

在表 XI 的 200 g 测试中，正常与受限轨迹第三轴电流绝对值全文件均值分别为 208.96 和 175.01 mA。两条文件长度分别为 1,363 与 988 行，目标位置也不同，无法作为图 13 的配对因果对照。完整命令哈希不同不能排除局部相同片段。要核验图 13 仍需作者的配对指令、两次同步记录或按其设备和限制条件重采。

## 命令与验证

从项目根目录运行。使用存量 Python 3.10.22、MuJoCo 3.17.0、JAX 0.6.2、scikit-learn 1.7.2 和原始 R1 目录，仅读取其数据。下列命令将新输出集中到一次性目录，替代本次分别写入的 `vii-first`、`fig10-first`、`match` 等临时目录。不会重写原始 R1 或正式报告。图像核查仅需下载原图两张，PNG 的 SHA-256 已固定。

```bash
set -euo pipefail
H=$(realpath ../NA-runs)
U=$H/NA-R1-fs5CvLBA/upstream/NeuralActuator
M=$H/measured-21-20261210-2203
PY=$H/.na-py310/bin/python
B=$(mktemp -d "$H/personal-baselines-XXXXXXXX")
O=$B/report
P=personal/baselines
mkdir -p "$O"
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cpu=(taskset -c 12-15 "$PY" -s -B)
curl -fsSL https://arxiv.org/html/2607.11734v2/Figs/fig_current_torque.png -o "$B/author-fig10.png"
curl -fsSL https://arxiv.org/html/2607.11734v2/Figs/fig_motor_condition.png -o "$B/author-fig13.png"
"${cpu[@]}" "$P/force.py" "$U" "$O/vii"
"${cpu[@]}" "$P/motor.py" "$U" "$O/xi"
"${cpu[@]}" "$P/command_check.py" "$U" "$B/author-fig13.png" "$O/fig13"
PYTHON="$PY" taskset -c 12-15 bash "$P/infer_torque.sh" "$U" "$B/mjx" payload
"${cpu[@]}" "$P/torque.py" "$U" "$M" "$B/mjx" "$O/fig10"
"${cpu[@]}" "$P/identify.py" "$U" "$B/author-fig10.png" "$O/fig10/reference"
PYTHON="$PY" taskset -c 12-15 bash "$P/infer_torque.sh" "$U" "$B/mjx_reference" figure
"${cpu[@]}" "$P/figure_trace.py" "$U" "$M" "$B/mjx_reference" "$B/author-fig10.png" "$O/fig10/reference"
PYTHONPATH="$H/tools/post" MPLCONFIGDIR="$B/mplcache" "${cpu[@]}" "$P/draw.py" "$U" "$B/mjx" "$M" "$O" /mnt/c/Windows/Fonts/msyh.ttc --reference "$B/mjx_reference"
NA_AUTHOR="$U" NA_BASELINE_REPORT="$O" "${cpu[@]}" "$P/test_baselines.py"
```

本次 [9 项测试](tests.txt)覆盖实际构型的反动力学、雅可比和动量数值交叉检查、已知力标签的正反映射、缺参拒绝、缺项保留、原图定位与输入逐值比较、原生判决粒度和首 100 步分数独立重算。需要补齐表 VII 原作者的标定清单和脚本、动力学设置、Stribeck 与回差辨识参数、GMO 自动增益计算、无接触定义与阈值，并取得图 10 同版模型和图 13 的配对数据，方可重新检验剩余结论。
