# PiPER H 信号与物理模型核对

本次只使用文件、技术资料和代码。没有访问现场总线、相机、控制进程或 NX。档案中的机器人为 `piper_h`，用户指定腕部为 Orbbec DaBai DC1，夹爪为官方平行夹爪。历史识别与本日实物状态分开记录。

## 版本和可追溯性

- 2026-12-11 实际读取[松灵 PiPER H 用户手册](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/ay1awrn2hrhn1krg)在线正文。变更表 V1.1.0，网页内容更新时间 2026-10-22。网页检索器无法打开时，使用普通 HTTPS 读取公开文档正文，与第二平台的 manual_body.html 逐字节同摘要。手册第 6 章与 [H 专页](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/lkvdwxrvwoymr3or)都指向[对外通信协议](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/qii9wce225nvworv?singleDoc#7305)。该表和[系列协议页](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/to2lube4enqx5zhi)解压后的 474 行表格与存档一致。重点复读第 22–50、85–135、194–226、231–240、433–468 行。采用大端序，CAN 2.0B，标称 1 Mbit/s。协议允许变更部分 ID 偏移，程序只验历史默认 ID。
- 检查本机三棵官方源码与其 HEAD 无跟踪文件差异。[SDK 固件表](https://github.com/agilexrobotics/pyAgxArm/blob/d90e234ba8e408cfa964b38aa9120b3131fc9f85/docs/piper/firmware_reference.md)和 [H 驱动](https://github.com/agilexrobotics/pyAgxArm/blob/d90e234ba8e408cfa964b38aa9120b3131fc9f85/pyAgxArm/protocols/can_protocol/drivers/piper_h/versions/v189/driver.py)说明 H 对应的驱动继承路径。2026-11-22 的归档记录软件 S-V1.9-1、配置 v189。当前固件、减速比批次和工具模式未在线复核。H 版不套用 X 的关节修正，也不把 CPV 速度命令的符号处理移到关节位置反馈。
- 查看[臂驱动解析器](https://github.com/agilexrobotics/pyAgxArm/blob/d90e234ba8e408cfa964b38aa9120b3131fc9f85/pyAgxArm/protocols/can_protocol/drivers/piper/default/parser.py)、[夹爪解析器](https://github.com/agilexrobotics/pyAgxArm/blob/d90e234ba8e408cfa964b38aa9120b3131fc9f85/pyAgxArm/protocols/can_protocol/drivers/effector/agx_gripper/default/parser.py)、[ROS 2 节点](https://github.com/agilexrobotics/agx_arm_ros/blob/286633e0d2edb038ee3a1047d9feb7f614a1c076/src/agx_arm_ctrl/agx_arm_ctrl/agx_arm_ctrl_single_node.py)和[H 本体及夹爪描述](https://github.com/agilexrobotics/agx_arm_urdf/tree/680fa925cd00db7e2628563d2edc5540963045de/piper_h/urdf)。完整版本、正文 SHA-256 与标定状态见 [sources.json](model/sources.json)。手册和原始帧留在平台。

## 从原始特征到 PiPER H

[OMX 数据规范](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/docs/dataset.md)和 [build_features](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/evaluate_actuator.py#L174-L208)决定下表索引。频率列是[23 个旧文件](history/can-streams.tsv)按主机单调时钟逐文件、逐 ID 计算的观测值。每条流以 (帧数−1)/首末时间跨度统计，表中约数取文件中位数。总线位率、ROS 发布率、独立新样本频率与模型步长各有不同。编码步距只表示一个原始计数的单位，真实测量精度、有效分辨率、今天可持续新鲜样本率均未确认。

| OMX 索引或用途 | PiPER H 来源和字段 | 编码、换算和可比性 | 历史接收频率与已知限制 |
|---|---|---|---|
| 0–4 目标电机角 rad | 实发关节组 0x155–157，goal_rad[6] | 每帧两轴，有符号 32 位，0.001°，乘 π/180000。第 5 个 OMX 夹爪电机目标在 H 上缺等价角度 | 事件驱动，按发送区间记录，固定频率未确认 |
| 5–8 关节位置 rad | 0x2A5、6、7 分别含 J1/2、3/4、5/6，q_rad[6] | 与目标用相同角度编码。保留每帧时间，缺任一轴对则拒收该组 | 每个 ID 约 200.08 Hz，非三者相加 |
| 9 开度 mm | 0x2A8 前 4 字节、width_m | 有符号 32 位，宽度模式 1 µm，乘 1e−6 得 m。SDK 末字节 1 表示角度，旧协议该字节保留，未确认模式不作为宽度 | 约 200.08 Hz。总开口量、单指行程及垫片间距须标定 |
| 10–14 电流 mA | 0x251–256 第 2、3 字节，六轴逐轴 | 标称 1 mA。协议无符号、SDK 有符号，分别保留 u16、i16。确认固件和零偏前 current_A 留空。夹爪电流未确认 | 约 100.01 Hz/轴。禁止用驱动母线值或 effort 替换 |
| 15–19 速度 rad/s | 同一高速帧前 2 字节 | 有符号 16 位，0.001 rad/s，指电机速度。输出轴速度与标度、方向、减速关系未确认。夹爪电机速度未确认 | 约 100.01 Hz/轴。不能用历史状态差分冒充驱动反馈 |
| 辅助电机位置 | 同一高速帧后 4 字节 | 有符号 32 位。协议只写 rad，SDK 乘 1e−3，保留计数，暂不替代 q_rad | 与高速同帧 |
| 20–24 电压 V | 0x261–266 前 2 字节 | 无符号 16 位，0.1 V。六驱动分别记录，夹爪电压未确认 | 约 20.00 Hz/轴 |
| 25–29 温度 °C | 低速帧第 4 字节 motor_C，第 2–3 字节 driver_C | 协议和 SDK 均给电机有符号 8 位、驱动有符号 16 位，步距 1 °C。保留两个通道，夹爪温度未确认 | 约 20.00 Hz/轴。超温标志不能代替数值 |
| 30 目标开度 mm | 实发 0x159 前 4 字节，goal_width_m | 有符号 32 位，1 µm，分开保存请求值、实际值和模式。零点设置帧不当作普通目标 | 按实际命令事件，无给定 Hz |
| 31–34、35 位置及开度误差 | 同步实发目标减实测，按六轴和开度分列 | rad 与 m。仅在坐标、符号、单位、命令有效区间确认后计算 | 取决于通过配对检查的有效行 |
| 辅助夹爪反馈 | 0x2A8 后 4 字节 | 第 4–5 字节有符号 16 位，旧协议写扭矩 0.001 N/m，SDK 写夹持力 mN，保留原值。第 6 字节为电压、温度、过流、传感器、驱动、使能、回零状态，第 7 字节待核模式 | 约 200.08 Hz。不能代替 XYZ 力 |
| 驱动器与故障 | 0x261–266 第 5 字节、0x2A1 | 低速位 0–7 依次为欠压、电机过热、过流、驱动过热、碰撞保护、驱动错误、使能、堵转。主控单列控制、状态、模式、示教、运动、轨迹及 16 位故障字。第 6–7 字节低速母线电流标称 1 mA，采样能力未确认 | 低速约 20 Hz，主控约 200.06 Hz。主控无异常不能覆盖单驱动异常 |
| 外力标签 | 独立参考仪器、称重和支撑区间 | 原任务基座系 N，单列参考来源、时钟、坐标变换和有效标记。无参考留空 | 未确认 |
| 统一时间、发送与接收 | session、boot、episode、segment、t_ns、tx_ns、grip_tx_ns、rx_first_ns、rx_last_ns、source_ns | 主机单调时钟，存储步距 1 ns，另留设备时钟及墙钟映射。按通道保存时间，标记过期、丢失、重复、故障、提交结果和时钟不确定度 | 每个事件。真实时钟分辨率、漂移与控制器采纳时刻未确认 |

**两个实测差异。** 协议写高速 5 ms、低速 100 ms，历史记录相应间隔约 10、50 ms。尚无证据将差异归因于某个固件或记录器。ROS 节点的 pub_rate 默认 200、诊断定时 2 Hz，feedback/joint_states 的 effort 来自 SDK torque，leader_joint_states 中臂速度和 effort 填零。不能把这些当成独立的电流、实发命令或全频状态记录。反馈有效性必须落实到各帧时间和实际更新。

## 机械描述核验

[关节原点、顺序、轴和限位](model/joints.tsv)列出每个局部坐标和经零位固定变换得到的基座系轴向。[惯量明细](model/inertia.tsv)按 kg、m、kg·m² 列出 11 个惯性项的质心、坐标方向、六个独立张量分量。模型 XML 已读，正定与主惯量三角关系逐项通过。这只能说明矩阵具备相应数学性质。

- world 到 base_link 为单位变换。六个转动关节 joint1–6 均绕各自局部 +Z 按右手方向，零位由 origin 的 xyz 和 rpy 定义。模型零位下依次约为 +Z、+Y、+Y、(0.9962,0,0.0872)、+Y、(0.9962,0,0.0872)。实物安装姿态、出厂零点、编码器偏置、各轴正负和实际关节允许范围仍待对照。
- 手册与模型的角度范围有差异。J1 手册 ±154°，模型约 ±150°。J2 为 0–195° 与 0–180°，J3 为 −175–0° 与 −170–0°，J4 为 ±127° 与 ±135°。J5、J6 两处约为 ±89.5°、±170°。只登记差异，不能据此设置现场边界。
- 本体模型基座和六连杆约 4.17655 kg，末端法兰 0.04 kg。手册本体 4.5 kg，构件覆盖范围与装机质量待核。夹爪基体 0.45 kg、两指各 0.025 kg，合 0.50 kg。描述中 link6 与 flange_link 重合，gripper_base 沿法兰 Z 偏移 4.5 mm，开度关节 0–0.1 m，两指 mimic 为 +0.5 和 −0.5，方向还受局部轴和坐标旋转影响。未据此假定传感器零宽或实际接触中心。
- 既有 640×480 RGB 九视角标定从 wrist_camera_color_optical_frame 映到 flange_link，旋转正交性和行列式通过。当前安装重复性、RGB 与深度对齐、手眼误差、夹爪接触 TCP、相机与支架及线材的质量、质心、惯性和现场外参均待确认。H 版夹爪 Xacro 没有这些相机部件。原机固定外部 RGB 与腕部相机视角不同。没有为实物补写任何惯量或将模具坐标直接当成 TCP。

下一步按[数据规范](acquisition.md)作同源复核。六轴加夹爪的字段保持命名通道，未确认的夹爪电机角、电流、速度、电压、温度不填零，暂不声明可直接构造与 OMX 同维的训练输入。
