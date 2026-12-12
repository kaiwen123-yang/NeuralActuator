# 第二开发平台 · 原设备、示教、测力计和 PiPER H 离线核对

本次仅使用已有文件和隔离环境。原始数据与派生数组留在第二平台。未启动 ROS 节点、打开设备、运行遥操作脚本或连接机械臂。[原设备与资料清单](interfaces/inventory.tsv)中的实物状态均保留为未知。版本与统计见[核查摘要](stage01/readiness.json)。

## 原设备和采集接口

按作者 [OMX 采集说明](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/teleop/omx/README.md)核对了同构主从 OpenManipulator-X、每臂五个 XM430-W350 以及 U2D2 对接需求。设备是否到位、接口板实际版本、工具、称重和参考仪表均需现场确认。[固定源文件清单](stage01/sources.tsv)记录了各文件摘要。MuJoCo 加载原场景，6 个广义位置、5 个控制输入，静态前向得到有限结果。这不能代替物理标定。

第二平台为 ROS 2 Humble 环境，作者采集代码依赖 ROS 1 和 soft_hand_control，并且在模块导入时初始化节点。本次没有导入整个遥操作程序。在独立的 acquisition 环境中安装了 pyserial、Dynamixel SDK、rosbags 等离线检查依赖。[消息核验](wire/wire.json)对 5 份作者消息定义进行 ROS 1 编解码往返。MotorMonitorNoLength 使用 9 个载荷测试 CSV 的 7,248 行，按原相对时间构造序列化测试时间。其余四类使用不发送的内存夹具。未验证 ROS 主站、实际发送时刻、串口或通信硬件。

按 Git 内容对象逐一核实 [350 条 OMX 原始路径](stage01/omx_inventory.tsv)，共 35 组，318,692 行。空载 100、六向与参考 120、载荷 90、工况 40。使用第二平台独立实现的 OMX 特征函数重建 21 个测试文件的 15,037 个 36 维输入，与工作站和 NX 使用的数组逐值一致。直接前向的每份文件少用最后一行，因此 9 份载荷输入为 7,239 帧。

## 行为克隆准备

[90 份载荷记录](stage01/bc_coverage.tsv)共 74,841 行，检查命令列、反馈列、缺失、时间单调性和文件身份。没有识别出 100 g 专家示教，不能证明这些 NAD 轨迹就是表 XIII 示教。记录的目标不能直接证明控制器已经在预测前获得同一时刻的专家命令。

使用[个人平台的附录 F 接口](https://github.com/kaiwen123-yang/NeuralActuator/blob/c8d1754ba97da1d61a755badc60522d15a7858b1/personal/bc/appendix_f.py)及公开载荷模型的直接前向结果，在原测试划分内逐文件检查了 [7,176 对八帧窗口](stage01/bc_window_checks.tsv)。纯位置组为 8×5，增加力输入后为 8×8，记录目标为 5 维。严禁把这些测试窗口并入训练集。没有训练 BC，没有实机结果。[原设备](templates/OMX.tsv)和[PiPER H 电脑端](templates/PIPER_H_PC.tsv)的试次表均为空，未自动套用负载，见[模板核对](templates/verification.json)。

## 两类仪表

- 对六轴参考传感器，仅从固定源码提取文本解析、偏置换算和记录坐标变换函数。用六种带符号的合成输入逐轴核对，另拒绝一条缺字段数据。详见[合成结果](stage01/six_axis_synthetic.tsv)。现场仪表的零点、安装轴向与时钟关系仍待确认。
- 单轴测力计按[论文表 VI](https://arxiv.org/html/2607.11734v2#S4.T6)拆成正面和上方各三种高度，100、300、600 步各设一格。[18 个空位](gauge/table_vi.tsv)均标为 unrun。[离线程序](../../../../prep96/dev2/gauge_files.py)检查独立数据行的完整性、单位、极性、同步与证据摘要格式。通过品类、短记录和 72 个异常用例，见[自检](gauge/gauge_checks.json)。完整的标量字段与三位小数依照作者默认读数格式。采集时仍需确认实际仪表格式、单位、校准、安装方向、同源数据和配套检查点。
- 原评估程序的固定窗 Force 取三分量平均，全程时另有 front 对 X、top 对 Z 的分支。保留两种口径，不能把全程值填入固定窗，也不能把单轴读数标为独立三轴真值。

## PiPER H 的准备边界

[OMX 36 维到 PiPER H 的语义映射](interfaces/signal_map.tsv)留出了额外关节、夹爪和状态，未拼接成虚构训练向量。复查了六转动关节、三固定关系、三移动关系及两个夹指的联动，12 条关节关系与 11 份惯量是不同计数。见[模型来源](piper/sources.json)、[关节](piper/joints.tsv)、[惯量](piper/inertia.tsv)。控制器版本与相机信息都是存档信息，未在线核实当前物理状态。

[历史复核](piper/audit.json)覆盖 50 段示教、33,360 帧和另外 23 份文件中的 2,978,353 条总线记录。历史六轴位置和夹爪开度约 200 Hz，电流与速度约 100 Hz，电压与温度约 20 Hz。每通道速率见[归档统计](piper/can-streams.tsv)。50 段示教缺同段实发命令，可检查 26,381 个纯状态窗口，满足完整执行器训练条件的窗口为 0。其他记录中的 53,742 条关节及 158 条夹爪命令虽已逐项核对，不能跨轨迹拼接补齐。

[采集表](templates/collection.tsv) · [元数据](templates/metadata.template.json) · [帧字段](templates/frame.template.json) · [22 项接口测试和复查状态](interfaces/offline_checks.json)。

## 独立训练现场

第二平台旧 F1 在完成 2,000 个训练事件后切窗时申请 5,255,222,936 字节显存失败，退出 1。原始日志和权重仍在原位。未重启 F1、F2 或工况训练。第二平台的系统 NVML 与内核版本不一致，项目已有的私有兼容入口可以正常查询显卡。本次没有改变驱动、原环境或训练工作树。
