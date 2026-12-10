# R0 · 第二开发平台环境与输入核验

> 当前按原始数据与标签运行。下文中提及的修正方案已转为[研究储备](../control/)，不执行。

2026-12-10，北京时间。R0 检查运行环境、代码、数据和预训练权重来源。该目录只记录第二开发平台。已有 WSL 的 RTX 5080 记录保留在独立的 [phase1](../../phase1/) 目录。

## 计算环境

独立 venv 使用 Python 3.10.12。主机为 Ubuntu 22.04.5 LTS，i7-12700H，14 个物理核、20 个逻辑核，内存 15,714 MiB，用户 cgroup 没有额外内存上限。原生 Linux 无 WSL 内存配置。MJX 自检时文件系统剩余 190.8 GiB。GPU 为 RTX 3060 Laptop，显存 6,144 MiB。首次恢复设备查询时仅余 582 MiB。一次 768 MiB CUDA 分配和即时释放成功，此后预检可用 1,350 MiB。显存会动态变化，未终止其他进程。

系统 CUDA Toolkit 为 13.2.78。内核驱动 580.178.04 提供 CUDA 13.0 驱动 API，JAX 使用 venv 的 CUDA 12 插件。只为 TensorBoard 的 SummaryWriter 引入 CPU 版 PyTorch。训练、滚动仿真和网络计时均由 JAX 执行。独立安装的后处理工具只在绘图和表格解析时加载。

- [运行探针](probe.json)记录 JAX 0.6.2、MuJoCo 和 MJX 3.17.0。同步 64×64 全 1 矩阵乘法返回 64。按作者 OMX 载荷模型的步长与求解设置，MJX 在 GPU 上推进 0.00425 秒，关节位置有限。
- [EGL 验证](egl-probe.json)在 NVIDIA 渲染器生成 384×240 非空图像。Warp 扩展没有安装，所用后端是 MJX。保存了网格共面警告和 XLA 搜索范围提示。
- [依赖清单](venv.txt)通过 pip check。JAX 预分配关闭，GPU 0 单进程。整卡占用包含其他应用，训练进程另行采样。

## 来源和实现

[源码固定提交](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator)和[发布核验版本](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator)在本次选定的 643 个路径中，642 项 Git 内容一致，差异为 render_rollout.py。原生运行使用前者。作者仓库的推送地址设为 DISABLED。

[逐文件对象](source.tsv)涵盖训练与评估程序、模型、机器人资源、配置、脚本和数据。[源码结构](symbols.tsv)记录 16 个 Python 文件中 198 个函数和类的行号、调用和语法树摘要。检查包括所有 Python 文件解析编译、Bash 语法、XML 关节及执行器、配置父权重和划分。部分模型类只有实现，没有逐行对应的论文运行配方。

- OMX 为 36 维，SO-101 为 42 维并采用负载寄存器，Franka 为 52 维。指定配置的 8 帧历史和当前帧进入 Transformer，四层、四头、隐藏维 192。接触门值乘原始三轴力得到最终力。各任务监督项不同，未监督的输出头不计为已验证指标。
- [全部加载器对照](feature_check.tsv)用三种平台的主配置，逐文件执行固定源码中的训练加载器、评估加载器与 NumPy 特征函数。OMX 318,692 行、SO-101 65,916 行、Franka 裁剪后 14,639 行。按相对容差 1e−5、绝对容差 1e−6 比较，共 399,247 行特征和同一行力值均通过。[汇总](feature_check.json)保留最大差值。这项检查没有消除训练切窗造成的时序差异。
- 原版训练使用当前遥测与下一帧位置和力，评估使用下一帧位置与当前力。OMX、SO-101 和 Franka 的原仿真分别使用配置步长和子步数，碰撞关闭。原版测试参与选模及早停。独立对照单独生成补丁和训练目录。

## 数据边界

[CSV 逐文件清单](csv.tsv)为 485 个路径、474 个内容对象、417,146 行。无时间戳倒序或重复，也没有列宽异常。原始数据的无效力标记仍按上游规则处理。[训练依赖和划分](training.tsv)记录 16 项配置。Franka 的 200 g 训练 007 和测试 006 内容一致，30 个验证输入均与训练输入重合。其命令代理使用未来第 5 帧位置乘 1.03。独立对照会移除这些泄漏，原版保持不变。

七条载荷轨迹前 100、300、600 步分别有 300/700、993/2100、3027/4200 帧带载。四条抓放前 100 步都没有带载标签。评估要分别列全程、带载帧和连续低速带载帧，后者也不能代替独立的离桌测量。详见[原始核验](raw_audit.json)、[分任务计数](tasks.tsv)和[数据汇总](inventory.json)。

## 首次失败和恢复

原始 run_wsl.sh check 要求 /dev/dxg，在原生 Linux 退出 1。原生副本验证 NVIDIA 字符设备和 cuInit。第一次 nvidia-smi 报 NVML 与内核版本不符，cuInit 返回 804。清除搜索路径仍失败，确认系统用户库为 580.196.07。对照内核，仅下载 NVIDIA 仓库同版本的四个包，复核包摘要后解包进实验目录。局部加载后 cuInit 返回 0。系统驱动和 CUDA 保持原状，未重启。系统进程仍可能遇到原版本冲突。

两份权重传输曾发生 TLS 或 HTTP/2 断开。重试并核对发布字节数和 SHA-256，11 份均通过。额外下载的未完成副本没有参与计算。保留本地运行日志，公开仓库只含脱敏结果及[独立入口差异](../../../native/linux.patch)。

## 早停提示与实际判断的差异

固定版 [OMX 训练第 2345–2353 行](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L2345-L2353)按各任务的 Force 判断力阈值。[成功时的第 2383 行](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L2378-L2384)把它写成了 forceZ。[评估第 709–732 行](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/evaluate_actuator.py#L709-L732)中，带 front 或 top 的测力计任务有专门的主轴规则，当前九条载荷任务的 ForceAxis 都是 ALL。

把 weight_all 首训设定的 0.25 N 阈值单独用于本机 R1 的发布权重输出，按代码的三轴分量均值 9/9 通过，按提示所指 Fz 为 5/9。抓放 200、400、500 g 和举持 400 g 的判断不同。例如，500 g 抓放的两项分别为 0.12686 和 0.38059 N。该检查只解释一个判断条件，不证明任何训练轮次应当早停。R2 仍运行原始实现，同时报告 Fz。[逐条对照](force_criterion.tsv) · [复查脚本](../../../native/criterion.py)
