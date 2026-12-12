# 电脑与 Jetson Orin NX 的离线直接前向

## 实际输入和执行路径

使用固定提交 [3926da3](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/infer_actuator.py#L297-L365) 的 OMX 直接前向函数，以及同一提交的 Transformer 源文件。电脑通过原始数据加载函数和 36 维特征函数构造输入，在每条记录起始处把八帧历史清零，逐帧推进。板端无须加载仿真器。每份权重均在反序列化前核对确切的发布 SHA-256，只把数值数组与归一化统计传到板端。板端禁用 pickle 加载。

| 组 | 检查点 | 测试文件数 | 帧数 |
|---|---|---:|---:|
| 六向接触与参考 | omx_force_sensor.pkl | 12 | 7,798 |
| 载荷与参考 | omx_weight_all_ema.pkl | 9 | 7,239 |

沿用原直接前向测量的参数读取方式。发布文件名含 EMA 的载荷权重使用其默认 params 树，未另选其内部 ema_params。桌面 GPU 复跑四组数组与 21 份已有直接前向参考逐值一致。[原始函数、清单、模型和特征摘要](provenance.json) · [各轨迹差异](per_task.tsv) · [逐轨迹数值文件哈希](trace_hashes.tsv)。

## 板端环境

现场为 Jetson Orin NX Engineering Reference Developer Kit Super，16 GB 内存级别、8 核、aarch64、Ubuntu 22.04.5、L4T R36.4.3、CUDA 12.6。使用已有的本机 Python 3.11.18 发行目录和板端可用的 ARM 依赖，复制到项目自己的 Python 基础目录和独立 venv。核实解释器及运行包都在新目录中。[28 份板端依赖](NX-packages.json)包括 JAX、jaxlib 及 CUDA 插件 0.5.3 和 Flax 0.10.2。桌面 RTX 5080 Laptop 使用已有 WSL 复现环境，JAX 0.6.2、Flax 0.10.7。未更改系统软件或其他项目的环境。

初次建立依赖清单时去掉了板端没有且运行闭包不需要的可选包。第一次完整推理在 XLA GEMM 自动调优阶段发生 RepeatBufferKernel / cudaErrorNoKernelImageForDevice，原始日志保留。后续只在板端离线进程设置 `--xla_gpu_autotune_level=0`，确认实际后端为 Orin GPU，并核验所有输出张量设备。没有回退到 CPU，也没有把该标志加入训练脚本。下表的默认指默认矩阵精度，包含上述板端兼容设置。

## 数值对照和时延

每台设备比较相同输入、相同模型、相同矩阵精度设置下的输出。最高矩阵精度为另一次诊断，仅在对应进程显式设置 `JAX_DEFAULT_MATMUL_PRECISION=highest`，数组输入仍为 float32。两端分开保存原始默认结果和诊断结果。

| 组别 | NX 矩阵设置 | P50 ms | P95 ms | P99 ms | 最大 ms | 力分量平均绝对差 N | 力分量最大绝对差 N |
|---|---|---:|---:|---:|---:|---:|---:|
| 外力 | 默认 | 8.14 | 8.61 | 8.83 | 9.70 | 4.58×10⁻⁴ | 0.007425 |
| 载荷 | 默认 | 8.11 | 8.57 | 8.76 | 13.49 | 1.38×10⁻⁴ | 0.116146 |
| 外力 | highest | 8.24 | 8.84 | 9.19 | 10.18 | 5.26×10⁻⁸ | 1.19×10⁻⁶ |
| 载荷 | highest | 8.32 | 8.83 | 9.18 | 9.96 | 1.80×10⁻⁸ | 5.72×10⁻⁶ |

默认设置的最大差出现在 400 g 抓放零基第 202 帧 Z 分量。两种设置的门控判定均无跨设备翻转，阈值为大于 0.5。统一精度明显缩小了本批跨设备差值。设备和软件版本也不同，不能据此把全部差异归于单一内核。输出一致性不代表模型估力准确率。

[完整对照](comparisons.tsv) · [桌面 CPU](desktop_CPU.json) · [桌面默认 GPU](desktop_GPU_default.json) · [桌面精度诊断](desktop_GPU_highest.json) · [NX 默认](NX_GPU_default.json) · [NX 精度诊断](NX_GPU_highest.json)。

### 复跑边界

使用[最终入口](../../../../prep96/nx/check_recordings.sh)启动另一独立进程，完整复算 15,037 帧。与板端上一轮 highest 对比，力、关节驱动代理、门控、工况输出的最大绝对差全部为零。[复跑记录](NX_repeat.json)中，400 g 抓放零基第 1 帧用时 21.9679 ms，是该轮唯一超过 17 ms 录制间隔的帧。没有删除该值。

时延从已有主机特征进入设备开始，包含历史推进、网络计算和四组输出回读。每组首次编译单列，不含现场采集、特征构建、通信、推理排队和控制执行。还没有通过端到端实时验收。未用 PiPER H 现场输入，也未输出实机控制动作。
