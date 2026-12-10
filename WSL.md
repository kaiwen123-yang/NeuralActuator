# WSL2 离线复现与实机交接

> 历史技术资料。当前范围以[五阶段原始复现路线](reports/dev2/reproduction/route.md)和[执行状态](CODEX_START.md)为准。本文早期涉及的其他研究方向、重划分和时序修正均暂停。实机内容不构成运行授权。

## 首次运行

从 Windows PowerShell 用 `wsl -l -v` 确认目标 Ubuntu 的版本为 2，再进入该发行版。WSL 中优先用 Linux 的主目录存放代码和运行数据。检查 Windows 侧 NVIDIA 驱动和 GPU 透传，勿在 WSL 内安装 Linux 显示驱动。可参考 [NVIDIA WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/)、[微软文件系统建议](https://learn.microsoft.com/en-us/windows/dev-environment/wsl-interop) 和 [JAX 安装说明](https://docs.jax.dev/en/latest/installation.html)。

在仓库根目录执行以下命令。已做过预检时可以直接执行第二行，all 自带预检。

```bash
bash run_wsl.sh check
bash run_wsl.sh all
```

前者读取 GPU、动态库和工具状态。后者会在 `~/research/NA-runs/.na-py310` 中创建或复用本项目专属 Python 3.10，优先用 Linux Conda，缺少 Conda 时尝试 python3.10 -m venv。首次联网安装作者依赖。默认 GPU 0。若自定义运行盘或 GPU，在每次运行前设置相同的环境变量。

```bash
export NA_RUNS_DIR="$HOME/research/NA-runs"
export NA_GPU=0
```

每次 R1 使用独立的 NA-R1-* 目录。上游 Git 独立检出，运行数据不写回本项目。原始数据、权重、原始 CAN 和未脱敏日志均不适合直接提交公开库。测试脚本不会推送、操作机械臂或切换系统驱动。

## R1 做了什么

1. 预检 Linux 下的 GPU、libcuda、libEGL、工具和独立 Python 环境。默认使用作者的 Python 3.10、JAX CUDA 12 和 MJX 配置。
2. 固定 3926da3，验证 485 个 CSV 的 Git 内容标识。清单来自较晚的 541a93a，两个版本的这些文件一致。核对原始划分，保留重复样本提示。
3. 安装上游 requirements，导出依赖环境，运行 pip check、合成数据自测及 JAX 同步矩阵计算。若默认后端是 CPU，脚本报错退出。
4. 下载相应检查点并先核验 SHA-256。运行 OMX 载荷、实测状态回放和六方向实验。all 再运行两组空载、受限工况及三种工况分类基线、SO-101 六任务和 Franka 离线实验。
5. 解析输出文件，排除 AVERAGE 等汇总行，核对任务数与有效数值。载荷实验前 100、300、600 步的七任务三轴 MAE 同时使用 NPZ 和 JSON 计算并交叉校验。六方向接触与无接触参考分开。force-only 输出单列。

| 相对运行目录路径 | 内容 |
|---|---|
| console.log、revision.txt、environment.txt、gpu.txt、gpu_check.txt | 调试信息、版本与实际运算记录 |
| raw_audit/summary.json | 全量内容核对，local_files_hashed 应为 485 |
| upstream/NeuralActuator/outputs | 各原始 JSON、轨迹 NPZ、实测状态回放 |
| weight_metrics/extra_metrics.csv | 每任务窗口、完整轨迹及仅带载的竖直力误差 |
| R1_summary.json | 通过脚本核验后生成。core 为 2 组 21 行，all 为 7 组 46 行，按任务行计而非独立真实采集次数 |

对照论文和 README 时保留各自统计口径。论文表 V 的七任务 100 步三轴均值为 0.12 N，公开 EMA 的带载任务全程竖直分量均值为 0.310 N。两者均不能替代稳定持物片段的误差。按[手册](NeuralActuator_PiPER_H.md)第 3、4 节逐表记录实测差异。

## 复查和重训

用终端打印的本次目录替换下一段的占位符。若需要 R2，保留该目录和专用 Python 环境。每次 train 开一个新工作树，不会覆盖 R1。

```bash
R1="$HOME/research/NA-runs/NA-R1-实际目录名"
bash run_wsl.sh train "$R1" weight
```

其他可选链分别为 sensor、free、motor、so101、franka。扩展链为 subsets、so101_extended。16 GB 显卡建议先单链。每条链结束后用该目录中的作者评估脚本显式传入生成的检查点路径，另存自训结果。上游使用测试集早停等规则，原样线保留，严格盲测另建对照。按日记录输入、版本、耗时、失败、证据和下一步。R1 结束不等于 R2、消融和原机 BC 已完成。

## 常见中断

- 缺少 /dev/dxg 或 nvidia-smi 时，先核对 WSL 版本、Windows 驱动和 GPU 映射。入口会尝试 /usr/lib/wsl/lib。缺少 libEGL.so.1 时，检查 Ubuntu 的 libegl1 和 WSL 图形环境，无需为此刷机械臂固件。
- 无 Conda 时需要含 venv 的 Python 3.10。已装其他 Python 版本可选用 WSL 内的 Conda 创建专用环境，不要改系统 Python。上游没有完整锁版本，保留安装日志和首个错误，兼容修复在独立环境或副本中对照。
- 下载错误或摘要不符时，保留目录和报错，核对上游版本与网络。不要跳过哈希或反序列化未知权重。重新启动会创建新目录并重新下载。只有汇总出错时，可以在专用环境激活后单独运行 `python check_r1.py "$R1" all`，无需重训。
- 如要长时间运行，可使用已有 tmux 会话，保持 Windows 主机不休眠。脚本不设置训练墙钟截止时间。

## 接上实机之前

先整理离线对照结果和未完成列表，明确区分复算、重训与方法重建。连接 PiPER H 后先确认实际固件、供电、负载与当前状态，检查 USB-CAN 适配器能否被所用 Linux 识别。WSL 中 GPU 可用不代表 SocketCAN 和 USB 透传可用。可用已有原生 Linux 控制环境进行第二阶段。

只读程序必须单独运行。先检查总线和其他控制源，采集原始反馈、真实发送时标与数据新鲜度。未确认电流符号、通信状态和保护条件前不进入运动控制。单独的接收程序不会停止其他控制器。研究手册第 5、6 节给出 PC 与 NX 的独立验证顺序。
