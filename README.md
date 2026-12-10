# NeuralActuator 复现与 PiPER H 实验

**[第二开发平台 · 原生 Linux 复现进度](reports/dev2/README.md)**　2026-12-10 已用 RTX 3060 Laptop 6 GiB 完成 R0 和 R1，R2 单进程训练中。全部实验在离线数据上执行。历史 WSL 结果和原始启动脚本保留在下方。

[本轮实拍与预测对照](reports/dev2/video/omx_camera.mp4) · [七组实算](reports/dev2/r1/) · [训练曲线与主机内存事件](reports/dev2/r2/) · [原生 Linux 入口](native/) · [每日记录](daily/)

本仓库提供独立的复现脚本和实验记录。上游训练、评估与 NAD 数据取自 [Frank-ZY-Dou/Dynamics-Modeling 的固定版本](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator)。作者、论文和许可证归属见[上游项目](https://people.csail.mit.edu/frankzydou/projects/NeuralActuator/index.html)。

## WSL 历史进度

[第一阶段离线复现记录](reports/phase1/README.md) · [七组实测结果](reports/phase1/r1/README.md) · [实拍与仿真合集](reports/phase1/video/omx_camera.mp4) · [对照视频](reports/phase1/video/README.md) · [训练曲线和显存](reports/phase1/r2/README.md) · [按日期归档](daily/)

2026-12-10 已在 WSL2 的 RTX 5080 Laptop GPU 上完成 R0 和 R1。R2 由原始配置启动，尚未收敛。当前只进行离线实验。

## 从 WSL2 启动

打开 WSL2 的 Ubuntu 终端，准备 Git、curl、Python 3、Conda 或 Python 3.10 venv、可用的 NVIDIA GPU 和 EGL。首次运行需要联网下载依赖、公开数据和权重。无需接机械臂、相机或 CAN。已经克隆本库时，从仓库根目录执行最后一行即可。

```bash
mkdir -p "$HOME/research"
cd "$HOME/research"
git clone https://github.com/kaiwen123-yang/NeuralActuator.git
cd NeuralActuator
bash run_wsl.sh all
```

- 只检查 WSL 主机可运行 `bash run_wsl.sh check`。这一步不创建环境、不下载训练集。
- 只跑 OMX 载荷、单条实测状态回放及六方向接触可用 `bash run_wsl.sh core`。默认推荐直接运行 `all`，涵盖 core，避免重复下载。
- `all` 完成七个公开权重的评估和输出核验。终端打印本次目录，首先查看该目录的 `R1_summary.json` 和 `weight_metrics/extra_metrics.csv`。R2 自训单独启动，避免首次测试就长时间占用显卡。

## WSL 历史实验与入口

| 代号 | 目标 | 当前证据 |
|---|---|---|
| R0 | 核对论文与数据 | [完整审计](reports/phase1/r0/README.md)实读并核验 485 个 CSV，474 个不同内容对象。[载荷切片](audit/payload_windows.csv)与[六方向配对](audit/direction_pairs.csv)可独立复算 |
| R1 | 原始发布权重复算 | [7 组 46 条已复算](reports/phase1/r1/README.md)，输出及窗口已交叉检查 |
| R2 | 官方配置从头训练与微调 | [首条训练链已启动](reports/phase1/r2/README.md)，按依赖串行 |
| R3、R4 | 基线、消融及逐表复核 | [逐表进度和缺项](reports/phase1/README.md)，完整结论待自训与对照 |
| P0–P5 | 连接电脑，先监听再训练，最后比较抓取控制 | [CAN 只读程序](piper_rx.py)已做合成输入测试，尚无真机数据 |
| N0–N5 | NX 回放、旁路与独立控制 | 规划阶段 |

[完整研究手册](NeuralActuator_PiPER_H.md) · [给本地 Codex 的启动词](CODEX_START.md) · [每日实验记录](daily/) · [论文全文](https://arxiv.org/html/2607.11734v2) · [预训练权重](https://huggingface.co/frankzydou/NeuralActuator)

原论文、作者发布版、本机复算和迁移实验分别记录。R1 的输出核验只说明文件与指标计算一致，后续还要核对论文表格与作者发布结果。原机 BC 代码、100 g 示教等未在核查的公开版本中找到。PiPER H 需要专属数据、动力学模型和重新训练，不能直接用 OMX 权重控制机械臂。
