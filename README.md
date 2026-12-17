# NeuralActuator 原论文及跨平台实机复现

**2026-12-17 17:05 · PiPER H 路线 B 已在个人 RTX 5080 上完成。** 两组各 500 次微调，均已退出。与此前从头训练的终点相比，固定组和活动组六轴平均误差分别降低 79.54% 和 90.83%。与仅迁移未更新的初值相比，后续微调未带来稳定改善。没有恢复旧任务。[完整实验与复算](reports/piper5080-b/) · [视频核验](reports/piper5080-b/media_check.json) · [第 500 次对照](reports/piper5080-b/at_500/) · [每日记录](daily/2026-12-17-piper-b.md)

**2026-12-16 23:06 · 个人 RTX 5080 Laptop 上两组 PiPER H 空载训练均已暂停在第 500 轮。** 这是用户指定的暂停点，两组均未通过误差判据。训练进程已退出，保留恢复文件和暂停标记。没有自动续训计划。[暂停记录与模型结果](reports/piper5080-r2/) · [第 500 轮对照](reports/piper5080-r2/e000500/) · [七个评估窗口](reports/piper5080-r2/e000500/windows.md) · [每日记录](daily/2026-12-16-piper5080.md)。下文为第二平台采集历史。

**[空载数据集 v2](reports/dev2/piper-free-v2-20261216/)**　PiPER H 空载 v2 共 12 类、120 条，按整条轨迹划分 96/12/12。实采 3,285 秒，7,953,192 帧 CAN，含 55,470 帧腕部 RGB。59,243/59,245 个指令间隔配对通过。 所有动作已结束，未启动训练。下列旧记录保持原日期的实验范围。

**早先批次 · [空载数据集 v1](reports/dev2/piper-empty-v1-20261216/)**　空载实采 30 条，底座、腕部、六轴联动各 10 条。按轨迹固定划分 24/3/3，采集 429 秒，共 1,038,631 帧。6,760/6,760 个相邻指令间隔通过对齐，得到 6,490 组九帧历史及下一状态。未训练，无外力标签。

**早先记录 · 2026-12-16 18:29 · [PiPER H 首次空载动态试验](reports/dev2/piper-j1-20261216/)**　J1 单次 0° → +3° → 0°。峰值 2.923°，结束六轴均为 0°，夹爪未动作。220/220 相邻指令间隔能配对状态和电机反馈。暂不训练，不自动重试。

**2026-12-16 早先记录 · [PiPER H 电脑端被动实测](reports/dev2/piper-pc-20261216/)**　3 段共 150 秒，363,103 帧，主机 TX 增量为零。已核对反馈、时序和 H 版模型。无同源目标和外力参考，训练窗口为零，未执行运动。

以下按日期保留历史记录。第二平台 R2-F 已于 12 月 12 日因显存不足退出。D54 原版训练按用户决定结束。[当日交接](daily/2026-12-16.md) · [采集说明](reports/dev2/piper-pc-20261216/field.md)

**2026-12-12 · [R2-M 人工提前终止与 R2-F 空载链启动](reports/dev2/motor-stop-free-20261212/)**　motor 在零基 46400 轮完成测试后按用户指令停止，保留 26500 raw、31165 EMA 和两份 last。R2-F 先运行固定夹爪，再按原脚本串行执行活动夹爪。

**2026-12-12 · [R2-M 第 31165 轮与 26500、官方权重的 CPU 复算](reports/dev2/motor-31165-20261212/)**　31165 EMA 的 J3 分类全对，四轴平均误差 0.1510°。按作者默认 raw 口径，26500 分类全对。已记录 34500 轮后的退化与恢复。

**2026-12-11 晚间 · [第二平台独立复核](reports/dev2/dev2-20261211-pm/)**　原始 R2-M 持续运行。分列冻结模型与常规测试、原始早停和终点验收。已核对 H 版资料与历史记录，提供仅处理文件的工具和表 XIII 两套空表。

**2026-12-11 上午　[R2-M 三个检查点与 Table XI 复核](reports/dev2/motor-xi-20261211/)**　best_train 的 raw 与 EMA 均为 5,062/5,062，分类达到原表和官方发布水平。原始力阈值未通过，训练未停止。

**当前只进行原论文复现。** 五阶段验收和原始基线冻结后，等待用户单独确定后续研究方向。本分支使用第二开发平台原生 Linux 和本机 GPU。原作者仓库只读，历史 WSL 结果与本平台结果分别保存。

[五阶段路线](reports/dev2/reproduction/route.md) · [验收台账](reports/dev2/reproduction/acceptance.md) · [Table I–XV 与附录](reports/dev2/reproduction/tables.md) · [原始问题记录](reports/dev2/reproduction/issues.md) · [资料与公开实现](reports/dev2/reproduction/sources.md)

| 阶段 | 范围 | 已核实状态 |
|---|---|---|
| 一 | [原论文离线实验](reports/dev2/) | R0、R1 完成，R1-D 21 条完成。R2-W 首次 256 步更新显存失败，R2-M 人工提前终止，R2-F 显存不足退出。R3-R 保留，R4 只汇总原始复现 |
| 二 | [原设备实验与两套行为克隆](reports/dev2/reproduction/original-hardware.md) | 论文方法已梳理，完整示教、策略及硬件试次待核验 |
| 三 | [PiPER H 与电脑](reports/dev2/reproduction/piper.md) | [静态接收与模型检查](reports/dev2/piper-pc-20261216/)完成。已获取 v1 先导集与 [v2 空载 120 条](reports/dev2/piper-free-v2-20261216/)，负载和有物抓放仍未验证 |
| 四 | [PiPER H 与 Jetson Orin NX](reports/dev2/reproduction/piper.md) | 历史离线推理单列，本轮未接入，实机未验收 |
| 五 | [完整验收、文档与原始基线冻结](reports/dev2/reproduction/acceptance.md) | 未达到冻结条件 |

### 2026-12-10 第二平台

[当日复核](reports/dev2/review-20261210/) · [R2-M 训练和分类](reports/dev2/review-20261210/motor-400/) · [R2-W 每百轮与 CPU 回放](reports/dev2/review-20261210/weight-final/) · [异常全过程](reports/dev2/review-20261210/failure/) · [官方直接前向](reports/dev2/review-20261210/direct/) · [三栏实拍对照](reports/dev2/video/omx_camera.mp4) · [Linux 入口](native/) · [每日记录](daily/)

原 R2 队列因资源失败退出，不能重启或将其记录写成成功。独立 motor 为获准首次执行的单链，不会发起其他训练。本平台不重启失败载荷链。其他大训练移交 96 GB 服务器。后续没有每日计划任务，日志由实验输出事件驱动。[跟随程序核验](reports/dev2/review-20261210/route/)确认移除了 R3-I 路径。去重、改标签、改特征与独立选模材料只保留在[研究储备](reports/dev2/control/)，不参与当前训练或验收。不能自动执行任何实机阶段。

本仓库提供独立的复现脚本和实验记录。上游训练、评估与 NAD 数据取自 [Frank-ZY-Dou/Dynamics-Modeling 的固定版本](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator)。作者、论文和许可证归属见[上游项目](https://people.csail.mit.edu/frankzydou/projects/NeuralActuator/index.html)。

## WSL 历史进度

[第一阶段离线复现记录](reports/phase1/README.md) · [七组实测结果](reports/phase1/r1/README.md) · [实拍与仿真合集](reports/phase1/video/omx_camera.mp4) · [对照视频](reports/phase1/video/README.md) · [训练曲线和显存](reports/phase1/r2/README.md) · [按日期归档](daily/)

2026-12-10 已在 WSL2 的 RTX 5080 Laptop GPU 上完成 R0 和 R1。R2 由原始配置启动，尚未收敛。当前只进行离线实验。

## 历史 WSL2 操作说明（不用于本次原生任务）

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
