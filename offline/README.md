# 第一阶段工具与复查

所有命令在 WSL2 的本仓库根目录执行。首次实验按 [WSL.md](../WSL.md) 先运行 `bash run_wsl.sh check`、再运行 `bash run_wsl.sh all`。原版训练和评估使用独立的 Python 3.10。用户仓库仅发布复现工具与脱敏产物。固定上游 checkout 使用单独目录，禁止向上游推送。

## 现有运行

```bash
cd "$HOME/research/NeuralActuator"
BASE="$HOME/research/NA-runs"
R1="$BASE/NA-R1-fs5CvLBA"
S="$R1/upstream/NeuralActuator"
P="$BASE/.na-py310/bin/python"
Q="$R1/queue-8GpnG5wv"
export XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1
tmux has-session -t na-r2-fs5
cat "$Q/events.tsv"
tail -c 1200 "$Q/weight.log"
```

原始运行保留 `records/{host-check.log,resources.log,all.log,gpu-all.csv,benchmark.log}`、R1 的 `console.log`、`raw_audit`、`weight_metrics`、`gpu_check.txt`、`environment.txt`、`egl-probe.json` 和上游的 `outputs`。训练记录为相应 NA-R2 目录的 `train.log`、`code/NeuralActuator/outputs/logs_*/run_*` 及队列目录内的日志和 GPU 采样。所有大文件均不入库。

## 无需重训的复查

以下命令默认写入新结果目录，保留已提交快照。采集上游 Git 树和权重元数据用已登录的 gh。系统 Python 只读调用已有 PyYAML、BeautifulSoup 解析公开资料，依赖也可装在独立工具环境。

```bash
D="$(mktemp -d "$BASE/recheck-XXXXXXXX")"
python3 -B offline/prepare.py "$R1"
python3 -B offline/inventory.py "$R1" "$D/r0"
"$P" -B check_r1.py "$R1" all
"$P" -B offline/metrics.py "$R1" "$D/r1"
"$P" -B offline/test_metrics.py "$R1"
mkdir -p "$D/r1/official"
cp "$S"/outputs/*.json "$D/r1/official/"
cp reports/phase1/r1/latency.json "$D/r1/"
python3 -B offline/compare.py "$BASE/records/arxiv-v2.html" "$D/r1"
diff -u reports/phase1/r1/tasks.tsv "$D/r1/tasks.tsv"
python3 -B offline/verify_remote.py
```

`prepare.py` 只在缺失时下载参考文件和额外四份权重。已有文件摘要不符会失败。核对七份主权重应使用原版 R1 路径。独立重测时延需在无训练进程占用 GPU 时执行 `"$P" -B offline/benchmark.py "$R1" "$D/r1"`，保存新的 3,000 条计时样本，不混入旧结果。EGL 可用 `"$P" -B offline/egl_probe.py "$R1"` 验证。

## 图表和视频

当前机器的 Matplotlib 3.10.9 和绘图附加库装在独立的 `tools/post`。FFmpeg 4.4.2 及所需共享库仅解包到 `tools/local`，也可直接使用已有 FFmpeg、ffprobe。中文字体由 `NA_FONT` 指定，默认读取 Windows 的 msyh.ttc。只在后处理子环境设置以下路径。

```bash
(
  export PATH="$BASE/tools/local/usr/bin:$PATH"
  export LD_LIBRARY_PATH="$BASE/tools/local/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
  export PYTHONPATH="$BASE/tools/post" MPLCONFIGDIR="$BASE/tools/mplconfig"
  export LP_NUM_THREADS=6
  "$P" -B offline/figures.py "$S" "$D/figures"
  "$P" -B offline/video.py "$S" "$D/video"
  "$P" -B offline/progress.py "$Q" weight weight_all "$D/r2"
)
```

`video.py` 用作者的场景读取、关节映射和箭头绘制函数，按 CSV 时间戳重放。传入末参数 `preview` 只取预览帧，`verify` 只核验已生成的视频。原始 JSON 可能记录无监督模型的力头数值。整理后的计分表不将它们用作力估计结果。

## 训练与恢复

本次通过一次性命令 `bash offline/serial.sh "$R1"` 运行，当前运行时不要重复启动。该脚本对同一 R1 目录加锁，每条链只创建一次，按 [训练清单](../reports/phase1/r2/README.md) 串行执行。每条链结束后才由 `eval_chain.py` 复查实际生成的 SHA，分别运行作者评估器，写入链目录下的新 `evaluated-*`，不覆盖 R1。若单独重做已完成链的评估，调用 `"$P" -B offline/eval_chain.py "$R2" weight`，其中 R2 指该链实际运行目录。

若中断，先核查 tmux、事件文件、最近一条日志与存储空间。该版本的参数快照不包含完整优化器和随机采样器状态，不能把从中间权重加载说成逐步等价续训。保留失败目录与日志，原样重跑失败链可用 `bash run_wsl.sh train "$R1" weight` 新建工作树。未运行链可以显式列给 `offline/serial.sh`。切勿在同一张卡同时执行恢复和已有训练。不要通过缩短训练或跳过核验解决资源问题。

每日档案随实验工作提交到 [daily](../daily/)，不使用定时任务。

## 相机对照和独立实验准备

在视频工具和共享库已加入环境的子进程内，运行以下命令。只下载同名的九个测试录像，并校验 CSV 与视频标识。相机时钟与遥测时钟各自保留，视觉进度映射不参与定量评分。

```bash
python3 -B offline/camera_sources.py "$R1" "$D/video/camera_sources.json"
"$P" -B offline/camera.py "$R1" "$D/video" "$D/video"
```

[独立对照的划分和验证](../reports/phase1/control/README.md)与原线物理隔离。R2 完成前不运行独立对照训练。

## 同一次离线实验的后续处理

`journal.py` 通过 Linux inotify 接收现有训练日志的写入事件，以进程文件描述符确认对应运行是否结束。没有日历、计时唤醒或常驻系统服务。新工作日出现第一条真实轮次记录时写入当日文件，实验链完成、评估完成或异常退出时追加结果。已存在的人工记录保留。输出只写入本次运行目录、daily 和 reports/phase1/results。允许发布的文件限本实验生成的指标、图和脱敏说明。工作区有其他变动、远端前进或发布失败时，保留运行区 receipts 下的回执和失败信息，绝不重置或强推。

R2 每链通过后，`eval_chain.py` 复核模型摘要，再由 `journal.py` 整理对应表格和训练曲线。`remaining.py` 只有在原始八条链全部按顺序训练和评估完毕、进程返回 0 时才接续使用 GPU。它按以下顺序推进。

1. R3-R 使用不带 EMA 的 OMX 载荷权重、抓放子集和 SO-101 十任务的发布权重。对应固定版有完整评估配置。SO-101 残差缺专用配置与已核实的系数，不能用直接预测配方代替。
2. R3-I 使用独立输入树训练六条主链，从第一次更新起仅用训练与验证数据。训练树配置保留上游字段名，所有内部 test 字段都指向验证输入。6 条链共 12 个阶段的权重和摘要冻结后，才进入单独计分树。原版与独立版按相同的 7 个模型位置、46 个任务和适用窗口核对。最后的 OMX 载荷模型固定取 ft2 的 EMA，其余主项均取 raw。原版工况按发布说明取 best_train，独立工况按验证轨迹选择。
3. R4 的 `final_tables.py` 要求每条任务有三组真实输出，逐项检查窗口数和长度并计算差值。在缺数据、精确配方或设备的项目上保留缺口。最终表未生成前，以[进度页](../reports/phase1/README.md)及有日期的实际产物为准。此流程没有实机步骤。

当前运行在同一 tmux 实验会话中。检查可用 `tmux list-windows -t na-r2-fs5`、`cat "$Q/events.tsv"` 与 `tail -c 1600 "$R1/artifacts-current.log"`。结果处理只读附着到本次训练的 shell PID，不能脱离活动任务重新执行旧 PID。若原链异常结束，后续实验不会启动。检查代码可运行以下命令，不会启动第二份训练。

```bash
"$P" -B offline/remaining.py "$Q" "$BASE/controls-v1" check
"$P" -B offline/test_journal.py
"$P" -B offline/test_stages.py
```

本地测试覆盖启动顺序、失败退出、隔离目录、时间切片、特征一致性、报表缺行拒绝、文件筛选和临时 Git 仓库提交。报表测试仅在临时目录中生成可识别的合成输入，测试产物不发布。后续各链的实际性能与稳定性仍以运行完成后的日志为准。
