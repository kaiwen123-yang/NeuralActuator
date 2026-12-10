# 第一阶段离线工具

当前在第二开发平台原生 Linux 运行。请先读 [native 入口](../native/README.md)与[项目范围](../reports/dev2/reproduction/route.md)。旧 WSL 环境的结果和调用记录留在 [原有历史](https://github.com/kaiwen123-yang/NeuralActuator/blob/a25f8737a87924de18b58d609f067615f2fb14b3/offline/README.md)，不能当作本机结果或重复启动依据。

## 当前依赖和边界

- serial.sh 记录原八链顺序。eval_chain.py 按实际生成文件和父 SHA 执行逐链评估。原八链在 R2-W 失败时已停止。获准的独立 R2-M 仅由 [单链入口](../native/motor/offline/serial.sh)执行。不要重复启动。
- remaining.py 无单独的直接执行入口。仅原完整八链通过时才可由原生跟随器调用。先核对全部配置、父参数和选模，再评估 R3-R 三个附加发布模型。final_tables.py 不读取修正数据或独立结果。原 R4 的依据仅为原文、发布版、R1、R2、R3-R 和其他原始复现的说明。
- control.py、test_control.py、此前的补丁和预检均标为后续研究储备。当前不运行、不同步到原版、也不作为后续阶段前置。训练日志事件仅用于本次实际工作记录。无定时任务。
- native/follow.py --test 使用临时合成数据，检查未完成、异常退出、顺序错误和缺失窗口。模拟路径成功不等于完成任何真实实验。

## 以下是旧 WSL 命令的历史参考

下文涉及旧环境、工具路径、测试和结果比对的命令仅用于溯源。当前运行使用上方 native 入口，不向主分支发布。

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

## 实拍辅助展示

camera_sources.py 检查对应九段视频与公开 CSV 内容标识，camera.py 并排显示原片、关节记录和预测。仅按归一化进度排列，不从相机画面推断时延。结果见[第二平台视频](../reports/dev2/video/)。
