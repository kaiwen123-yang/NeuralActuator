# 个人电脑离线入口

本目录在个人分支独立工作，和旧队列没有启动关系。保留 3926da3 原始训练和评估文件，只在新目录保存结果。复查已生成数据请先看 [汇总](../reports/personal/README.md)、[只读核验](../reports/personal/crosscheck/README.md) 和 [执行日记](../daily/2026-12-11-personal.md)。

## 输入与历史证据

WSL 的项目目录为 NeuralActuator-personal，同级 NA-runs 沿用个人电脑原来的 Python 3.10.22 环境及已验证资产。程序使用同级目录，不要求把权重和轨迹复制到 Git。下面的命令从项目根启动，先检查提交，再按需要选择单项。不要把一次性的运行命令连成新训练队列。

```bash
BASE=$(realpath ../NA-runs)
R=$BASE/NA-R1-fs5CvLBA
U=$R/upstream/NeuralActuator
P=$BASE/personal-20261211
PY=$BASE/.na-py310/bin/python
OUT=reports/personal
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
test "$(git -C "$U" rev-parse HEAD)" = 3926da3d8631fbe7d7f42ac6f6d116608a001d03
"$PY" -B personal/verify_delivery.py
```

只读核验可在不持有大型模型的主机用 Python 标准库运行。原件不可访问时不通过正式验收。远端采集由 git fetch origin 更新跟踪引用，审核程序本身不调用 SSH、fetch、pull 或任何训练脚本。

```bash
git fetch origin
"$PY" -B personal/crosscheck/audit.py
"$PY" -B personal/crosscheck/test_audit.py
```

当前预期审核退出 1，表示证据尚未齐备。退出 2 表示入口或格式错误。详细参数、各平台提交格式与原件核验见[程序说明](../reports/personal/crosscheck/README.md)。若同一分支有后续提交，报告中的 refs 仍固定到采样时刻。用 --pin 可以对已保存的提交复查。

## 只评估与独立诊断

下列代码作为未来需要重跑时的独立调用示例。当前已算完，无需再跑。每个例子写入全新的私有工作区。release_eval.py 不会调用 remaining.stages、serial.sh 或发布程序。启动时对 11 份权重与已下载的发布清单交叉核验，读取三个官方 CLI，拒绝旧目录与被改写的配置。不要以 python -O 跳过断言。

```bash
N=$(mktemp -d "$BASE/personal-check.XXXXXXXX")
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl
"$PY" -B personal/release_eval.py "$R" "$N/r3r" "$N/report"
"$PY" -B personal/parameter_tracks.py "$R" "$N/ema" "$N/track-report"
"$PY" -B personal/gradient.py "$R" "$N/gradient"
```

- **release_eval.py**　只执行三组预先固定的发布权重。模型配置、环境、命令与哈希保存在每项记录中。
- **parameter_tracks.py**　原发布的两个文件都包含内部 EMA。确认四组参数不同后，各额外评估内部 EMA。不会把结果写入 R1 或 R3-R。
- **gradient.py**　独立提取原函数，原地不改作者文件，控制量注入零值求导变量，单样本五个窗口，无优化器步骤。
- **snapshots.py**　只读回放指定的失败运行，依赖项目中的 internal_ema.yaml 与第二平台的控制对照表。保持历史模型哈希和 CPU x64。只读评分脚本的实际输入布局见日记。
- **architecture.py、materials.py、parquet_audit.py**　核模型形状、原始数据和计时。Parquet 额外使用 DuckDB 1.4.4 和 curl，固定 NAD 对象并验 LFS。
- **baselines/**　表 VII、XI、图 10、13 的[运行说明](../reports/personal/baselines/README.md)。**bc/**　表 XIII、附录 C/F 的[核查步骤](../reports/personal/bc/README.md)。接口测试不能记为原文实机成绩。

## 重建报告

在隔离工作副本中运行。材料审查和统计脚本会重新生成自己的表格。上线前用工作副本对比差异。报告自身包含所有图表和筛选代码，证据链接需访问项目仓库。

```bash
git archive 6df2d40531f4d9c026278d41e310aae8cc06c50e native offline daily reports/dev2 | tar xf - -C "$P"
mkdir -p "$P/s-420845f"
git archive 420845f3234b58c5c3e0deb7f6d9e1e5a6cd3b37 reports/server96 | tar xf - -C "$P/s-420845f"
"$PY" -B personal/compare_runs.py "$R" "$P"
"$PY" -B personal/third_platform.py "$P"
"$PY" -B personal/paper_cells.py "$BASE/records"
"$PY" -B personal/report.py "$P"
"$PY" -B personal/verify_delivery.py
```

compare_runs.py 需要原始 r3r 和 ema 文件。只需查看页面或逐格明细时，直接打开 index.html、matrix.tsv、cells.tsv，无需安装 Python。report.py 校验输入是否匹配审核快照中的提交对象，避免以过期的 dev2 抽样冒充另一份提交。历史报告可在独立副本中使用其固定 refs 和相同的原始证据。check_html.py 支持通过 --chrome 指定已安装 Chromium 浏览器，运行时启用离线模式。
