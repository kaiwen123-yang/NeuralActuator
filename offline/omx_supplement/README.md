# OMX 独立离线补测工具

[结果与逐任务解释](../../reports/phase1/supplement_20261210/README.md) · [原始成对计分](../../reports/phase1/supplement_20261210/raw/paired.json) · [故障证据](../../reports/phase1/supplement_20261210/evidence/r2_incident.json)

使用本机 WSL2 的原 R1 环境。无训练入口、硬件接口或定时服务。运行标识为 NA-S1-20261210-2203，正式结果在同级的 measured-21-20261210-2203。保留完整日志、NPZ 和输入副本在本地。公开部分只包含脚本、脱敏汇总、抽取的异常和图表。用户工具包内的 check_prefix.py、force_only_21.py、test_scoring.py 按原字节保留，文件摘要见[核验记录](../../reports/phase1/supplement_20261210/evidence/prefix_check.json)。

## 原地只读复查

以下变量均限定在当前 shell，S 指作者模型目录，T 指原失败链，Q 指原队列，X 与 D 分别为辅助输出与正式推理输出，A 为新建的报告工作区。已记录的 R1、R2 与本轮补测目录不可用作新实验输出。

```bash
cd "$HOME/research/NeuralActuator"
export KIT="$PWD" BASE="$HOME/research/NA-runs"
export C="$KIT/offline/omx_supplement" P="$BASE/.na-py310/bin/python"
export R1="$BASE/NA-R1-fs5CvLBA"
export S="$R1/upstream/NeuralActuator" T="$R1/NA-R2-weight-spWRrjM9" Q="$R1/queue-8GpnG5wv"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
unset PYTHONPATH PYTHONHOME
git -C "$S" rev-parse HEAD
git -C "$S" diff --exit-code HEAD -- .
cat "$Q/events.tsv"
nvidia-smi
"$P" -B -m pip check
"$P" -B "$C/force_only_21.py" "$R1"
```

## 独立复算步骤

要重新执行补测，请为 X 和 D 选择全新名称，D 须是 R1 的同级目录。Z 指原 ZIP，U 指解出的 NeuralActuator_Checks 目录，diagnostics.json 为外部参考。先核对压缩包 SHA-256 和文件清单。未提供原 ZIP 时仍可用仓库的三份输入脚本执行 P9 和 F21，但不应声称重新核对过外部包。

```bash
export X="$(mktemp -d "$BASE/NA-S1-XXXXXXXX")"
export D="$BASE/measured-21-$(basename "$X")" A="$X/report"
export Z="/path/to/NeuralActuator_Checks_20261210.zip"
export U="$X/NeuralActuator_Checks"
mkdir -p "$X/forensics" "$X/logs" "$A"/{evidence,tables,raw,figures}
echo "e71eee494a88934530c1a1d1e13fd5d1d04fde74400dd734e3e3a384dc0b605f  $Z" | sha256sum -c - || exit 1
"$P" -m zipfile -e "$Z" "$X"
"$P" -B "$C/protect.py" before
"$P" -B "$C/incident.py"
"$P" -B "$C/check_prefix.py" "$S" > "$X/prefix-local.json"
cmp "$U/diagnostics.json" "$X/prefix-local.json"
"$P" -B "$KIT/gpu_check.py"
"$P" -B "$C/test_scoring.py" "$S"
"$P" -B "$C/force_only_21.py" "$R1"
```

确认 GPU 无其他计算进程后，以下显式命令才会运行前向。脚本持有 R1 目录原有的排他锁，目录不为空或版本与摘要不符时停止。原始前向逐任务调用作者 infer_actuator.py，保留零历史与官方缺失值映射。

```bash
set -eo pipefail
"$P" -B "$C/force_only_21.py" "$R1" --run-new "$D" 2>&1 | tee "$X/logs/paired.log"
"$P" -B "$C/sensitivity.py"
cp "$X/sensitivity_final/"*.tsv "$A/tables/"
"$P" -B "$C/validate_swap.py"
"$P" -B "$C/analyze.py"
cp "$X/prefix-local.json" "$A/raw/prefix.json"
PYTHONPATH="$BASE/tools/post" MPLCONFIGDIR="$BASE/tools/mplconfig" "$P" -B "$C/plots.py"
"$P" -B "$C/protect.py" after
cmp "$X/forensics/protected-before.json" "$X/forensics/protected-after.json"
```

故障取证限定本次快照，内核日志有保留期限。训练记录按零基编号。本轮未执行任何训练步骤。图表采用额外的 Matplotlib 工具路径与本机中文字体，不改变原始依赖。各脚本不写作者源码、输入 CSV 或 R1 输出目录。实测状态输入和仿真状态输入的差异诊断只在基准重放一致性通过后开展。

## 文件与统计解释

- P9 的 prefix_summary / prefix_cases 分别是 26 个设置汇总与 228 个查询。prefix_temperatures / prefix_deltas 保留温度特征分组与差值。
- F21 的 tasks 为 21 条任务的一行一任务宽表，segments 为 218 条非空的分段结果，groups 分开报告按任务和按帧的统计。差值 M_minus_R 为实测前向减 MJX。NA 表示区间为空或分母为零。
- events 中 matched_ms 只填固定 ±0.5 s 窗内的事件，nearest_delta_ms 是不限定时差的最近同向候选。gate_bouts 是未标载且门控大于 0.5 的所有连续区间，无三帧过滤。两者服务于不同问题。
- S1 的 RR、MR、RM、MM 依次表示位置与速度的来源，R 取仿真历史，M 取实测历史。位置包含对应的跟踪误差。R_arm_pos 与 R_finger_pos 分别只换臂角和滑块位置。R_motor5 只换第 5 速度槽。M_restore 以 M 为起点做反向对照。观察器只读取归一化后的模型输入，原函数的返回值保持不变。
- S2 的 matched_inputs 与 matched_totals 给出配对输入和分组汇总。temp_in_range_9 只约束温度流，不保证电流或联合分布处于训练范围。temp_sensitivity 的载荷供体为同任务 8 份训练轨迹，按相对进度取样，所有供体均报告。结果与原始输入分别统计。
- 使用 [作者固定版本](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator) 与 [发布权重](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/tag/neuralactuator-weights-v1.0)。附带的原始 CSV、模型和设备日志不随本报告分发。
