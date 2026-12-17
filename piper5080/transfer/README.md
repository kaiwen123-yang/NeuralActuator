# PiPER H 路线 B · 离线迁移与对照

[实验设计和分组](../../reports/piper5080-b/) · [此前的训练与模拟环境](../RUNBOOK.md)

本实验使用个人 5080 的 WSL2 环境。DS 为本机 v2 导出目录，NR 下已有按提交 3926da3 固定的上游程序和校验过的两份官方空载文件。再用 SHA-256 校验项目的原始数据清单、各试验文件和旧实验终点。训练器限定一张 RTX 5080 Laptop。程序不会调用设备，不把模型反馈到控制器。

- 训练沿用仓库的 recordings、engine、plant、evaluate 和 train 中的读写函数。旧实验的目录是仓库同级的 private02/primary02，旧的 PAUSE 保留不动。新实验的模型、优化器、随机数状态、预测和视频放在仓库之外的 privateB/routeB01 与 deliverablesB。真实素材只从已有 private 目录读取。
- 两个 OMX 网络的归一化输入对应 31 个 H 版通道。固定和活动两组分别用各自的目标设备训练统计量。将目标标准化输入投影到源坐标，缺失通道在源标准化空间为 0。仅 J4、J6 的新输入权重与输出通道置零。未用输入列的位置直接填充。四个编码层按完整参数路径写入。
- 模型迁移采用原始权重。重新创建优化器与 EMA，先更新 Dense_0 和 Dense_3，再更新整个空载路径。未受空载损失监督的独立分支保持冻结。两组使用相同超参数，梯度范数只统计可训练参数。训练从第一次更新开始计数。每 25 次原子保存恢复文件，另保存第 1、101 次恢复文件，每 100 次保存参数及测试结果，500 次硬停止。
- 以下准备和训练命令是复现入口。已有运行目录拒绝重新初始化。只在需要复现时使用新的隔离目录或检出副本，切勿把已有日志和权重当成空目录使用。恢复只接受本机本次生成的受信文件，恢复前核对源代码、输入、恢复进度与日志。不自动续训。

```bash
cd piper5080
bash transfer/run.sh "$DS" prepare
bash transfer/run.sh "$DS" fit
```

以下为离线核查和渲染示例。check 使用 CPU 读取参数并重放采样，独立重算七个通道计分。report 固定同一文件内最长连续段，按可用文件等权给出逐窗口结果。movies 只可对通过核验的终点预测进行成片导出，已有视频不会被替换。生成的每段成片分别复核对应文件七个通道的平均绝对误差、相机逐帧时间、分段掩码和权重所对应的预测摘要。

```bash
bash transfer/run.sh "$DS" check 500
bash transfer/run.sh "$DS" report 500
bash transfer/run.sh "$DS" stationary 500
for clip in circle_cw_05 extend_03 jaw_03 pick_empty_08; do
    bash transfer/run.sh "$DS" movies "$clip"
done
bash transfer/run.sh "$DS" movies join
```

## 终点复核与本地报告

在训练结束且校验通过后，replay 重新打开 A 终点、B0 和 B 终点权重，不创建优化器，不更新参数。重算每段测试位置和控制量，逐时刻与原存档比较，另用相同口径评估完整验证记录。curves 输出不含底层遥测的对照图。page 在本机将预测及实测曲线写进 HTML，供离线拖动查看。它只引用同一输出目录的媒体文件。切勿将该生成页面作为公开报告提交。

```bash
bash transfer/run.sh "$DS" replay
bash transfer/run.sh "$DS" curves 500
bash transfer/run.sh "$DS" page 500
```

tested 和 matched_updates 两类表分别用于回答整段预测表现与等次数训练过程的问题。验证批次沿用前次训练的抽样时刻，完整验证曲线重放只作检查，均不反向调整这次已经固定的实验。

在四个片段和合辑均已生成后，使用 `bash transfer/run.sh "$DS" validate_media` 校验媒体。此命令以 FFmpeg 解码所有帧，比较缩至 480 × 270 后的逐帧摘要，核对每个视频来源、时间和误差说明。检查结果仅含指标和摘要。
