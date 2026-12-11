# R2-M 现场复核 · 2026-12-11 19:16:42 北京时间

**同一进程仍在原始训练。** 12 月 10 日 22:35:07 服务启动，22:35:11 训练 Python 启动，22:37:12 首条训练事件。训练进程运行 20 小时 41 分 31 秒，累计 **26,832** 条连续且有限的训练事件。最近一条零基 **26,831** 写于 19:16:41.838，Loss/Train_Total=0.051896632，同轮 Tau/MaxRange_Arm 已落盘。

[进程、资源、事件和权重](status.json) · [全部完整测试](tests.tsv) · [训练损失抽样](loss.tsv) · [18:49 第一次全量检查](initial.json) · [独立模型复算](latest/)

## 更新与停止依据

[固定训练器](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L1786-L1862)每轮调用一次 train_step，再更新 EMA、检查损失并写 TensorBoard。按事件而非进度条计数，缺失 step 0，未见非有限训练损失、NaN 跳过、错误终止或 OOM 打印。日志中启动时声明跳过非有限梯度的策略不计作实际跳过。原文件没有逐步独立优化器内部计数或完整状态，无法逐步证明 apply_if_finite 从未因梯度跳过参数变化。这里给出已完成训练步及零基事件下界，不将推算的下一轮计入。

[原始配置](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/configs/motor_condition.yaml)与训练树和上游 SHA-256 匹配。seed 0，32/4/4，batch 16，初始配置学习率 1e−4、原 cosine 与 1,000 轮 warmup，128/128/128，4 物理子步，数据步 0.017 s，EMA 0.999，最多 100,000 轮。Transformer 4 层、4 头，隐藏维 192。未改模型、优化器、验证标签、损失、选模或数据划分。

## 最近一次四任务完整测试

原始第 **26,800** 轮，TensorBoard 写入 19:15:22.589。J3 Accuracy 100.000000%，Precision 100.0%，Recall 100.0%（两者为控制台显示精度），AUC 1.000000000。训练总损失 0.033549，验证总损失 843.284546。四任务等权轴 MAE 依次为 0.16857°、0.24563°、0.20962°、0.21949°，单指均值 0.06297 mm。受限 200 g Force 明细 0.314 N。原验证工况全正常初始化的局限保留在[问题台账](../reproduction/issues.md)。

| 测试范围 | 位置过 | J3 ≥99.9% | 两项同时 | 力全过 | 完整早停过 |
|---|---:|---:|---:|---:|---:|
| 上午前 154 次 | 21 | 61 | 10 | 0 | 0 |
| 本次前 268 次 | 131 | 138 | 85 | 0 | 0 |

[早停实现](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L2331-L2388)逐任务逐轴 <0.8°、单指 <0.15 mm、有力列的三轴 Force <0.25 N，且 J3 准确率 ≥0.999。显示 PASS 只覆盖位置。控制台提示 forceZ，实际读取 Force。力与门控损失权重均为 0，工况权重 100。受限 200 g 历次最低两位显示 0.31 N。保留三位打印处的原值，不能将显示值当完整精度。没有放宽条件。

![全程训练、验证、分类与力阈值](training.png)

## 运行资源与队列

| 项目 | 现场 |
|---|---|
| 进程 | 启动器 1650329，队列 1650346，训练 1650579，监控 1650347，跟随器 1650348，整卡采样 1650405 |
| GPU | 2026/12/11 19:16:41.681，RTX 3060 Laptop，100%，整卡用量 4401/6144 MiB，可用 1404 MiB，训练进程 4378 MiB，72 °C |
| CPU 和主存 | 训练进程生命周期平均 100.0%，RSS 2923.3 MiB。主机可用 9909.2 / 15714.8 MiB，交换已用 1630.1 / 2048.0 MiB |
| cgroup | 当前 3.099 GiB，峰值 7.314 GiB，high 9 GiB，max 10 GiB，swap 0.0 / 256 MiB，memory.events 全 0 |
| systemd 用户单元 | na-r2-motor-original.service active/running，NRestarts 0，Restart=no，无墙钟上限。日志窗口 na-dev2-motor 不负责调度 |
| 评估 | 训练内每 100 轮测试。独立终点等待器 1767793 只等待原启动器退出，未启动终点评估。队列原有评估器只在 trained 事件后执行 |
| 队列 | order.txt 只有 motor，events.tsv 只有 2026-12-10 22:35:08 motor start。无 produced.sha256、evaluated-*/complete.json、motor-eval.log 或 queue.exit |
| 异常 | 启动后可见内核日志未检出新增 OOM、Killed process 或 NVIDIA Xid。旧系统 NVML 版本不匹配，仅在当前查询 shell 使用项目已有 580.178.04 兼容目录，未修改系统 |

## 原始日志与模型的最后写入

| 文件 | 北京时间 | 字节 |
|---|---|---:|
| train.log | 2026-12-11T19:16:41.841 | 8,624,465 |
| log.txt | 2026-12-11T19:16:39.332 | 1,827,029 |
| TensorBoard | 2026-12-11T19:16:41.841 | 62,733,790 |
| motor.log | 2026-12-11T19:16:41.841 | 8,626,905 |
| events.tsv | 2026-12-10T22:35:08.878 | 38 |
| motor_condition_params_best_test.pkl | 2026-12-11T02:56:13.174 | 11,567,807 |
| motor_condition_params_best_train.pkl | 2026-12-11T19:01:04.921 | 11,567,807 |
| motor_condition_params_best_val.pkl | 2026-12-11T02:09:47.194 | 11,567,807 |
| motor_condition_params_last.pkl | 2026-12-11T19:15:00.158 | 11,567,807 |

上表随训练继续变化。只有与冻结副本哈希一致的参数才对应独立复算，当前周期保存点可能已滚动。原程序仍会继续至作者早停、预算上限或真实异常。[下一步及终点核查](next.md)。
