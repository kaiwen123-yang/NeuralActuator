# 独立对照准备 · R3-I

**仅完成数据与代码核验，未启动这一组训练。** 原始训练正在另一棵工作树中进行。此页的检查结果不作为任何模型性能结论。设计目标是检验隔离测试集并按当前帧监督外力后，原版精度还能保留多少。

[固定脚本](../../../offline/control.py) · [源码改动](source.diff) · [各任务划分](splits.json) · [交叉检查](splits.tsv) · [测试记录](preflight.json)

## 原始现象

- 三套训练入口均以 t 时刻输入，读取 t+1 的力标签。三套评估入口读取 t 的力。OMX 训练见 [1762–1765 行](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L1762-L1765)，评估见 [目标数组](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/evaluate_actuator.py#L513-L528)。
- [独立验证标签初始化](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L718-L729)将所有通道设为 1。J3 的两条受限验证轨迹分别有 1,172 和 1,048 帧，在该路径中被视作正常。测试评估另按任务名判断受限，和验证损失是两条路径。
- 原版按测试表现保存部分权重并可触发早停，后续微调继续使用所选文件。Franka 的验证清单与训练完全重叠，200 g 另有跨训练与测试的精确重复。Franka 原版通过未来位置构造命令，仅用于离线基准。

## 对照范围

1. 保持公开的最终测试文件。训练输入树不建任何 test 数据路径。只拿验证轨迹作滚动选模、检查早停和确定父权重。内部沿用上游 `test_datasets` 字段名，但该字段在训练树完全指向验证路径，内部 `best_test` 表示最佳验证滚动。最终测试另在 scoring 目录运行。训练全程不载入 R1、R2 权重。
2. Franka 去掉与测试重复的训练文件，每个质量在其余轨迹中按 `SHA256("NA-control-v1/" + Git blob ID)` 排序，第一条留作验证。三个阶段共用 24 条训练、5 条验证和 5 条测试。训练与评估均读取当前行七个 `cmd_pos`，不使用未来 `pos`。稀疏命令与原代理的输入难度不同，比较时单列。
3. 力与有效分量掩码按 t 取，位置仍按 t+1。门控监督来自对应的力目标。J3 受限验证标签改用与训练相同的文件名规则。网络、优化器、动力学和训练预算未改。未测分量的 −999 映射及各阶段掩码保留原选择。没有新增传感器真值。
4. 整体对照同时处理多项问题，无法把成绩变化单独归因于某项修正。独立性限于文件内容和选模路径。同一命令的不同重复仍可跨集合，且原版测试结果已经公开。不能据此声称未见任务或跨设备泛化。

## 已做检查

16 份配置全部解析通过。训练或验证树有 434 条路径，425 个不同内容对象。单独的评分树有 50 条路径，49 个对象。两树内容交集为 0。检查 9 处力和掩码切片。验证 J3 的 5,038 帧中 2,220 帧按受限标识。对 Franka 训练和验证共 29 条、裁剪后 12,122 行，逐一检查训练端与评估端全部 52 维特征，二者一致。测试树仅作内容标识与清单核查。

复建时从仓库根目录运行以下命令，`R1`、`BASE`、`P` 定义见[复查命令](../../../offline/README.md)。`C` 须为新的目录名。完整配置差异同时写入本地 `config.diff`。

```bash
C="$BASE/controls-v1-new"
python3 -B offline/control.py "$R1" "$C" "$C/evidence"
"$P" -B offline/test_control.py "$C" "$C/evidence"
```

补丁基于固定版本，保留[原作者 MIT 许可](../video/LICENSE-NeuralActuator.txt)。
