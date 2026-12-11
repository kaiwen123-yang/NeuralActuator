# D54　NeuralActuator 原始复现记录

本目录只记录 D54 的实际运行。基线为 [2466c99](https://github.com/kaiwen123-yang/NeuralActuator/tree/2466c99312829ede189e8458c14509305a47cda8) 与[作者 3926da3](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator)。论文以 [arXiv v2](https://arxiv.org/html/2607.11734v2) 为准。

- [本机阶段报告及 15 项状态](STATUS.md) · [R1 结果、曲线与论文对比](r1/README.md)
- [当天记录](../../daily/2026-12-11-server96.md)与 [R0 核验](r0/verified.json)
- [文件摘要](r0/files.tsv)、[公开权重](r0/weights.tsv)、[逐项划分](r0/splits.tsv)、[原始超参数和数据摘要](r0/jobs.json)
- [外围程序](../../server96/)。逐配置数据摘要是按训练、验证、测试、训练中评估的原始顺序，依次对划分、键、路径、文件 SHA-256 的紧凑 JSON 数组取 SHA-256。整批数据摘要按路径排序。所有输入保持重复次数。

D54 仅负责 W、S、F、P、O、U、X 七链。外部的 R2-M 未在此验证。诊断、官方权重评估和本次从头训练分开计数。
