# 网络、时延及消融的可运行边界

[模型指纹与形状](models.tsv) · [表 20 结构检查](appendix_D.tsv) · [计时数据](latencies.tsv) · [计算图成本](cost.json) · [执行程序](../../../personal/architecture.py)

## 原模型和原口径

在核验 11 个发布文件并比对 [D54 的参数布局和数值树摘要](../crosscheck/release_trees.json)后，用三个原始评估器的 load_model 与 JAX eval_shape 检查 10 个有对应配置的模型。未对残差文件套用额外 YAML。OMX 的 8×36 历史拼接当前 36，SO-101 为 8×42 拼接当前 42，Franka 为 8×52 拼接当前 52。输入中的努力信号依次是实测电流、带符号负载寄存器、指令力矩。Franka 还使用未来位置代理。三者依次有 5、6、7 维驱动和工况输出，另有原始力、门控后力各三维及一维接触门。OMX 工况只监督第三轴。

OMX Transformer 共 1,441,838 参数。结构检查计数与原始发布权重相符，FP32 为 5.50018 MiB。独立调用 CPU 图的 lower().cost_analysis() 返回 24,780,820 FLOPs，另有 22,695 次超越函数计算。原表写 5.46M，未给硬件指令与算子计数规则，不能把两种计数直接作为同协议误差。

计时复核每台设备三个模式各 1,000 次，实算原始样本均值和 P95，均与保存的 JSON 一致。未重跑原有大批量基准。个人电脑 RTX 5080 Laptop 的模型批 1 平均 0.54999 ms、P95 1.40001 ms，第二平台 RTX 3060 Laptop 为 0.31728 和 0.42271 ms。两台当时的显示负载、WSL 与原生调度、编译和环境不同，不能据此直接按型号判断性能。冷启动、队列提交、同步推理与力单步耗时分别存档。

## 逐项对照

- 表 VIII。固定版 train_actuator_diffsim.py 的 online_learning_mode、online_learning_window、online_learning_task_baselines 在训练器中存在。按表内显示值计算四轴等权降幅约 15.36%、31.99%、40.56%，未把图 11 的 44% 当作分窗降幅。缺 12 条新增轨迹、权重与配置，未用原训练数据替代。
- 表 XIV。直接参数化对照按全程先平均任务再取最差轴。OMX 为 0.30184/0.38790°，SO-101 为 1.51799°、0.21984 N。SO 的最差任务关节组合为 2.44876°，原表 2.50°。训练器有 apply_external_force 与 use_residual_torque 开关，但两种主评估器的 MJX 路径都未找到配套显式注入。仅更改训练开关或给隐式权重外加负载无法核对原文配套训练。未新增训练。
- 表 XV 和附录 D。只按作者类构造，用抽象输入检查结构。MLP 1,199,830，比原表显示的 1.14M 多 59,830。GRU 与 LSTM 类缺省为一层，参数分别为 1,430,498 和 1,437,848。训练器缺省传两层，分别为 2,697,998 和 2,757,848，明显超出原文 ±25% 的预算。缺失原始 YAML 时不从成绩反推选择。作者 Transformer 对应十二任务的 500 步三轴误差为 0.24358 N，论文为 0.23 N。
- 图 16。[原文](https://arxiv.org/html/2607.11734v2#S4.SS14)为 wp.sim.FeatherstoneIntegrator 和 wp.Tape。较新发布版[后端](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/mjwarp/mjwarp_backend_torch.py)是 MuJoCo Warp 的伴随分支。未经原始轻量适配器、初态与推力时序核对，不作等价替换。日志中的 Warp 缺失提示不影响本轮 MJX 路径。
