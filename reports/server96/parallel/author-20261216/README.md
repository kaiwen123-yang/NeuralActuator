# D54 原训练、公开文件和早停核查

北京时间 2026-12-16。以下为离线复算，正式四项继续运行。固定使用 [作者的训练说明](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/README.md#L232-L242) 和 [原训练器](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L997-L1021)。

## 训练权重从哪里来

[15 项来源记录](training-provenance.tsv) 包括作者 Git、脚本、YAML、数据、种子、声明的父目录和已有日志的实读结果。未开训配置的实读项为空。已经运行过的 11 项均核对了脚本、代码、参数加载日志和原始文件。复核 643 个源码与数据文件，485 条 CSV 路径，474 种不同内容，16 份配置及 11 份公开文件，见 [快照](capture.json)。

W1 原脚本无初始文件，以作者种子 0 训练。W2 和 W4 均从 D54 的 W1 第 13600 轮 best_test 读取 params，SHA-256 为 `0d82c4d21d9e33d3f7d4ed0fe9b77344a67a32246c3bded8cc795fb6da36a8f9`。W1 第 13800 轮达到原早停，打印 Done 后卡住，授权清理后的真实退出码 143 保留。仅通过独立复核放行父权重。W3 需等待 W2 的 best_test。S1 和 U2 以作者种子 0 训练。没有将发布的下游成品加载进首训，也没有给任何原脚本加预训练路径。

## 公开文件能否通过早停

按 [原判断](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L2331-L2377) 对每条全程轨迹检查每个关节、适用的夹爪和有标签的三轴平均力误差，工况模型另查 J3 准确率。训练器用当前原始参数判断早停，另存 best_test 和最佳 EMA。选模、早停与论文固定步数是三种不同判断。

首批 CPU 复算 56 组，384 个全程任务判定，含同一文件不同字段。每次使用作者评估程序，隔离目录内开启 JAX x64、CPU、MuJoCo 与 MJX 3.10.0。[文件及参数指纹](weights.tsv) 区分文件名、文件内 params 和 ema_params。额外检查 EMA 字段只在评估副本中启用。每个任务核对原始轨迹与结果，再直接执行冻结源码中的规则，并以独立实现逐条复查。16 项边界检查通过。

10 份有对应配置的公开文件，在相应末阶段配置下默认 params 均未全部通过。另有 SO-101 residual 缺少唯一对应的残差启用配置和动力学标定，保留未判定。详见 [判定汇总](checks-full.tsv)、[逐任务原因](by-task.tsv) 和 [逐窗口记录](cases/)。一份发布文件未达某个门槛，不能证明作者在原训练中没有触发过早停。W1 和 F2 的停止时点均通过，两个 best_test 却分别只有 8/9、1/2，直接说明了这种区别。F2 原退出码 134，F1 与 U1 均为中断样本。

[速度原始区间](timings.tsv) 和 [单卡同步诊断](solo-diagnostic.tsv) 分开列出实际训练和资源诊断。未改脚本、精度、训练并发或当前进程。
