# 论文、代码与硬件资料核验

本次于 2026-12-10 检索。公开实现的判断限定于下列可核查范围。检索不到某文件不能证明作者从未编写或未在其他地方发布。

| 来源 | 版本与核对内容 | 采用范围 |
|---|---|---|
| [arXiv v2](https://arxiv.org/html/2607.11734v2) · [RSS 会议条目](https://www.roboticsproceedings.org/rss22/p159.html) | v2 网页含表 I–XV、附录 A–F 和表 16–21 | 表号、公式、窗口、参数与设备口径 |
| [MIT 项目页](https://people.csail.mit.edu/frankzydou/projects/NeuralActuator/index.html) | 官方论文、代码、演示和数据链接 | 确定作者公开来源 |
| [原始代码](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator) | 3926da3d8631fbe7d7f42ac6f6d116608a001d03 | 原始训练、评估、直接前向、数据和 MJCF 唯一运行版本 |
| [公开主分支的复核版本](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator) | 核查时 HEAD 541a93a，只有 main，NeuralActuator 子树 775 个文件。比较主路径 643 项，其中 render_rollout.py 不同 | 发布表格、额外后端及可用材料核验。不以新后端替换原版 MJX |
| [官方发布资产](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/tag/neuralactuator-weights-v1.0) · [模型页](https://huggingface.co/frankzydou/NeuralActuator) | 检查 tag、release 资产及[11 个主模型的摘要](../r1/weights.tsv)。另有其他后端权重 | 区分模型选择、平台与检查点。额外后端不纳入 11 个主文件 |
| [NAD 冻结目录](https://huggingface.co/datasets/frankzydou/NAD/tree/88838bce278e381a830a71af83e27dfbb1dac414) | 925 个文件条目，485 份 CSV。检查文件名、目录与 Git 对象 | 核对 100 g、实拍及轨迹来源。Parquet 与 CSV 不重复统计 |
| [松灵 PiPER H 手册](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/ay1awrn2hrhn1krg) · [对外协议表](https://agilexsupport.yuque.com/staff-hso6mo/alxgtf/qii9wce225nvworv?singleDoc#7305) | 当前网络直接打开未成功，使用 11 月 22 日归档的手册 V1.1.0 正文、协议导出表第 433–468 行和现场读取器 | 确认通信、驱动字段、关节与夹爪语义，保留版本不确定性 |
| [官方 SDK 解析器](https://github.com/agilexrobotics/pyAgxArm/blob/d90e234ba8e408cfa964b38aa9120b3131fc9f85/pyAgxArm/protocols/can_protocol/drivers/piper/default/parser.py) · [URDF](https://github.com/agilexrobotics/agx_arm_urdf/tree/680fa925cd00db7e2628563d2edc5540963045de) | 核对仓库提交，第二平台已有 H 版 URDF 和夹爪 Xacro | 适配的几何与字段来源，未加载实机 |

## 检索到的实现边界

作者项目页和作者账号下以 NeuralActuator 为关键词的 GitHub 代码检索均指向 Dynamics-Modeling。核对公开分支、标签、发布资产、固定版和当前版目录，以及 NAD 资产路径。作者主版本可取得三种平台的训练和评估、五类模型实现、直接前向、遥操作相关代码、测力读取程序、工况分类基线和机器人模型。

1. 未定位表 II 对应的完整梯度诊断、固定输入和精确快照。原训练程序内的梯度计算只说明存在可微训练。
2. 未定位表 VI 配套六条测力计测试序列、表 VII 原始三种传统测力基线程序、表 VIII 可确认身份的新轨迹及适配启动配置。
3. 未在本次资产目录找到 OMX 100 g CSV 或匹配表 XIII 的完整 BC 训练、策略权重及逐试次原件。原公开低层遥操作程序不能等同于 BC 策略。
4. 表 XIV 残差和显式耦合有代码分支。后来的附加后端存在显式与隐式配置和若干权重，不能据此确定原 MJX 的全部种子。表 XV 有模型类和论文宽度，未获得每行完整独立配方。
5. 附录 C 的联合优化缺同源分割掩码、选帧、初始外参和完整训练程序。论文明确为单个序列的六张非连续图像，计算硬件为 NVIDIA A6000。

## 核对用的 SHA-256

| 资料 | SHA-256 |
|---|---|
| 原文 v2 HTML | 968e00fec163fcd1fb83828480a3da04e8cb3ccc350212108479e8c4cd6d7c3d |
| 发布版 README | fbcdbc121049975195503234a6dfbb6d77348747711ad881c13ea5d882492f29 |
| 手册存档提取正文 | 6660854e3ad4b5ad1059915d17f76e9fa836c2290140cb3ec53c6495a7289baa |
| 协议导出表 | 5022630d8f16f4bf5a67e96f76e23263806cb011076d15c1600270c8f51065da |

[本轮读取清单](../review-20261210/inventory/repository.tsv)记录变更前的源码、文档和媒体。活动日志按读取时的字节范围记录在[日志索引](../review-20261210/inventory/log_index.tsv)。完整日志和模型不随公开材料分发。
