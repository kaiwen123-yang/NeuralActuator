# R3-R　补充发布模型的独立评估

2026-12-11 18:50:24–18:52:02，北京时间。上游固定为 [3926da3](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator)。作者两种评估器均直接运行，外围脚本只负责核验、隔离、计分。三份配置使用原始 YAML，明确读取 params。未调用 remaining.stages、R2 或后续队列。

| 权重和配置 | 轨迹数 | 有效步 | 项目窗 | 臂轴平均 ° | 单指 mm 或夹爪 ° | 三轴 MAE N | Fz MAE N |
|---|---:|---:|---:|---:|---:|---:|---:|
| omx_weight_all.pkl · weight_all | 9 | 7,239 | 45 | 0.52540 | 0.11864 mm | 0.07779 | 0.23335 |
| omx_pick_place.pkl · pick_place | 5 | 3,850 | 25 | 1.27416 | 0.21630 mm | 0.10502 | 0.31275 |
| so101_weight_extended.pkl · so101_extended | 10 | 6,549 | 46 | 1.00018 | 1.09598° | 0.25832 | 0.21860 |

每行按全程任务等权，关节只含臂轴。24 是模型×任务的次数，抓放专用模型的五条输入也出现在九任务评估中，合计 19 份不同测试 CSV。累计 17,638 个有效滚动步，不把同一轨迹的多个前缀重复加到步数中。

| 组别 | TP | TN | FP | FN |
|---|---:|---:|---:|---:|
| 全载荷普通参数 | 3851 | 3087 | 238 | 63 |
| 抓放专用 | 1186 | 2382 | 213 | 69 |
| SO-101 扩展 | 3901 | 2456 | 133 | 59 |

标签阈值 ‖f‖>0.01 N，开启 g>0.5，力预测保留连续乘积。统计按帧，缺测映射为零后得到的阴性不全是真实无接触。OMX 输入 9×36，SO-101 输入 9×42，驱动量和工况向量分别 5 维、6 维，原始力和门控后力各 3 维，门控一维。SO-101 第六轴为旋转夹爪。

## 窗口与溯源

[项目窗口](windows.tsv)为 100、300、500、600 和 full，116 条中 110 条与原始 JSON 一一比对，另 6 条为 SO-101 能够覆盖 600 步的 NPZ 独立复算，4 条短轨迹不补齐。[官方全部窗口](all_official_windows.tsv)覆盖 152 条，包括 OMX 的 10、200、400 步，外加原有前缀及全程。两个口径交集 110 条，[去重并集](window_counts.json)为 158 条。原始 NPZ 与 CSV 对齐检查覆盖任务、N−1、位置下一帧、力当前帧、有限性与门控范围。

[合并口径 158 条含来源与哈希](ledger.tsv) · [逐任务](tasks.tsv) · [按组和窗口](means.tsv) · [逐项计分和门控](gate.tsv) · [原轨迹、测试文件、模型及配置完整 SHA-256](artifacts.tsv) · [三份命令与退出码](run.json) · [环境](gpu.txt) · [11 个发布文件](weights.tsv) · [网络结构](../architecture/models.tsv)

| 实验 | 作者结果 | 完整脱敏日志 |
|---|---|---|
| 九项普通参数 | [JSON](weight_all_eval.json) | [评估日志](weight_all.txt) |
| 五项抓放 | [JSON](pick_place_eval.json) | [评估日志](pick_place.txt) |
| 十项扩展 | [JSON](so101_extended_eval.json) | [评估日志](so101_extended.txt) |

[发布版说明](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/541a93aac4368e73883e86a51f31a7add6bde059/NeuralActuator/README.md#L792-L802)给出的 SO-101 扩展最差轴均值 1.10°、最差单元 1.98°、全组 F 0.26 N 对应本次 1.09598°（含夹爪）、1.98165°、0.25832 N。八个有载任务等权为 0.32243 N，与说明的 0.33 N 存在差异。抓放专用逐任务力 0.000032–0.224635 N。普通载荷文件的结果不能替换 R1 主项。so101_weight_residual.pkl 已验摘要，未找到唯一残差系数与加载配置，未套用直接模式。

[评估入口](../../../personal/release_eval.py) · [全窗复查](../../../personal/compare_runs.py) · [普通参数和 EMA 分析](../comparison/README.md)
