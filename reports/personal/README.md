# NeuralActuator　个人电脑离线复现与证据核验

**2026-12-11，北京时间。第一阶段进行中。** 本轮独立完成三组发布权重补评、梯度与传统基线、三平台结果复核、BC 接口和逐表矩阵。训练链、论文全表一致性及实机复现都尚未完成。

[离线 HTML，下载后打开](index.html) · [逐表矩阵](matrix.md) · [可筛查 TSV](matrix.tsv) · [1,405 个数值单元](cells.tsv) · [原始材料](materials/README.md) · [操作入口](../../personal/README.md) · [工作档案](../../daily/2026-12-11-personal.md) · [下一步](next.md)

## 1　哪些结果可信到什么程度

| 来源 | 已核实 | 边界和凭据 |
|---|---|---|
| 官方代码直接运行 | 原七组 46 次、38,544 步、212 窗与 21 次实测直接前向均核验旧摘要。新 R3-R 三组 24 次、17,638 步、116 个项目窗口。表 XI 三种传统分类器 12 格与原表显示精度相符 | [R1 原表](../phase1/r1/README.md)、[实测前向](../phase1/supplement_20261210/README.md)、[补充评估](r3r/README.md)、[分类器](baselines/xi/cells.tsv)。七组加三组仍有 SO 残差配置缺项 |
| 原配置自训练 | 个人电脑和第二平台 W1 均在第 2000 轮首次 256 步失败。个人旧 best_test 1700 和周期 1900 分别以普通/EMA 回放。第二平台另有工况在训快照 | [失败现场回放](w1_inspection/README.md)、[三平台验收](crosscheck/README.md)。中途诊断未计入整链 |
| 论文公式重建 | 表 II 完成 H=64/128/256/320/500 裁剪前自动微分，表 VII 线性残差完成七项与无接触参考 | [梯度](gradient/README.md)、[传统测力](baselines/README.md)。均有原始设置缺失，尚未严格复现 |
| 原始材料不全 | 100 g、原载荷更长轨迹、测力计同步数据、新几何、在线校准、原消融参数、原始 Warp 适配等 | [逐项原因](matrix.md)、[清单](next.md)。空值均保留 |
| 工程准备 | BC 两分支的八帧输入、冻结前端、专家目标与训练接口。视觉式 22–30 的已知部分。两处未提供精确配置的分支只做结构或缺项检查 | [BC 和视觉](bc/README.md)、[模型检查](architecture/README.md)。没有产生策略成功率或原表 IoU |
| 真实硬件 | 本轮未连接任何手臂、NX、第二机器或服务器，平台信息均来自 GitHub | 旧实拍与仿真回放不计作新实机试次。原设备、PiPER H 接电脑、PiPER H 接 NX 和最终冻结均未验收 |

## 2　三台设备为何都与论文表 V 不同

| 前缀步数 | 论文均值 N | 个人 N | 第二平台 N | 服务器 N | 个人减论文 N |
|---:|---:|---:|---:|---:|---:|
| 100 | 0.12 | 0.03217686 | 0.03214309 | 0.03217071 | −0.08782314 |
| 300 | 0.08 | 0.12027470 | 0.12025672 | 0.12027863 | +0.04027470 |
| 600 | 0.11 | 0.09178226 | 0.09176045 | 0.09178587 | −0.01821774 |

采用原表打印的 Avg，与服务器另列的七个已舍入单元平均区分。三个固定窗口中，同一台与另外两台的最大组均值差不足 0.00004 N。100 步全体误差的约 84.7% 来自一条 400 g 举持，300 步主要来自两条抓放。四份不同参数树均未消除差距。发布版七类有载轨迹的总帧数少于论文附录，原表未公开逐试次身份与权重快照。现有证据不能唯一分解这两项的贡献。

[16 项对照](comparison/README.md) · [三机共同 99 窗 × 9 指标](comparison/three_hosts.tsv) · [原有两机完整对照](comparison/platform.tsv) · [D54 原始滚动](https://github.com/kaiwen123-yang/NeuralActuator/tree/420845f3234b58c5c3e0deb7f6d9e1e5a6cd3b37/reports/server96/r1)

表 VII 的 ID-Linear 按 80 条公开空载轨迹标定，0.70349 N 对 1.41 N。四轴中只有一轴非约束系数为负，原文为两轴。ID-Friction、GMO 的摩擦回差参数、自动增益和误报阈值没有唯一来源。另从[图 10](baselines/fig10/reference/current_torque.png)的实际电流辨认出 −X 与 −Y 测试轨迹各前 500 步，公开模型的驱动量曲线仍有明显偏差。[基线说明及对照图](baselines/README.md)

## 3　项目验收快照

- 个人电脑从 main 44ffc12 独立分出。旧目录 1,737 份既有文件无变化，另见 19:04:09 新增 test_detail.tsv。其 8,322 项记录均对齐旧 TensorBoard，创建进程不明，已单独登记，[没有作为新训练](materials/protection.json)。
- [第二平台 6df2d40](https://github.com/kaiwen123-yang/NeuralActuator/tree/6df2d40531f4d9c026278d41e310aae8cc06c50e/reports/dev2/dev2-20261211-pm)于 19:20:16 记录 26,906 条连续训练事件，第 26,900 轮第三轴准确率 100%，受限 200 g 的 Force 为 0.313 N。269 次测试均未通过完整力条件。19:10:52 的 best_train raw 快照在四条轨迹上 5,062 帧全对，最大 Force 0.31703 N。该运行未见真实退出码。
- [服务器 8bcd0f1](https://github.com/kaiwen123-yang/NeuralActuator/blob/8bcd0f13999f243641c3c4a80b94bf58210c5037/reports/server96/STATUS.md)于 19:27:31 报告 W1 第二次资源预检通过，128/256/320 步各 2 次有效更新，整卡采样峰值 5.44/13.45/29.45 GiB。共 12 次尝试，其中 6 次被原优化器跳过。首轮预检失败保留。
- [服务器 622a73f](https://github.com/kaiwen123-yang/NeuralActuator/blob/622a73f819f767360abcc35e8250f903365f4b45/reports/server96/STATUS.md)显示，19:38:25 的 S1 三窗检查通过，整卡峰值 9.44/25.45/57.46 GiB，82 次尝试中 76 次被原优化器跳过。预检的跳过比例不能外推到正式课程。19:38:29，W1 从头训练已启动，[原始运行清单](https://github.com/kaiwen123-yang/NeuralActuator/blob/622a73f819f767360abcc35e8250f903365f4b45/reports/server96/r2/W1/manifest.json)标记 W1-weight_all-znegww3m，正式训练与双轨评估通过 0/15 项。
- [19:43:57 的 W1 记录](https://github.com/kaiwen123-yang/NeuralActuator/blob/f0109b4d5a27b3a19fcc8c650df76d9fb53b2b24/reports/server96/r2/W1/progress.json)显示零基 0–99 共 100 个训练损失事件，当前 128 步，第 99 轮损失 118.08054。未记录完整测试、退出或正式权重，不能据此确认每次优化器均已更新。

[验收状态](crosscheck/status.json)与[负面测试](crosscheck/tests.txt)分开。当前完整验收为 0/8 条训练链，不能据此给整篇论文标注进度比例。原始输出和模型留在原设备，不生成本地压缩包。

论文原文与数字来自 [Dou 等，NeuralActuator，arXiv v2](https://arxiv.org/html/2607.11734v2)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本文中文表述、汇总、核对、差值及重建为项目整理。原文数据、发布模型、训练快照与诊断分列。
