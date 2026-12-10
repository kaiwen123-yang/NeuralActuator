# R2 · 原配置从头训练和微调

2026-12-10 20:32:41 启动串行队列 queue-AKzmR8H3，首链运行标识 NA-R2-weight-YQEk7PpK。R1 七组复核通过后，从随机初始化运行 weight_all，种子 0、批量 16、72 条训练轨迹、59,870 帧，验证 7,723 帧。作者配置的课程为 128、256、320 步，首阶段上限 100,000 轮，按原测试标准早停。未改网络、损失、训练数据、批量、学习率、物理参数和轮数。

**第 100 轮为训练中途检查。** 九任务全程测试 J1–J4 分别为 47.52、28.82、56.47、19.31°，单指为 22.56 mm。所有任务未通过原始早停条件。训练仍在进行，未把中间权重作为完整训练结果。已另存该轮 best_test 权重，SHA-256 为 7dcfd715fa5171cb0aa4ce598fe00b03fda81b08a58586dd77f537ffa2593d74。

[进度与配置摘要](weight_all/progress.json) · [训练标量](weight_all/scalars.tsv) · [训练进程资源](weight_all/process.json) · [进程采样](weight_all/process.tsv) · [整卡采样](weight_all/training_gpu.tsv) · [R1 整卡采样](weight_all/r1_gpu.tsv)

## 资源决定与故障

20:41:02 的快照有 110 条有限训练损失。记录间隔中位数 2.467 秒，含验证及测试在内的更新间隔均值 3.387 秒。第一条训练事件后整卡 GPU 平均利用率 91.3%，峰值 100%。训练进程显存峰值 4,458 MiB，常驻主存峰值 7,041 MiB。两个同等任务的显存需求已超过 6,144 MiB，保持单进程。长窗口和批量 32 的峰值仍未测到。未记录逐步梯度范数。

**主机内存事件。** 首次编译前交换空间已满。20:33:18，Linux 在全局内存不足时终止了另一个此前已运行的 Python 3.11 进程。训练进程当时显存约 206 MiB，主存正在快速增长。未确定该进程用途、恢复情况或未保存工作影响。未重启该进程。后续把本队列及其子进程放进独立的临时用户内存控制组，将本项目 OOM 优先级调为最先回收。迁入前已有的内存页仍计入原组。首次编译后的新增内存上限先设 3.5 GiB，确认常驻主存回落至 2,925 MiB、主机可用 9,697 MiB 后改为 7 GiB。未调整系统交换空间、驱动或其他应用。

## 训练依赖与选模

| 编号 | 原始链及顺序 | 用途 |
|---|---|---|
| R2-W | weight_all → weight_all_ft1 → weight_all_ft2，另由 weight_all 分支至 no_load_no_gripper_ft | OMX 载荷与固定夹爪迁移 |
| R2-S | force_sensor | 六方向测力 |
| R2-F | no_load_no_gripper、no_load_with_gripper | 两种空载 |
| R2-M | motor_condition | 第三轴受限识别 |
| R2-O | so101_weight | SO-101 六任务 |
| R2-P | franka_lift_hold → ft1 → ft2 | Franka 五载荷 |
| R2-U | lift_hold、pick_place | 举持和抓放子集 |
| R2-X | so101_extended → so101_extended_ft | SO-101 十任务扩展 |

每条链有独立的固定版工作树。每个恢复点检查父权重，链末保存 SHA-256。原版工况使用 best_train，其他主要项用 best_test，有 EMA 则额外单列。自训评估从实际生成的检查点读取，不加载发布模型填充。每轮输出、TensorBoard 和配置保存在本地。中断时保留失败树，不将只有参数的快照称为等价续训。

![训练和验证损失](weight_all/loss.png)

![整卡显存与利用率](weight_all/resources.png)
