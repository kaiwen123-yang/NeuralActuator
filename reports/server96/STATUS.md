# NeuralActuator　D54 原始复现阶段报告

最近证据时间为 2026-12-14 15:27:15（北京时间）。正式训练及两种参数评估通过 **2/15** 项。训练输出已核验的配置包括 P1、P2。快照中正在处理 W4、S1、F1、P3、U1、U2。

本轮只使用 D54，目标为北京时间 2026 年 12 月 17 日 22:00。[17:57 六路实测及重训核验](parallel/throughput-20261212/README.md)已纳入新 P1 与 U1 的原始进度，之前两个旧尝试单独保留。独立评估与发布另需时间。[补位条件](parallel/backfill-20261212/README.md)。

[12 月 14 日实测](parallel/mix-20261214/README.md)区分在更新、已结束但仍占卡和诊断编译。F2 早停后经单客户端释放，退出 134，独立复算单列。

[独立 CUDA 与 MPS 混跑实测](parallel/mixing-20261212/README.md)覆盖七段负载变化。后续普通补位将比较含验证与测试耗时的每小时训练量。[调度快照](parallel/mixing-20261212/feedback.json)与正式结果分开记录。

[CPU 并行图表与核验](parallel/cpu-20261212/README.md)按测试记录更新逐任务关节图。阶段走势仅反映训练中的测试，正式结果仍采用原始选模和后续滚动评估。

[CPU 核数与训练耗时对照](parallel/cpu-scale-20261212/README.md)单独记录 U1 同一批输入在 4 核与 12 核下的编译、更新与采样耗时。诊断更新不计入原训练进度。

[后续补位与 S1 显存保护](parallel/dispatch-20261212/README.md)已随 CPU 监听器升级启用。首次正式补位前，回放数据只用来核验调度判断。

[核心训练优先与动态补位](parallel/core-20261212/README.md)已经启用。U1、U2 保留当前运行，新扩展任务在核心训练和评估期间等待。

[电脑、Orin NX 与第二平台的离线准备](preparation-20261212/README.md)独立于 R2 正式成绩。板端已用 GPU 对公开 OMX 录制输入做逐帧推理。未开展 PiPER H 实机控制。

[W1 早停及退出异常核验](parallel/w1-finish-20261213/README.md)保留原始退出码 143，独立回放与正式队列验收分列。W3 依赖 W2。

[12 月 13 日 23 时六路进度、S1 梯度与剩余工期](parallel/status-20261213-late/README.md)使用保存权重和现场速率。估算包含跑满预算与提前停止的情景。

[W1 父模型专项验收](parallel/w1-admission-20261213/README.md)通过。仅 W2 与 W4 可复用第 13600 轮 best_test。按实际可用资源补位，每项先做原窗口 GPU 预检。W1 未计入正式完成数。

## 环境和输入

RTX PRO 6000 Blackwell Server Edition，计算能力 12.0，驱动 595.58.03，初检可用 97,252 MiB。容器 CPU 配额为 25 核，内存上限 120 GiB，无交换。独立 Python 3.10.22，JAX / jaxlib 0.6.2 与 CUDA 12。首批运行使用 MuJoCo / MJX 3.17.0。原环境 GPU 同步和 NVIDIA EGL 通过。探针的默认 x64 为关闭，作者三份训练程序在加载 MJX 时均明确启用 x64，未从外围覆盖。

12 月 12 日 12:18:58 起，[后续九项预检、训练与评估](parallel/mjx310-20261212/README.md)固定使用 MuJoCo 和 MJX 3.10.0。W1、F1、F2、U2 及 P1、U1 的首次尝试使用 3.17.0。P1 和 U1 重训采用 3.10.0。实际训练以单项运行清单为准。

原始版本 3926da3。核验 643 个文件、485 条 CSV 路径、474 个内容对象、11 份公开权重和 16 份原始配置。保留原始重复和划分。Franka 训练与测试重合一组、验证与训练重合 30 份，无法用该分数证明数据独立。详见 [R0](r0/verified.json) 和 [原始划分](r0/splits.tsv)。

## 同进程滚动预检

每个配置使用各自独立进程，保留状态切换窗口。表内为 NVML 整卡和进程采样峰值、进程树 RSS 峰值及峰值 CPU 百分比。单核记为 100%。时间单位为秒，显存和主存单位为 GiB。两次同步均要求参数实际改变。原优化器跳过非有限梯度的次数另列，不能把跳过计为有效更新。

|任务|步数|批量|整卡|进程|RSS|CPU %|计算图转换|XLA 编译|首次有效更新|再次有效更新|跳过|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[weight_all](diagnostic/weight_all-vr5__hso/windows.tsv)|128|16|5.44|4.81|7.68|746|15.65|130.64|1.390|1.370|2|
|[weight_all](diagnostic/weight_all-vr5__hso/windows.tsv)|256|16|13.45|12.82|8.82|1031|15.37|132.20|2.742|2.738|4|
|[weight_all](diagnostic/weight_all-vr5__hso/windows.tsv)|320|16|29.45|28.82|10.22|762|14.08|137.10|3.724|3.426|0|
|[force_sensor](diagnostic/force_sensor-iwdqqwrb/windows.tsv)|128|32|9.44|8.81|7.73|734|15.80|131.15|1.525|1.528|52|
|[force_sensor](diagnostic/force_sensor-iwdqqwrb/windows.tsv)|256|32|25.45|24.82|9.17|868|15.15|135.88|3.049|3.047|13|
|[force_sensor](diagnostic/force_sensor-iwdqqwrb/windows.tsv)|320|32|57.46|56.83|11.11|723|14.38|138.13|3.791|3.794|11|

## 12 月 12 日并行组

初次扩容选择 6 路。W1 延续原进程。F1、F2 保留退出 134 的旧运行，在独立目录按种子 0 重新首训。S1 首次运行于第 2495 轮连续 50 次 NaN 后退出 1。独立重训状态见 S1 条目。新正式训练不接入诊断 MPS 服务。

|对照并发数|固定工作包合计秒|W1 实际事件|
|---:|---:|---:|
|4|324.92|53|
|5|304.79|51|
|6|232.66|37|

各档位执行相同数量的候选更新，并同时要求在训 W1 达到相同的最低进度。W1 实际推进量仍有差别。[对照明细](parallel/expansion-20261212/isolated-replay/widths.tsv) · [W1 进度补偿估算](parallel/expansion-20261212/isolated-replay/resident-credit.tsv) · [完整时间线](parallel/expansion-20261212/)。

## 在训模型的梯度核验

12 月 12 日上午的[六项梯度核验](parallel/gradient-audit-20261212/README.md)显示，W1、F2、U1、U2 早期批次在 CPU 上复现与 S1 相同的非有限梯度，正式检查点也显示更新跳过。上午抽查的六个批次梯度均有限。下午 P1 首次训练因 NaN 损失退出，另见[失败证据](parallel/status-20261212-pm/P1-incident.json)。累计跳过量来自检查点反推，原训练进程没有输出逐步梯度计数。

12 月 12 日傍晚，新 P1 和 U1 的两次检查点快照共复算四个完整批次，抽查的梯度均有限。见[逐批实测](parallel/throughput-20261212/replays.tsv)与[权重反推](parallel/throughput-20261212/updates.tsv)。

预检只证明所测形状在当时的资源下可执行。下表以 TensorBoard 已写入的训练损失事件确认正式训练是否跑完该轮。原始训练日志不含逐轮优化器跳过标志，无法由损失事件单独确定该轮是否改变参数。历史两台电脑均只记录到零基 1999，在 2000 轮申请约 6.52 GiB 失败。D54 的 W1 从随机初始化开始。首次外围诊断将参数未变化误判为失败，随后汇总时间键重复。保留[该次现场](diagnostic/weight_all-oss6r5e1/exit.json)，另开目录核对原始优化器跳过标志。

## 正式训练和评估

|编号|实验|原配置|父项|上限|批量|状态|最近零基轮次|首次 256 / 320|训练退出 / 主评估退出|
|---|---|---|---|---:|---:|---|---:|---|---|
|[W1](r2/W1/manifest.json)|载荷首训|weight_all|无|100000|16|达到早停，进程退出 143|13800|2000 / 5000|143 / —|
|W2|载荷第一阶段微调|weight_all_ft1|W1|30000|16|父模型已验收，等待资源和预检|—|未见 / 未见|— / —|
|W3|载荷第二阶段微调|weight_all_ft2|W2|15000|16|等待 W2 通过|—|不适用 / 未见|— / —|
|[W4](r2/W4/manifest.json)|固定夹爪空载微调|no_load_no_gripper_ft|W1|30000|12|训练中|0|未见 / 不适用|— / —|
|[S1](r2/S1/manifest.json)|六向接触外力|force_sensor|无|100000|32|训练中|4820|2000 / 未见|— / —|
|[F1](r2/F1/manifest.json)|固定夹爪空载首训|no_load_no_gripper|无|100000|16|训练中|15700|5000 / 不适用|— / —|
|[F2](r2/F2/manifest.json)|活动夹爪空载|no_load_with_gripper|无|100000|16|达到早停，释放 MPS 客户端后退出 134|16800|5000 / 不适用|134 / —|
|[P1](r2/P1/manifest.json)|Franka 举持首训|franka_lift_hold|无|9000|16|完成|8999|不适用 / 不适用|0 / 0|
|[P2](r2/P2/manifest.json)|Franka 第一阶段微调|franka_lift_hold_ft1|P1|1400|16|完成|1399|不适用 / 不适用|0 / 0|
|[P3](r2/P3/manifest.json)|Franka 第二阶段微调|franka_lift_hold_ft2|P2|5000|16|训练中|553|不适用 / 不适用|— / —|
|O1|SO-101 载荷|so101_weight|无|100000|16|待执行|—|未见 / 未见|— / —|
|[U1](r2/U1/manifest.json)|举持子集|lift_hold|无|100000|16|训练中|12916|2000 / 5000|— / —|
|[U2](r2/U2/manifest.json)|抓放子集|pick_place|无|100000|16|训练中|15336|2000 / 5000|— / —|
|X1|SO-101 扩展首训|so101_extended|无|100000|16|待执行|—|未见 / 未见|— / —|
|X2|SO-101 扩展微调|so101_extended_ft|X1|15000|16|待执行|—|未见 / 未见|— / —|

每个编号链接到独立清单。W4 使用 W1 的 best_test，W3 从首轮使用 320 步。测试参与原始选模和早停。OMX 的提示文字写 forceZ，实际判断采用任务的 Force。按作者发布说明读取 best_test，末次载荷微调 W3 以 EMA 为主。外部 R2-M 未在 D54 计分。

### W1　载荷首训

第 13800 轮满足作者早停条件，模型与计时写完后进程长时间未退出。按授权关闭该独立进程。独立 CPU 复查 9 条轨迹，末次参数通过 9/9 条早停条件。第 13600 轮 best_test 的 raw 和 EMA 已单列复核，原始队列仍保留非零退出记录。

最近记录的训练损失 0.17414，第 13800 轮验证损失 12.382。[训练事件](r2/W1/milestones.tsv)。
已完成 138 次训练中测试。最近一次为第 13800 轮，最差关节均值 0.9786°。历史最低为第 13600 轮的 0.9013°。[测试记录](r2/W1/tests.tsv)。

![训练与验证曲线](r2/W1/training.png)

待核验的失败或依赖为 RuntimeError。原始错误与资源采样保存在该次实验目录。

### W4　固定夹爪空载微调

最近记录的训练损失 0.76712，第 0 轮验证损失 1.7634。[训练事件](r2/W4/milestones.tsv)。

### S1　六向接触外力

首训已保留。[S1 梯度对照与独立环境](parallel/s1-20261212/README.md)使用官方 MuJoCo / MJX 3.10.0。最近一次[重训调度记录](parallel/s1-20261212/restart.json)为 `training`。等待、预检与正式训练分别记录。
当前训练从随机初始化独立开始，编号 S1-force_sensor-18xg3hei。原运行 S1-force_sensor-bn1cm4f2 保存在[历史记录](parallel/expansion-20261212/old-attempts/S1/S1-force_sensor-bn1cm4f2/)，二者分别计数。
最近记录的训练损失 13.219，第 4820 轮验证损失 19.52。[训练事件](r2/S1/milestones.tsv)。
已完成 48 次训练中测试。最近一次为第 4800 轮，最差关节均值 1.5401°。历史最低为第 4700 轮的 1.5186°。[测试记录](r2/S1/tests.tsv)。

![训练与验证曲线](r2/S1/training.png)

### F1　固定夹爪空载首训

当前训练从随机初始化独立开始，编号 F1-no_load_no_gripper-sfnjxv2c。原运行 F1-no_load_no_gripper-oy5x3wx8 保存在[历史记录](parallel/expansion-20261212/old-attempts/F1/F1-no_load_no_gripper-oy5x3wx8/)，二者分别计数。
最近记录的训练损失 83.544，第 15700 轮验证损失 79.983。[训练事件](r2/F1/milestones.tsv)。
已完成 156 次训练中测试。最近一次为第 15600 轮，最差关节均值 86.6885°。历史最低为第 700 轮的 1.8252°。[测试记录](r2/F1/tests.tsv)。

![训练与验证曲线](r2/F1/training.png)

### F2　活动夹爪空载

[F2 独立复核](parallel/mix-20261214/README.md)保留本次第 16800 轮早停、保存、测速和 Done 后的真实退出码 134。本次经授权释放与 12 月 12 日第一次扩容故障属于两次独立运行。CPU 复算覆盖两条轨迹，正式验收仍空缺。

当前训练从随机初始化独立开始，编号 F2-no_load_with_gripper-ejbilzih。原运行 F2-no_load_with_gripper-zw1rcl6c 保存在[历史记录](parallel/expansion-20261212/old-attempts/F2/F2-no_load_with_gripper-zw1rcl6c/)，二者分别计数。
最近记录的训练损失 0.031506，第 16800 轮验证损失 0.95476。[训练事件](r2/F2/milestones.tsv)。
已完成 168 次训练中测试。最近一次为第 16800 轮，最差关节均值 0.4011°。历史最低为第 12400 轮的 0.3045°。[测试记录](r2/F2/tests.tsv)。

![训练与验证曲线](r2/F2/training.png)

待核验的失败或依赖为 RuntimeError。原始错误与资源采样保存在该次实验目录。

### P1　Franka 举持首训

P1 新运行使用独立 CUDA、MuJoCo 与 MJX 3.10.0，按原种子 2 从头训练。原第 4471 轮 NaN 退出属于历史尝试。[重训与 GPU 预检](parallel/p1-retry-20261212/README.md)。
当前训练从随机初始化独立开始，编号 P1-franka_lift_hold-2c1knoh5。原运行 P1-franka_lift_hold-egr_mn9i 保存在[历史记录](parallel/expansion-20261212/old-attempts/P1/P1-franka_lift_hold-egr_mn9i/)，二者分别计数。
最近记录的训练损失 0.88131，第 8990 轮验证损失 0.62162。[训练事件](r2/P1/milestones.tsv)。
已完成 179 次训练中测试。最近一次为第 8950 轮，最差关节均值 2.1476°。历史最低为第 8300 轮的 1.3488°。[测试记录](r2/P1/tests.tsv)。

![训练与验证曲线](r2/P1/training.png)

主参数为 raw。[5 个任务](r2/P1/raw/tasks.tsv)共 2094 步。选中检查点 SHA-256 为 `24f1eab763289983cf8da6e4dd04ee8b4cfa4f6402c3219ed8856eec25275dbd`。
原表逐格在显示精度内的有 0 / 10，其中未覆盖 5 格。

### P2　Franka 第一阶段微调

最近记录的训练损失 0.9651，第 1390 轮验证损失 0.72047。[训练事件](r2/P2/milestones.tsv)。
已完成 27 次训练中测试。最近一次为第 1350 轮，最差关节均值 4.0317°。历史最低为第 50 轮的 1.7110°。[测试记录](r2/P2/tests.tsv)。

![训练与验证曲线](r2/P2/training.png)

主参数为 raw。[5 个任务](r2/P2/raw/tasks.tsv)共 2094 步。选中检查点 SHA-256 为 `5a48aed83ca388f1f6445332ccd9046798505ee1a00eddf28373cd523ee83c69`。
原表逐格在显示精度内的有 0 / 10，其中未覆盖 5 格。

### P3　Franka 第二阶段微调

最近记录的训练损失 1.3304，第 550 轮验证损失 0.84471。[训练事件](r2/P3/milestones.tsv)。
已完成 11 次训练中测试。最近一次为第 550 轮，最差关节均值 1.9265°。历史最低为第 50 轮的 1.5704°。[测试记录](r2/P3/tests.tsv)。

![训练与验证曲线](r2/P3/training.png)

### U1　举持子集

已在原第 6600 轮周期保存后按授权结束旧运行。独立重训使用 3.10.0、原始种子 0 和完整课程。[新运行与预检证据](parallel/u1-retry-20261212/README.md)。
当前训练从随机初始化独立开始，编号 U1-lift_hold-d7vjx6qa。原运行 U1-lift_hold-3ly_p9dq 保存在[历史记录](parallel/expansion-20261212/old-attempts/U1/U1-lift_hold-3ly_p9dq/)，二者分别计数。
最近记录的训练损失 156.2，第 12910 轮验证损失 157.7。[训练事件](r2/U1/milestones.tsv)。
已完成 129 次训练中测试。最近一次为第 12900 轮，最差关节均值 78.3191°。历史最低为第 9900 轮的 0.8203°。[测试记录](r2/U1/tests.tsv)。

![训练与验证曲线](r2/U1/training.png)

### U2　抓放子集

最近记录的训练损失 0.30199，第 15330 轮验证损失 9.9146。[训练事件](r2/U2/milestones.tsv)。
已完成 153 次训练中测试。最近一次为第 15300 轮，最差关节均值 0.8428°。历史最低为第 14600 轮的 0.6713°。[测试记录](r2/U2/tests.tsv)。

![训练与验证曲线](r2/U2/training.png)

## 论文对照与下一阶段

[R1 官方权重](r1/README.md)完成 21 条轨迹共 15,037 步。表 IV 和 V 的逐格吻合分别为 23/216 与 7/126。接触任务 300 步平均力误差与原表接近，负 Z 方向仍有约 0.202 N 的差异。七项载荷前 100 步仅有 300/700 帧标载，四项抓放均未标载。现有证据支持复算公开文件，不能确定原论文每个表格所用的精确切窗、数据版次和检查点。

尚不能进入整篇验收或冻结。仍需外部 R2-M 正式记录、作者未公开的精确实验配方与原设备试次，包括 100 g 示教、完整专家命令、策略与校准材料。原设备和 PiPER H 未执行实机动作。NX 仅做公开数据的离线直接前向。

## 现场查看

在发布电脑执行下列命令。P1 由 na96-backfill 管理，U1 和普通补位由 na96-u1-retry 管理，na96-throughput 负责协调空位和 W2、W4，na96-exit-watch 只处理日志已结束的进程。旧 na96-original 的退出记录只属于旧队列。实际进展以服务器进程和各次回执为准。

```powershell
ssh d54 "cd ~/autodl-tmp/neuralactuator-server96 && bash project/server96/status.sh"
```
