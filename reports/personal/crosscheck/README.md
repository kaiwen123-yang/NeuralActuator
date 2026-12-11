# 三平台离线结果核验

**本次验收保留为未通过。** 正式 R2 已核齐 0/8 链、0/16 份配置。两次失败的载荷首训、同一在训工况的三次冻结评估、服务器输入与诊断、已启动的 D54 载荷首训、发布模型评估分别列账。8 和 16 是原版自训清单的分母，不能换算成论文完成比例。

[逐配置结果](jobs.tsv) · [机器可读证据](status.json) · [50 项测试输出](tests.txt) · [只读入口](../../../personal/crosscheck/audit.py) · [配置、选模和任务清单](../../../personal/crosscheck/protocol.json)

## 2026-12-11 北京时间，输入与核验结论

| 来源 | 实际读取内容 | 核验结论 |
|---|---|---|
| [main 44ffc12](https://github.com/kaiwen123-yang/NeuralActuator/tree/44ffc12d3b288c44d6e182362c52f4722054731e/reports/phase1) | R0、R1、R1-D、失败事件与本地原件 | 11 份发布权重、46 份滚动 NPZ、21 份直接前向 NPZ 和对应日志重算 SHA-256。两份训练日志、事件表和 4 个失败现场检查点也与已提交记录一致。12 月 10 日 21:03:40，`NA-R2-weight-spWRrjM9` 训练及队列均退出 1。 |
| [dev2 2466c99](https://github.com/kaiwen123-yang/NeuralActuator/tree/2466c99312829ede189e8458c14509305a47cda8/reports/dev2) | 独立 R0、R1、R1-D、载荷故障及工况进度 | 12 月 10 日 22:28:57，`NA-R2-weight-YQEk7PpK` 训练及队列均退出 1。两份 W1 的最后成功轮次均为零基 1999，首次 256 步更新失败，退出后未评估。 |
| [dev2 工况快照](https://github.com/kaiwen123-yang/NeuralActuator/tree/2466c99312829ede189e8458c14509305a47cda8/reports/dev2/motor-xi-20261211) | 12 月 11 日 10:45:44，`NA-R2-motor-tqxGtdns`，控制台 15,800 次更新 | `checksums.tsv` 中 7 次 CPU 评估的退出码均为 0。核对 14 个输出 JSON、28 条任务记录与 140 个窗口。其中 1 组为发布模型，6 组来自 3 个中途模型的普通参数和 EMA。每组重复使用同 4 条轨迹的 5,062 帧。`best_train` 两轨均全部分类正确，最大单任务力 MAE 分别为 0.37238、0.37684 N。原力阈值 0.25 N 未通过。提交时间 11:11:15，未见本链终止事件或最终选模证明。 |
| [dev2 4aa6032](https://github.com/kaiwen123-yang/NeuralActuator/tree/4aa60322da0c8a1be19594fc186f2a62110efede/reports/dev2/dev2-20261211-pm) | 19:18:31 提交，18:44:29 和 19:10:52 又两次冻结 | 与上午是同一训练运行。18:44 的 `best_train raw` 推定第 25,979 轮，12 帧误报、0 漏报、受限 200 g 三轴 MAE 0.31861 N。19:10 该轨推定第 26,500 轮，误报和漏报均为 0，三轴 MAE 0.31703 N。19:16:42 读数为 26,832 个训练事件。 |
| [dev2 6df2d40](https://github.com/kaiwen123-yang/NeuralActuator/blob/6df2d40531f4d9c026278d41e310aae8cc06c50e/reports/dev2/dev2-20261211-pm/status.json) | 19:20:16 状态，19:21:04 提交 | 26,906 条训练事件，零基最后一条为 26,905。第 26,900 轮训练内测试 J3 全对，受限 200 g 力 MAE 显示为 0.313 N。269 次测试中 132 次位置通过、139 次分类通过、86 次两项同时通过、0 次全部力通过。运行仍有活动状态，`exit_code=null`，训练和正式评估均无最终退出凭据。 |
| [server96 29bdbcc](https://github.com/kaiwen123-yang/NeuralActuator/tree/29bdbcc7fcedf16cbf0585abc2c426d163dc0d39/reports/server96/r0) | 12 月 11 日 18:53:33 的 D54 输入清单，18:55:04 提交 | 对照本机独立读取的作者固定树，643 份源码与数据、485 条 CSV 路径及 474 份不同内容、11 份发布权重摘要、16 份 YAML 及其原始分配全部一致。此提交只增加 10 条自身路径，沿用 dev2 的文件未计为 D54 输出。已核验服务器分工 7 链 15 项，`external-M` 对应 dev2。该提交尚无正式训练结果，无法推断实时进程。 |
| [server96 40bc6db](https://github.com/kaiwen123-yang/NeuralActuator/tree/40bc6db5fd6585a356869342247e364b45f22cc0/server96) | 19:09:43 发布的工具与说明 | 相对 29bdbcc 仅增加 14 份外围程序和说明，`reports` 与 `daily` 没有新结果。诊断入口、队列和观察脚本的存在均未作为实验运行证据。 |
| [server96 ce950dd](https://github.com/kaiwen123-yang/NeuralActuator/blob/ce950ddac5fb777ec2d4cfb33f230f188da95729/reports/server96/r0/weight_contents.tsv) | 19:13:23 发布的数组清单 | 本机先按锁定文件 SHA-256 校验，再独立计算[11 份权重的 22 棵参数树](release_trees.json)。普通参数与 EMA 均有限，同一文件两者的布局一致。数组内容哈希、布局哈希、参数量和归一化维数与 D54 逐项一致。此时未见 D54 诊断表、R1 评估或正式训练清单。 |
| [server96 420845f](https://github.com/kaiwen123-yang/NeuralActuator/tree/420845f3234b58c5c3e0deb7f6d9e1e5a6cd3b37/reports/server96/r1) | 19:16:52 提交两组 R1 及环境记录 | 核对 GPU、EGL 与 16 个关键依赖版本。9 条载荷和 12 条六向及参考共 15,037 步、99 个窗口，均为 MJX 滚动。核对 693 个 dev2 差值、342 个原文单元、各窗口门控分母与全程混淆矩阵。表 V 有 7/126、表 IV 有 23/216 个单元处于原表显示末位半单位内。日档记录 19:14:38 开始 W1 形状诊断，此提交尚无诊断结果或正式训练清单。 |
| [server96 49b17a2](https://github.com/kaiwen123-yang/NeuralActuator/commit/49b17a2c14ace5ab1f21646db251abb7263d2928) | 19:18:55 更新诊断脚本 | 该提交仅改 5 份程序及说明，修复 `at` 传参冲突，区分优化器尝试、拒绝与实际参数变化。尚无诊断输出或正式训练进度可读。 |
| [server96 8bcd0f1](https://github.com/kaiwen123-yang/NeuralActuator/tree/8bcd0f13999f243641c3c4a80b94bf58210c5037/reports/server96/diagnostic) | 19:28:18 提交，R0 于 19:19:11 重发 | 新 R0 的文件、数据、分配和配置摘要均未变。两次 W1 诊断退出码为 1、0，后一次达到每窗两次有效更新。S1 在 19:27:31 启动预检，仅见日档。没有正式训练清单。 |
| [server96 622a73f](https://github.com/kaiwen123-yang/NeuralActuator/blob/622a73f819f767360abcc35e8250f903365f4b45/reports/server96/r2/W1/manifest.json) | 19:39:34 提交，19:38:26 复核，19:38:29 启动 W1 | `W1-weight_all-znegww3m` 对应项目代码 `8bcd0f1` 和作者代码 `3926da3`，种子 0，批量 16，随机初始化。配置、划分、环境文件、启动命令与运行编号一致。清单状态为 training，尚无轮次、训练退出码、评估退出码或模型哈希。其余 14 项为 pending。 |
| [server96 533f6d1](https://github.com/kaiwen123-yang/NeuralActuator/blob/533f6d1bf760e618b6fd9c79a7a69ac4e636c2fc/reports/server96/r2/W1/progress.json) | 19:41:43 的快照，19:41:47 提交 | 同一 W1 已记录零基 0–9 的 10 条连续有限损失事件。里程表公开第 0、9 轮，其中第 9 轮训练损失 136.22610，最近验证为第 0 轮的 175.12228。仍为 128 步，测试次数 0。正式训练整卡与进程峰值分别采样到 5,577.44、4,934 MiB。无正式退出或评估证据。 |
| [server96 f0109b4](https://github.com/kaiwen123-yang/NeuralActuator/blob/f0109b4d5a27b3a19fcc8c650df76d9fb53b2b24/reports/server96/r2/W1/progress.json) | 19:43:57 的快照，19:44:14 提交 | 同一 W1 共 100 条连续有限损失事件，零基第 99 轮损失 118.08054，最近验证为第 90 轮的 140.26053。当前 128 步，完整测试、训练退出、正式评估仍缺。 |
| [个人分支 d684fcc](https://github.com/kaiwen123-yang/NeuralActuator/tree/d684fcc2518ccfb225261330cbde2fe082ef7e7e/reports/personal/r3r) | 19:43:57 提交 | 在个人首次推送基础上新增 158 条去重窗口及逐项来源。19 份 TSV、JSON 和日志与本地字节一致。 |
| [个人分支 5346ac7](https://github.com/kaiwen123-yang/NeuralActuator/tree/5346ac7d5dcc3fdb68af788bbe37a45afdc8a7a1/reports/personal/r3r) | 19:38:44 提交，独立 R3-R 运行于 18:50–18:52 | 3 个普通参数检查点分别计 9、5、10 条任务。实际 17,638 步、116 个项目窗口，另按作者 JSON 核对 152 个窗口。两种列表有共同项，不能直接相加。24 份本地 NPZ、模型与配置标识、脚本摘要、日志、退出码、任务与门控计数均已核验。 |

两个平台的 R1 各有 46 条、38,544 步、212 个有效窗口，各自核对原评估 JSON、逐任务来源与指标。R1-D 各有 21 条、15,037 步，dev2 另报 99 个窗口。公开提交没有远端模型原件，该平台摘要和本机原件核验的范围不同。`status.json` 中 `refs` 表示本次读取时的远程跟踪分支，个人分支的 [R3-R](../r3r/run.json) 用 `input=Git+local` 标出，18 份已提交的 JSON、TSV 与文本日志同本机逐字节一致。

### R2-M 同一运行的三次冻结

三次捕获均来自 `NA-R2-motor-tqxGtdns`、`motor-queue-B7k07Rw1`，对应上午 10:45、傍晚 18:44、晚间 19:10。每次有 7 组，按模型哈希和参数轨道去重后共 15 组，重复的公开模型和 `best_test` 不增加样本。只有四条测试轨迹、5,062 个不同帧索引，相邻帧有时间相关性。查验最新 PM 清单 81 个文件哈希、两次晚间快照的 56 条任务明细、280 个窗口、误判明细和混淆计数，以及 2,692 行训练损失抽样和 269 次测试。晚间提交提供原始评估 JSON 与 NPZ 的摘要，未上传这些原件，不能像上午的 14 份 JSON 一样复查全部原始字节。每次捕获只是训练期间的独立诊断，训练事件计数也不能证明每次尝试都更新了参数。

### D54 发布脚本检查

[40bc6db 的启动脚本](https://github.com/kaiwen123-yang/NeuralActuator/blob/40bc6db5fd6585a356869342247e364b45f22cc0/server96/run.sh#L17)传给 taskset 的 PID 为单个 `$`，本机只读查询验证其为无效参数。[ce950dd 已改为 BASHPID](https://github.com/kaiwen123-yang/NeuralActuator/blob/ce950ddac5fb777ec2d4cfb33f230f188da95729/server96/run.sh#L17)。该提交的 [measure.observe](https://github.com/kaiwen123-yang/NeuralActuator/blob/ce950ddac5fb777ec2d4cfb33f230f188da95729/server96/measure.py#L70) 返回 `at` 键，[preflight.diagnostic](https://github.com/kaiwen123-yang/NeuralActuator/blob/ce950ddac5fb777ec2d4cfb33f230f188da95729/server96/preflight.py#L44) 又同时传入 `at=now()` 和 `**result`。按此版本运行至该表达式会产生重复关键字 TypeError。本地最小表达式可复核此问题。[420845f 的服务器日档](https://github.com/kaiwen123-yang/NeuralActuator/blob/420845f3234b58c5c3e0deb7f6d9e1e5a6cd3b37/daily/2026-12-11-server96.md)已记录 PID 问题与修复。[49b17a2 的修正](https://github.com/kaiwen123-yang/NeuralActuator/blob/49b17a2c14ace5ab1f21646db251abb7263d2928/server96/preflight.py#L44)也已去掉重复的 `at`。未访问服务器，不据此推定后续运行的成败。

### D54 载荷批量 16 的资源诊断

[第一次记录](https://github.com/kaiwen123-yang/NeuralActuator/tree/8bcd0f13999f243641c3c4a80b94bf58210c5037/reports/server96/diagnostic/weight_all-oss6r5e1)于 19:17:21 退出 1。仅 1 次 128 步同步，损失 115.462247，参数最大变化为 0。该次没有保存梯度有限性标志或最终更新表，不能把缺失的标志填作成功或失败。服务器日档记录首次诊断断言失败，汇总另遇重复时间键，未见显存耗尽。

[第二次记录](https://github.com/kaiwen123-yang/NeuralActuator/tree/8bcd0f13999f243641c3c4a80b94bf58210c5037/reports/server96/diagnostic/weight_all-vr5__hso)独立初始化，19:27:31 退出 0。逐次核对事件、参数变化、Optax 的连续和累计拒绝数、窗口表、编译时间、峰值和退出记录。第二次首个 128 步损失与第一次相同，记录 `grad_finite=false` 且参数未变。这里的跳过标志无法进一步区分梯度中的 NaN 和 Inf。

| 窗口 | 尝试 | 非有限梯度跳过 | 有效参数更新 | 整卡采样峰值 GiB | 进程采样峰值 GiB | 编译秒数 |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 4 | 2 | 2 | 5.44 | 4.81 | 130.64 |
| 256 | 6 | 4 | 2 | 13.45 | 12.82 | 132.20 |
| 320 | 2 | 0 | 2 | 29.45 | 28.82 | 137.10 |

12 次尝试中 6 次实际改变参数。诊断统一使用同一进程内的窗口切换和 x64，未复走正式课程此前所有轮次。不能将这 6 次更新、窗口对应的索引或采样峰值解释为正式训练轮次、完整训练可行性或最低硬件需求。

### D54 六向测力批量 32 的资源诊断与队列启动

[S1 诊断](https://github.com/kaiwen123-yang/NeuralActuator/tree/622a73f819f767360abcc35e8250f903365f4b45/reports/server96/diagnostic/force_sensor-iwdqqwrb)的 93 条事件与 82 条同步尝试、更新清单及峰值相符。19:38:22 完成最后一次同步，19:38:25 退出 0。76 次因非有限梯度跳过，6 次参数有效更新。没有把诊断中的拒绝比例外推到正式训练。

| 窗口 | 尝试 | 非有限梯度跳过 | 有效参数更新 | 整卡采样峰值 GiB | 进程采样峰值 GiB | 编译秒数 |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 54 | 52 | 2 | 9.44 | 8.81 | 131.15 |
| 256 | 15 | 13 | 2 | 25.45 | 24.82 | 135.88 |
| 320 | 13 | 11 | 2 | 57.46 | 56.83 | 138.13 |

[预检后复核](https://github.com/kaiwen123-yang/NeuralActuator/blob/622a73f819f767360abcc35e8250f903365f4b45/reports/server96/r0/recheck.json)的 643 文件与数据哈希均未改变。[调度清单](https://github.com/kaiwen123-yang/NeuralActuator/blob/622a73f819f767360abcc35e8250f903365f4b45/reports/server96/dispatch.json)和两次通过的诊断峰值逐项相同。正式 GPU 队列限定单进程、15 项，不含 R2-M。S1 的资源诊断与训练分列。截至 19:43:57，S1 正式训练仍待执行，W1 已进入在训状态，未取得完成评估的模型。100 条损失事件无法证明发生了 100 次有效参数变化。两台电脑历史 W1 失败与 D54 独立首训共 3 个运行编号，均未计入正式链完成数。

## 统一口径与通过条件

- [核验清单生成器](../../../personal/crosscheck/protocol.py)读取[作者提交 3926da3](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator)的原始字节。先核每个 Git blob，再核文件 SHA-256。与 [D54 的清单定义](https://github.com/kaiwen123-yang/NeuralActuator/blob/29bdbcc7fcedf16cbf0585abc2c426d163dc0d39/server96/audit.py)相同，整批按路径排序，将 `[路径,文件 SHA-256]` 数组编码成无空格 UTF-8 JSON 取 SHA-256。CSV 摘要为 `ddead49803813837ac1b56724508bf1ddb57c78e63395ceaf1b9f619a00a0662`，643 文件摘要为 `7642e58d0974f5d3bc0925a1abd997e02b6f0360912860d5d49937ce32b8850d`。
- 配置内 `split_sha256` 对应 D54 每项的 `dataset_sha256`。保留 train、validation、test、train_eval 的顺序、数字序号或任务键、路径、单文件哈希以及真实重复次数，共 858 + 186 + 111 + 30 = 1,185 次分配。没有重划 Franka。每份配置都要求评估 raw 和 EMA，预期 32 份结果、222 任务次。测试轨迹会重复，不能视作 222 条独立样本。
- 训练和评估版本依据 [run_r2.sh](../../../run_r2.sh)、[eval_chain.py](../../../offline/eval_chain.py)、[原串行队列](../../../offline/serial.sh)和[独立工况队列](https://github.com/kaiwen123-yang/NeuralActuator/blob/2466c99312829ede189e8458c14509305a47cda8/native/motor/offline/serial.sh)。工况取 `best_train`，其他取 `best_test`。微调沿用组基础评估 YAML，EMA 仅附加 `use_ema_params: true`，核对日志实际选择。父文件按 YAML 的 `resume_from` 逐项核哈希，W2 和 W4 都源于 W1，W3 源于 W2。P2、P3 依次取 P1、P2，X2 取 X1。独立首训必须无父文件。
- [证据核验](../../../personal/crosscheck/evidence.py)只接受真正在运行目录生成的训练日志、模型、父子关系、原始队列顺序和退出记录、评估 JSON、逐任务来源、逐窗数值以及 NPZ 摘要。旧脚本将训练和评估置于 shell 条件内，仅成功时分别写出 `trained` 与 `evaluated`。本程序依据这些原始分支推断各阶段返回 0，并检查队列退出和外部退出文件。`event_source=shell-conditional` 区别于独立进程的直接返回码。未终止、重复、失败、缺失、未知格式均不得计为成功。
- 每个分支只读其负责的报告目录。重复的运行号、训练链、输出模型、评估文件 SHA-256 或清除排版差异后的 JSON 内容冲突均不计入。历史失败尝试单列，不阻止后来有完整原件的授权独立运行。`public_verified` 表示已交叉核对分支公开证据，`original_files_verified` 还要求匹配实际模型和轨迹。缺少原件时保留待验收。`all_r2_verified` 只涉及八条自训链，不能代替逐表数值、硬件与最终基线验收。

## 运行方法

只读脚本使用已取得的 `refs/remotes/origin/*`，不联网、不切换分支、不改运行目录。按需先在工作仓库单独执行 `git fetch origin`。默认读取 main、dev2、server96 和个人分支的最新本地快照。`--pin` 可以重放历史提交。仅重建输入清单需要 PyYAML，独立重建数组摘要需要 NumPy 和原模型读取环境。核验与测试使用 Python 3.10 标准库和 Git。输出写到标准输出，本次使用下列命令，新复查时可将目标换成独立目录。

```bash
P=../NA-runs/.na-py310/bin/python
R=../NA-runs/NA-R1-fs5CvLBA
D=../NA-runs/personal-20261211
C=personal/crosscheck
dest=reports/personal/crosscheck
"$P" -B "$C/protocol.py" "$R/upstream/NeuralActuator" | cmp - "$C/protocol.json"
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" "$P" -B "$C/release_trees.py" "$R" > "$dest/release_trees.json"
"$P" -B "$C/audit.py" --runs personal="$R" --local-r3r "$D/r3r" > "$dest/status.json"
"$P" -B "$C/audit.py" --runs personal="$R" --local-r3r "$D/r3r" --jobs > "$dest/jobs.tsv"
"$P" -B "$C/test_audit.py" > "$dest/tests.txt" 2>&1
```

本次两条 audit 命令都退出 1，`errors=[]`，`formal_candidates=[]`。0 表示八链证据齐全，1 表示未齐或存在矛盾，2 表示参数或读取错误。单元测试退出 0，包括缺链、缺模型、错误配置与父权重、训练后无评估、非零退出、旧失败队列、同结果改排版重复、服务器错误归属或划分顺序等。内存中的字段测试不生成任何训练收据。

只复查发布版 Git 证据时可以省略原件参数。重放这次四分支快照可使用以下命令。仅有 Git 记录时不会宣称已再次读取本地权重和轨迹。

```bash
python3 -B personal/crosscheck/audit.py \
  --pin main=44ffc12d3b288c44d6e182362c52f4722054731e \
  --pin dev2=6df2d40531f4d9c026278d41e310aae8cc06c50e \
  --pin server96=f0109b4d5a27b3a19fcc8c650df76d9fb53b2b24 \
  --pin personal=d684fcc2518ccfb225261330cbde2fe082ef7e7e
```

## 以后接入正式结果

对于使用原 `offline/eval_chain.py` 和 `offline/journal.py` 布局的训练，分支读取 `reports/<平台>/results/R2-<链名>/checkpoints.json` 及相对的 `<job>/<raw或ema>/artifacts.tsv`、`tasks.tsv`、`<组名>_eval.json`。原导出目录没有完整的队列和原件证明。可在持有原件的主机用以下入口只读检查。参数须取自真实文件，`R1_DIR` 指包含运行与队列子目录的根目录。

```bash
python3 -B personal/crosscheck/audit.py --runs "$PLATFORM=$R1_DIR" \
  --inspect "$PLATFORM" "$QUEUE_ID" "$RUN_ID" "$CHAIN"
```

该命令仅当原始队列正常结束、实际模型和对应评估齐全时才打印观测摘要。将其原样作为 `run-proof.json` 与 `checkpoints.json` 同目录发布即可核验公开层。对于 dev2，汇总时可以用 `--runs dev2="$DEV2_R1_DIR"` 指向已有只读原件。只传摘要时保留原件待核状态。

### 服务器专用布局

[输入读取程序](../../../personal/crosscheck/server96.py)和[运行记录读取程序](../../../personal/crosscheck/d54_runs.py)以 `reports/server96/` 为根目录。D54 使用独立的 `queue96.py`，无需转换成原八链事件或生成 `run-proof.json`。若能读取未改写的服务器实验根目录，可加 `--runs server96="$SERVER_ROOT"` 复核原件，根目录内应有 `runs/` 和 `state/`。本次只核对已提交的服务器文件。

| 读取项 | 可支持的判断 |
|---|---|
| `r0/weight_contents.tsv` | 与本机锁定发布文件的 22 棵参数树比对。SO-101 残差权重仅核验文件，不套用其他配置评估。 |
| `r1/<组名>/result.json`、`artifacts.tsv`、`tasks.tsv`、`dev2_delta.tsv` | 区分发布权重、评估配置、实际步数和逐任务误差。公开的逐项数据和未公开的原评估 JSON 字节分别处理。 |
| `diagnostic/<目录>/` | 对照进程退出、各次尝试是否改变参数、3 个窗口各 2 次有效更新、每次优化器步数变化、三个窗口及同步事件和显存记录。诊断步数不计入 R2 训练轮次。 |
| `dispatch.json`、`status.tsv`、`r2/<编号>/manifest.json`、`progress.json` | 分开记录调度、待执行、在训、训练退出、选模与评估。按原课程核查步长与训练事件，W3 主轨为 EMA，其他 D54 配置主轨为 raw。 |
| `checkpoints.tsv`、`raw/`、`ema/`、`server_queue_exit.json` | 核对每项的原始运行编号、父检查点及父运行、选模、两轨评估和服务器 15 项状态。读取原件时还对照 `state/queue.exit`、实际训练及评估退出文件、模型、原评估 JSON 和 NPZ。 |

旧失败队列不可能通过接入新服务器状态变成成功。本次没有成功的八链原件可供端到端验收，没有生成正式训练成功摘要。
