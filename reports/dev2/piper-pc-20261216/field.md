# PiPER H 电脑端复查与下一次采集

本目录的程序没有执行控制的入口。现有操作面板和相机程序仍属原项目。采集程序可以与只读观察并存，检测到主机发送时，静态验收程序拒绝将这段数据记为无发送的静态会话。

## 被动检查

在第二开发平台项目根目录手动执行。以下入口申请一个新目录，至多记录 120 秒，不改变接口配置。旧文件不会被覆盖。只需要复核已留存会话时，从第二段开始。原始目录、启动标识和图像不提交。

```bash
cd "$HOME/research/NeuralActuator"
python3 -IB native/piper_listen.py --seconds 60
```

把输出的首行目录作为 `SEGMENT`。在项目内读取单独的一次记录和核对结果。

```bash
source native/activate.sh
python -B native/piper_passive.py "$SEGMENT"
"$HOME/research/OSCBF-research/envs/piper-sdk/bin/python" -IB native/piper_codec_check.py "$SEGMENT"
python -B native/piper_physics.py "$SEGMENT/review/feedback.npz" --out "$SEGMENT/nominal"
```

- [记录器](../../../native/piper_listen.py)输出会话标识、时间关系、接口计数和压缩 CAN 原件。只在正常结束后封存，提前中断时内存中尚未写盘的数据不能恢复。程序不提供紧急停止功能。
- [检查程序](../../../native/piper_passive.py)输出 summary.json、feedback.npz、inputs.sha256。t_ns 是查询时刻，source_ids 和 source_ns 给出其 20 路来源。history9 和 position8 是索引。数组包含弧度、总开度米、两种电流计数、速度候选量、驱动位置计数、电压、温度、状态等。没有控制目标或外力列。手臂不静止时不使用静态模型检查结果。
- 如需重新检查 12 月 16 日三段，在保留原件的电脑上设置三个本地路径 A、B、C，对新目录执行下列命令。A、B、C 的正式结果子目录统一为 checked。review 中的初次试算保留作对照。第二条测试使用固定数据进行原特征核对。

```bash
python -B native/test_piper_passive.py
NA_CHECK_OMX="$(cat "$NA_RUNS_DIR/records/current-r1")/upstream/NeuralActuator" python -B native/test_piper_offline.py
python -B native/piper_prepare_proof.py "$A" "$B" "$C" "$NEW_REPORT"
```

## 第一次动态采集前要补齐什么

1. 由现场人员确定时间和操作人，复核安装、工作区、支承、急停条件、负载、固件、限位和唯一指令源。保留现有设备保护。不从历史零位读数推断当前状态。旧项目有 J2 异常记录，不自动回零或复现故障。
2. 先确定唯一控制程序如何同步记录指令。保留请求值、限幅或插值后的实际目标、逐帧提交时间与结果。记录器本身不产生目标。禁止在现有控制程序之外另起一个发送器来凑齐数据。旧示教、旧命令和新反馈不能混合。
3. 首先安排单条、无外部接触、现场可随时终止的同源记录，用于验证符号、速度、开度、时钟和命令关联。交叉检查实际关节位移、电机侧速度、夹爪开度及命令回执。按实际工况确认各信号允许年龄，再决定能否扩大采集。
4. 已知质量与支撑区间得到独立确认后才能建立名义重力标签。静止悬空的基座竖直方向标签才有明确的重力解释。运动中要注明惯性影响。横向接触需要标定、对时、变换到基座系的外部参考和匹配的无接触记录。没有三轴参考不报告三轴估力精度。先进行离线和实时旁路验证，后续再安排抓放。
5. 采集按轨迹划分，不能随机拆相邻窗口。原论文附录 A 每个条件 10 条，按 8/1/1 分配。具体任务、载荷与可执行边界以 PiPER 实测为准。已有[采集规范和模板](../dev2-20261211-pm/acquisition.md)及[两组策略记录表](../dev2-20261211-pm/table-xiii.md)可续用。

## 同源目标核验接口

[目标配对程序](../../../native/piper_targets.py)仅离线读文件。它需要操作者选择的控制程序在同一次采集中独立生成以下文件。当前没有接入任何运行中的控制服务。

| 文件 | 最小要求 |
|---|---|
| commands.jsonl | 单个会话内逐行记录 id、kind（arm 或 grip）、source、requested、actual、start_ns、submitted_ns、frames、result。实际关节目标用弧度，开度用米 |
| tx.csv | 每条底层记录包含 command_id、can_id、data、start_ns、end_ns、result、error。目标必须与按次序提交的字节一致 |
| controller.json | 控制端独立记录 boot、session（本次目录名）、device（can0）、clock（monotonic_ns）、commands_sha256、tx_sha256。此记录不能事后从无关会话拼接 |
| session.json、before.json、after.json、passive.csv.gz | 同目录的接收端原件和时钟证据 |

仅接收完整的纯位置命令段。接口发送计数须与逐帧日志总数相符，未解释的模式指令、缺少开度目标、跨启动、丢包和过期目标均被拒绝。以较早的内核接收时间和本段时钟映射误差筛选已完成的目标，排除新指令正在提交的时刻。程序要求明确给出两个目标年龄上限，不替用户选现场控制阈值。可用 `python -B native/piper_targets.py --help` 查参数。

生成的候选只证明日志有可供核对的时间关系。candidate_indices 引用完整反馈行，feedback_rows 指向有目标的行。主机提交不证明固件执行。新鲜度、控制器确认、方向标定、指令来源、外力标签和轨迹划分需另行验收。即使候选完整也不会取得训练或运动权限。
