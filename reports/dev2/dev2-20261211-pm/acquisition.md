# PiPER H 离线采集与转换规范 · piper_h/1

[离线程序](../../../native/piper_offline.py)只读已有文件。当前交付为数据接口、历史读取、单位转换、验收与测试。没有 SDK 初始化、总线打开、发包、使能、相机订阅或运动入口。字段名代表当前采集层，未改变上游网络、监督和数据划分。

## 目录与基本约束

```text
<local-data>/<session>/<boot>/<episode>/<segment>/
  metadata.json
  raw/
    commands.jsonl   tx.csv   feedback.csv   raw_can.csv
    reference/       video/   clock/         calibration/
  frames.jsonl
  quality.json
  SHA256SUMS
  derived/
    windows.jsonl
```

- 使用[元数据空表](templates/metadata.template.json)和[单帧空表](templates/frame.template.json)。空值代表未确认，模板本身不能通过验收。原始数据只读保留，派生结果另存新文件。会话、开机、轨迹、连续段四个 ID 一致才能组成窗口。重新连接、软硬复位、时钟跳变、有效性中断均需另段。不开跨段窗口、不自动补帧、不重排或跨会话插值。
- metadata 记录 model=piper_h、硬件和固件、SDK、URDF 与工具配置摘要、任务和原始划分出处、采集软件版本、相机标定、时间映射、电流/速度/夹爪标定证据、每通道实测间隔、年龄预算、上下界和原始校验清单。source 取 test、historical 或 live。真实协议未确认前保留空值。max_age_ns 与 max_gap_ns 由将来同设备同工况的时序复核决定，本轮没有写入实机默认值。
- 以同一主机单调纳秒时钟记录 t_ns。保留主机墙钟、原始设备时间、换算拟合和误差范围，用于图像、传感器和异机对照。首次接收、完整接收、命令请求、最终提交、控制器接受、开始执行各为不同事件。未获得 ACK 时留空。按实际硬件确认通道延迟、同步和可持续频率，报告中位数、P95、最大间隔、时间倒退、间隙候选和丢帧证据。
- `raw/commands.jsonl` 保留 id、kind、source、requested、actual、start_ns、submitted_ns、frames、result。实际值取限幅和插值后提交量。`tx.csv` 保留 command_id、can_id、data、start_ns、end_ns、result、error。`feedback.csv` 保留 kind、id、first_ns、mono_ns、wire_first_s、wire_last_s、raw_hex、values。`raw_can.csv` 另存 can_timestamp_s、host_monotonic_ns、host_unix_ns、id、方向、远程和错误标志以及 data_hex。保留原始计数与各类冲突的解释，不覆盖原记录。
- 指令 ID 关联时验证有序三帧、完整长度、每帧提交结果和命令区间。对没有命令 ID 的接收反馈，只给时间候选。不依据最近距离用未来反馈替代当前目标。实时输入按决策时刻仅选已经提交、在有效区间且已能获得的命令和反馈，记录各自证据及年龄。BC 训练目标单列该步专家动作，禁止把专家当步待预测动作提前放入策略或冻结力估计的输入。

## frames.jsonl 字段表

| 字段 | 类型与单位 | 核验 |
|---|---|---|
| session、boot、episode、segment、t_ns、valid | 同元数据，整数 ns，布尔 | 严格单调，不能跨段 |
| q_rad、goal_rad、velocity_rad_s | 每项六轴向量 | joint1–6，目标须有实际发送，速度须核定到输出轴 |
| width_m、goal_width_m | 长度 1，m | 模式、总宽/单指及零点核定 |
| current_A、voltage_V、motor_C、driver_C | 每项六个数值 | 不允许缺值、非有限数或无标定替代值。motor_C 与 driver_C 分列 |
| drive_status、arm_status、fault_word、gripper_status | 长度 6、1、1、1，对应整数位域 | 另存完整故障码及时间，fault_free_verified 要求版本一致的人工或上游解码确认 |
| source_ns | 与上述各向量等长的纳秒数组 | 同步点不得晚于 t_ns，不得倒退或超过 max_age_ns。位置及开度的新窗口行须有新鲜反馈 |
| tx_id、grip_tx_id、tx_ns、grip_tx_ns | 分路提交 ID 和 [开始,结束] | cmd_source=host_submitted，wire_verified 为已核原始提交的证据标志。复用同一目标须维持 ID、量值和时间不变 |
| rx_first_ns、rx_last_ns | 角度组首末接收 ns | 必须包围各轴源时间并先于或等于决策时刻 |
| force_N、force_source、force_t_ns、reference_id、reference_valid | 同步 XYZ，N 或空 | 参考时标映射后与 t_ns 对齐，原始时标另存。缺真值时 force_kind=none、force_N=null。未提供力时不能标为测力任务通过 |
| support_verified、measured_mass_kg、force_frame、reference_calibration | 任务证据，按来源填 | mass_interval 要求实称物体和支撑区间，sensor_xyz 与 gauge_axis 要求校准和方向约定，使用 base_link。名义重力、单轴参考和实测三轴严格分组 |

传感器实际原件、标定质量、wire_verified 的上游依据、控制器采纳、夹爪电机等未确认字段须另外复核。软件的结构检查不能替代这些复核。机器字段中不对未观测的夹爪电机角和电流作数值填补。训练真值不能用夹爪反馈力、预测力或仅凭电流合成。对公开 OMX 数据仍由作者原加载器处理 −999，保留原时序，位置目标 t+1，训练力、工况与门控按原切片，独立评估力按 t。

## 离线转换与验收

从仓库根目录运行，运行区在 `~/research/NA-runs`。仅在已经具备真实文件、字段和校验的连续段上调用最后一条命令。输出目标必须为新文件。

```bash
source native/activate.sh
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=$(cat "$NA_RUNS_DIR/records/current-r1")
D=$(mktemp -d "$R/review/piper-audit-XXXXXXXX")
NA_CHECK_OMX="$R/upstream/NeuralActuator" nice -n 19 taskset -c 16 python -B native/test_piper_offline.py
nice -n 19 taskset -c 16 python -B native/piper_audit.py "$HOME/research" "$D/history"
nice -n 19 taskset -c 16 python -B native/piper_model.py "$HOME/research" "$D/model"
nice -n 19 taskset -c 16 python -B native/trial_ledger.py "$D/templates"
# SEGMENT 为本地已准备好的单段目录，以下命令不获取设备数据
python -B native/piper_offline.py "$SEGMENT" --out "$D/windows.jsonl"
```

1. 按声明单位、通道数、ID、原始字节与合法性检查，重复与逆序分开统计。旧流以正间隔中位数的 1.5 倍标出长间隔候选，只作排查。正式段须由同设备实际证据设定允许间隔和年龄。禁止将调度抖动直接计成总线丢包。
2. `windows` 在断点清空队列。`history9` 生成每个通道的 9×n 数组、t−8…t 时间、目标减反馈误差。无补零、无跨段。该程序提供原方法的历史组织与校验，未决定新网络维数或将其直接送入 OMX 权重。`omx36` 专门重现作者特征顺序，历史长度 8 加当前 1，与 BC 的共 8 帧分开。
3. `validate` 在首个结构错误处报告具体原因。额外证据不足时列 missing。模拟和历史记录都不会获得正式训练资格。即使 live 形式符合也只交人工核验，training_authorized 固定为 false。文件完整、物理可比、适合原论文训练和准许实机执行是不同问题。
4. [测试记录](history/tests.txt)含 22 项。涵盖有符号值、角度/宽度、负温度、故障位、短帧、时间、同 ID 配对、脏目标、未来泄漏、陈旧信号、断段、非有限值、力标签、CLI 拒绝覆写和九帧结果。使用作者代码中的 load_csv_data 与 build_features 对四条原始测试 CSV 共 5,066 个输入行逐元素核对。每条末行没有下一步目标，独立滚动总计为 5,062 帧。
