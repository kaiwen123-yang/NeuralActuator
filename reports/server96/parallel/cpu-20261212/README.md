# D54 CPU 并行汇总与编译缓存准备

2026 年 12 月 12 日，北京时间。作者训练仍在原有 GPU 进程中执行。CPU 工作用于读取测试记录、制作图表、比对跨机结果，以及为同一链的后续预检准备可复用的编译文件。

## 同一输入的耗时

每批输入冻结后分别运行三次串行和三次并行，使用六个低优先级 CPU 进程。每次都核对所有输出的 SHA-256 和结构化摘要。计时包括汇总与写表，第二批还包括画图和 PNG 编码。排除了复制输入、正式训练与原版测试。批次间有新的原始测试记录写入，分别进行组内对照。

| 处理内容 | 训练期测试记录 | 输出文件 | 串行中位数 | 并行中位数 | 同批速比 |
|---|---:|---:|---:|---:|---:|
| [六项任务及两组 R1 的表格](measurement.json) | 352 | 24 | 0.1953 秒 | 0.1244 秒 | 1.57 倍 |
| [六项任务及两组 R1 的表格和图](render-measurement.json) | 353 | 30 | 1.6326 秒 | 0.3915 秒 | 4.17 倍 |

两批均未增加 cgroup 的 CPU 限速次数。含图批次的输出共 24 张表和 6 张图，所有文件在串行、并行时一致。完整批次少用约 1.24 秒。实际运行中多数事件只有一项新测试，处理时间与批量对照有别。原有训练进程无需等待本次新增的工作，不能把这组速比用来换算训练完工日。

## 在训测试记录

图上方按零基训练轮号展示 Test_Window 下的关节指标，虚线为训练课程切换处。下方使用最近一次测试的 Test_Task 分项。训练窗口和测试窗口分开标记。原始日志中的 Grip 与 Force 字段原样保留，不据此推断单位或额外的训练监督。均值趋势按训练阶段分别统计，相邻两个五测区间不完整时不算差值。

| 编号 | 含义 | 固定窗口图 | 最近逐任务明细 | 阶段对照 |
|---|---|---|---|---|
| W1 | 载荷首训 | [关节 MAE](training/W1/joints.png) | [各窗口](training/W1/latest_tasks.tsv) | [分任务](training/W1/task_trends.tsv) · [总体](training/W1/stage_trends.tsv) |
| F1 | 固定夹爪空载 | [关节 MAE](training/F1/joints.png) | [各窗口](training/F1/latest_tasks.tsv) | [分任务](training/F1/task_trends.tsv) · [总体](training/F1/stage_trends.tsv) |
| F2 | 活动夹爪空载 | [关节 MAE](training/F2/joints.png) | [各窗口](training/F2/latest_tasks.tsv) | [分任务](training/F2/task_trends.tsv) · [总体](training/F2/stage_trends.tsv) |
| P1 | Franka 举持 | [关节 MAE](training/P1/joints.png) | [各窗口](training/P1/latest_tasks.tsv) | [分任务](training/P1/task_trends.tsv) · [总体](training/P1/stage_trends.tsv) |
| U1 | 举持子集 | [关节 MAE](training/U1/joints.png) | [各窗口](training/U1/latest_tasks.tsv) | [分任务](training/U1/task_trends.tsv) · [总体](training/U1/stage_trends.tsv) |
| U2 | 抓放子集 | [关节 MAE](training/U2/joints.png) | [各窗口](training/U2/latest_tasks.tsv) | [分任务](training/U2/task_trends.tsv) · [总体](training/U2/stage_trends.tsv) |

阶段结果不参与选择最优权重，也不替代最终 raw 和 EMA 评估。每个 summary.json 记录运行身份、输入内容摘要、输出哈希、日志缺失和非有限项。后续若同一轮追加了明细，输入摘要变更也会触发刷新。训练内的测试记录由原观察器批量落盘，因此图表可能晚于实时训练进程。

## 跨机比对

- [载荷公开权重](release/W1/coverage.tsv)覆盖 45 个任务窗口和 540 个比较值。
- [外力公开权重](release/S1/coverage.tsv)覆盖 54 个任务窗口和 648 个比较值。
- 两组均逐格核对了先前存在的跨机差值，合计 693 个，全部一致。其余列包含派生统计。这里的 1,188 个值并非论文单元数，也不代表 S1 重训成功。
- 后续收到正式评估回执后，按任务、轨迹来源、长度、窗口和参数版本比对。缺少参照时保留缺项原因。W4 的父权重仍来自 W1，空载的可比参照另列为 F1。

## 同版本微调缓存

[隔离检查](cache-check.json)使用 P1 私有缓存的两份单任务评估文件及一份验证文件，共 4,417,443 字节。只在临时目录测试副本，核对摘要、不覆盖已有文件、拒绝符号链接和设备漂移。训练步骤编译文件、优化器和任何模型参数均不在跨任务复制范围内。

[缓存状态](cache.json)只覆盖 P1→P2、P2→P3、W2→W3、X1→X2。原派发器已接纳候选、写出隔离预检启动记录后，复核父训练和双评估退出、选模哈希、作者源码与数据、MuJoCo 和 MJX 3.10.0 依赖、设备及驱动。目标只允许为该子任务新建的私有缓存路径，不覆盖已有条目。W1 的 3.17.0 缓存不会传到 W2。

[JAX 持久编译缓存说明](https://docs.jax.dev/en/latest/persistent_compilation_cache.html)列出了计算图、jaxlib 版本、编译选项及设备信息等匹配条件。复制时保留文件原键，是否复用由 JAX 判定。文件被准备或读取均不能单独证明缓存命中。首个适用子任务还未入场，尚无实测节省时间。

## 部署与查看

两个进程都清空 CUDA 可见设备、设置 CPU 后端和单线程数学库，使用 nice 18。调度由文件变更事件触发，联合队列结束后退出。未设置定时任务。已有 GPU 程序、训练 YAML、预检和资源准入条件未变。

| tmux | 执行提交 | CPU 逻辑核 | 程序 |
|---|---|---|---|
| na96-cpu-reports | b3a359f68bb8 | 88–93 | [计算](../../../../ops96/cpu_reports.py) · [曲线](../../../../ops96/cpu_curves.py) · [跨机核验](../../../../ops96/cpu_final_compare.py) |
| na96-cpu-cache | 1c430d2dd0df | 85 | [缓存准备](../../../../ops96/cpu_cache.py) |

两套程序由 [cpu_run.sh](../../../../ops96/cpu_run.sh) 启动。部署参数分别为 `tables listen` 和 `cache listen`，启动前用各自的 `check` 子命令核验。首版纯表格进程已由含图版本接替。查看 [分析状态](analysis.json) 或执行以下只读命令。

```powershell
ssh d54 "cd ~/autodl-tmp/neuralactuator-server96 && cat reports/parallel/cpu-20261212/analysis.json reports/parallel/cpu-20261212/cache.json"
```
