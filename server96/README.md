# D54 运行说明

用途为 [NeuralActuator 论文 v2](https://arxiv.org/html/2607.11734v2) 的七条原始训练链。作者版本为 [3926da3](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator)，实验工具从 2466c99 分出。只导入已有的文件清单、数据划分、滚动指标及交叉核验函数。不得运行原八链调度器。R2-M、独立修正实验和实机均在范围外。

## 检查现场

从项目区 `/root/autodl-tmp/neuralactuator-server96` 执行。状态读取不触发训练。

```bash
bash project/server96/status.sh
tail -n 20 logs/queue-*.log
cat state/events.jsonl
cat reports/r2/W1/manifest.json
cat reports/r2/W1/progress.json
```

清单在相应阶段产生。初次 JIT 或还没有 TensorBoard 训练事件时没有进度文件。训练日志与事件可通过 `runs/<run_id>/console.log` 和 `runs/<run_id>/code/NeuralActuator/outputs/logs_*/run_*` 复核。报告中的峰值是采样值，不能作为连续时间的精确上界。

## 新服务器准备

1. 检查 NVIDIA、NUMA 拓扑、可见进程、cgroup 的 CPU 与内存上限、共享内存及磁盘。当前设备 GPU 0 靠近 CPU 0–51，训练使用 0–21，给其他任务和观察程序留下余量。新设备按实测覆盖 NA96_AFFINITY，绝不清空其他任务和缓存。
2. 使用独立实验区，创建 project、upstream、assets、py310、cache、state、tmp、logs、daily、diagnostics、reports、runs。project 是本分支，upstream 是固定作者 Git 检出。11 份 pkl 放入 assets 下，通过哈希前禁止加载。assets/environment.txt 为首次部署所用个人电脑 Python 3.10.22 的 R1 pip freeze。环境锁、权重摘要和源文件摘要留在 reports/server96/r0。可在独立前缀用 python -m pip install -r 安装锁定包，执行 pip check，导出 state/freeze.txt。全部环境变量仅在子进程内生效。
3. 仅全新队列首次执行下方命令。若已有训练或退出记录，先核对 PID、日志、清单和原退出码。脚本有独占锁，不接受重复运行中的训练或将旧权重当作完整续训。工程失败保留首次现场。诊断和训练目录均采用唯一后缀，不复用失败的临时输出。

```bash
tmux new-session -d -s na96-original -c "$PWD" 'bash project/server96/run.sh > logs/queue-$(date +%s).log 2>&1'
```

## 核验与调度

- R0 检查作者提交、643 个文件、485 个 CSV、11 份权重、16 份配置和划分。EGL 实际渲染 OMX。JAX 只允许 CUDA，执行编译与矩阵乘法同步。以 Python 3.10 的锁定依赖运行。路径、资源、命令和环境见每次运行的 launch.json。
- R1 运行作者的两个 MJX 评估器任务组。9 条载荷和空载、12 条六方向和参考，逐一核对 CSV、NPZ、JSON、任务名称、时序和误差，对照第二平台数据。R1 不计入正式训练。
- 诊断用独立目录和单独的 Python 进程。每个配置在同一进程保留优化器、模型、EMA、采样器和三种已编译对象。通过外围迭代器选择对应原课程的形状，使用作者的 train_step 做每窗两次实际改变参数的更新。记录作者优化器拒绝的尝试，按原逻辑继续采样，拒绝的尝试不计入这两次。记录 lowering、XLA 编译、首次与再次同步、有限值、梯度跳过标志和参数变化。诊断编号仅用于选形状。预检不运行正式的几千轮历史或每百轮评估，因此两类峰值分别统计。诊断结束后重新核对原文件哈希。
- 训练只从七链白名单取任务，执行 bash scripts/train_配置名.sh 0。每项是独立 Git 工作树。父参数的路径、散列与原始加载日志均核对。遵循原早停和原训练上限，无墙钟停止条件。每次训练退出后立即核对权重。保存的周期 last 与训练正常结束时的最终参数分列，不能把两者视为必然相同。Franka 原模型没有特征归一化统计，按不适用处理。
- 发布说明指定本范围使用 best_test，评估器显式传入路径。原脚本默认的 best_val 不用于替换它。EMA 使用评估器的 use_ema_params 选项，独立评估文件仅多此开关。W3 主结果为 EMA，其他任务同步保留原参数与 EMA。任何评估失败单列。诊断、权重校验或训练失败不会触发降配重试，缺父权重的子任务跳过。
- 表 IV 对应六向任务及六条参考，100、300、500 步。表 V 对应七项载荷，100、300、600 步，另列两条空载。主指标为每轴关节 MAE、单指 MAE 和三轴分量绝对误差均值，各任务等权。全程、主轴、Fz、门控、切换和标签分段均为补充。缺失力按原程序映射为零，未标载段无法保证物理上无接触。门控以概率大于 0.5 和力模大于 0.01 N 统计。轨迹与力均来自 MJX 滚动。
- 一次只启动一项 GPU 训练，独立 CPU 进程根据 Linux inotify 收到的日志写入、任务状态与退出事件读取 TensorBoard、生成图和日档。跨日后第一条训练事件落入新日档，不设定时任务。仅单卡单进程量过最大训练形状，不推断多个进程同时测试和编译的安全性。XLA 编译缓存位于实验区，诊断按配置单列，正式程序使用独立目录。训练采样为 1 秒，诊断约 0.1 秒。AutoDL 的 GPU PID 可能处于宿主命名空间，GPU 空闲后出现的唯一计算 PID 对应本次进程。RSS 是进程树，CPU 百分比按每核 100% 计算。cgroup 数值含可回收缓存。
- 在发布电脑的本分支用 python server96/collect.py 仅取回公开范围。检查 git diff、未跟踪文件和内容后提交推送，核对远端分支。--push 模式仅在远端与本地起点一致、暂存区空、报告通过路径和内容检查时提交核验过的文件。不会上传原始轨迹、原始日志、pkl 或密钥。D54 直接访问 GitHub 时使用 AutoDL 官方学术加速。发布电脑的 publish_events.py 通过单条 SSH 连接等待本队列的里程碑通知。它只在事件到达后收集和核验公开文件，队列结束或连接断开即退出。未使用计划任务、定时轮询或开机自启。若发布电脑离线，服务器仍保存日档，恢复连接后可在本机运行 python -B server96/publish_events.py 接收最新状态和后续事件。
