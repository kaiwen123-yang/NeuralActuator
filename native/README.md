# 第二开发平台原生 Linux 入口

**2026-12-16 · [PiPER H 电脑端被动实测](../reports/dev2/piper-pc-20261216/)**　3 段共 150 秒，363,103 帧，主机 TX 增量为零。已核对反馈、时序和 H 版模型。无同源目标和外力参考，训练窗口为零，未执行运动。

[运行和文件格式](../reports/dev2/piper-pc-20261216/field.md) · [复查结果](../reports/dev2/piper-pc-20261216/proof.json)

当前实验分支为 codex/dev2-native-20261210，原设备及其他电脑的历史成绩分别存放。根目录的 run_wsl.sh 是原 WSL 脚本，原生兼容副本及[差异](linux.patch)位于独立位置，未修改上游训练和评估器。

## 历史 R2-F 只读核验（显存不足退出）

2026-12-12 起按用户指令运行 [R2-F](../reports/dev2/motor-stop-free-20261212/)。原 motor 队列 143 已确认是人工提前终止。检查 free 的日志和训练 PID，不能重放启动命令或清除旧目录。

```bash
cd "$HOME/research/NeuralActuator"
source native/activate.sh
R=$(cat "$NA_RUNS_DIR/records/current-r1")
Q="$R/free-queue-KhCpYDRa"
cat "$Q/events.tsv" "$Q/follow.log"
tail -c 900 "$Q/free.log"
tail -n 3 "$Q/native-process.tsv" "$Q/free-gpu.csv"
systemctl --user show na-r2-free-original.service -p ActiveState,MainPID,MemoryCurrent,ControlGroup
tmux capture-pane -pt na-dev2-free
```

[启动器](launch_free.sh)仅允许一次独立 free 队列，[串行脚本](free/offline/serial.sh)核对空闲 GPU、R1 及原配置后进入既有 Linux 训练入口。原脚本依次运行两个首训，任一失败立即退出。成功后核对本链哈希并按 best_test 评估两份模型的 raw 和 EMA。[日志跟随器](free_follow.py)只处理本队列的写入和退出，不触发其他阶段。tmux 会话 na-dev2-free 只显示事件和控制台，用户服务独立于 SSH 运行，无定时任务。

## 历史 R2-W、R2-M 只读核验

R1 为 NA-R1-7u9ih7fM。原队列 queue-AKzmR8H3 在第 2000 轮首次 256 步更新时返回 1；原训练目录 NA-R2-weight-YQEk7PpK 保留。用户随后批准首次运行独立 R2-M。使用原始 128 步 motor_condition 配置。新队列 motor-queue-B7k07Rw1，新训练目录 NA-R2-motor-tqxGtdns。禁止重启旧队列、重新初始化载荷模型、重复启动 motor 或以快照冒充等价续训。

```bash
cd "$HOME/research/NeuralActuator"
source native/activate.sh
R=$(cat "$NA_RUNS_DIR/records/current-r1")
Q="$R/queue-AKzmR8H3"
M="$R/motor-queue-B7k07Rw1"
cat "$Q/events.tsv" "$M/events.tsv"
tail -c 1400 "$M/motor.log"
tail -n 3 "$M/native-process.tsv"
tail -n 3 "$M/motor-gpu.csv"
cat "$M/follow.log"
systemctl --user show na-r2-motor-original.service -p ActiveState,MemoryCurrent,MemoryHigh,MemoryMax,ControlGroup
```

读取时同时核对程序启动时间、TensorBoard 事件及模型文件时间，避免只读旧日志。原始日志、模型、配置及失败现场保存在实验区。主机与显卡内存分别看 cgroup、RSS、整卡和进程采样。

原 motor 训练当时归属于 na-r2-motor-original.service。tmux 会话 na-dev2-motor 是绑定这次队列进程的只读日志窗口，不负责启动或重启训练。SSH 断开后训练可在当前用户会话下继续，未配置开机恢复或每日任务。

## 后续依赖

- [原队列跟随器](follow.py)只能在同一队列的八链正常退出且逐链检查通过后进入 R3-R，再写原始 R4。当前队列失败后该进程已退出。[加载版本和行为验证](../reports/dev2/review-20261210/route/)。
- [独立启动器](launch_motor.sh)仅用于本次已执行的 motor 首训。原程序位于 run_r2.sh 及作者 scripts/train_motor_condition.sh。独立 [serial.sh](motor/offline/serial.sh)只接受原始七组核验结果和一个新目录。成功后调用原有 offline/eval_chain.py，先验证产生的权重，按发布口径读取 best_train，分别评估 raw 和 EMA。best_test 的保存依照原训练程序的 J3 准确率，与发布选择区分。
- [单链记录器](motor_follow.py)等待实际进程退出或日志写入。没有计划任务、自动重启或训练墙钟截止时间。写入本地每日文档和已完成链的结果，但不调用 WSL 的主分支发布逻辑。单链完成不启动其他链、R3 或 R4。未来的发布由已授权的人工会话核验后执行。
- 当前不运行 R3-I、主动改划分或改时序版本。所有原始试验和重建实现分开。实机、CAN、相机、控制服务和 NX 只按后续用户安排开展。

## 本机 CPU 复查

运行时需使用新的输出目录。下例第一条只为现有独立 motor 追加新快照，第二条从停止的载荷实验提取已存在的标量和 CPU 回放，第三条检查已有示教文件。训练活动时不再启动 GPU 任务。

```bash
source native/activate.sh
R=$(cat "$NA_RUNS_DIR/records/current-r1")
D=$(mktemp -d "$R/review/inspect-XXXXXXXX")
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
PYTHONPATH="$NA_POST" python -B native/motor_snapshot.py "$D/motor"
python -B native/review_training.py "$R" "$D/weight-final"
python -B native/incident.py "$R" "$D/failure"
python -B native/historical_fields.py "$HOME/research" "$D/fields"
```

[直接前向](force_only.py)用官方 CLI 逐次创建独立 CPU 输出；[中途重放](cpu_replay.py)只接受已保存且摘要匹配的原始载荷权重，不使用训练器。两者均不改 R1。阶段一后续步骤以[验收台账](../reports/dev2/reproduction/acceptance.md)为准。

## 新环境的离线复算

以下为新运行的说明。已有活动队列时不要重复启动。用独立空目录设置 NA_RUNS_DIR，保留历史目录。在有网络的准备阶段，安装依赖、获取公开数据和权重。发布树和资产摘要通过已认证的 GitHub CLI 取得。如果平台上没有登录，可以在已登录电脑运行下列两条 gh 命令，将无 BOM 的 UTF-8 结果文件复制到实验根的 records 子目录，不复制令牌。

```bash
gh api 'repos/Frank-ZY-Dou/Dynamics-Modeling/git/trees/541a93aac4368e73883e86a51f31a7add6bde059?recursive=1' > release-tree.json
gh api 'repos/Frank-ZY-Dou/Dynamics-Modeling/releases/tags/neuralactuator-weights-v1.0' --jq '.assets[]|[.name,.size,.digest]|@tsv' > published.tsv
```

先在项目根目录运行原版 bash run_wsl.sh check。原生 Linux 无 /dev/dxg 时会退出 1。用 [prepare_linux.sh](prepare_linux.sh) 在实验目录生成独立的 linux-kit，核对[兼容差异](linux.patch)。如果 nvidia-smi 失败且内核正好为 580.178.04，只解包已核对摘要的用户库，不安装系统包。内核变化时环境脚本不再选用旧库。

```bash
bash native/prepare_linux.sh
source native/activate.sh
bash native/eval.sh
```

eval.sh 在 linux-kit 调用 bash run_wsl.sh check 和 bash run_wsl.sh all。源和权重从本地已校验缓存读取。每次均创建新的作者工作树，并重算哈希。JAX GPU、MJX 物理步、EGL、七组输出和基准计时通过后，才在本次 verified 目录写 complete 标记。清单与绘图后处理入口如下。

```bash
R=$(cat "$NA_RUNS_DIR/records/current-r1")
S="$R/upstream/NeuralActuator"
V="$R/visual"
mkdir -p "$V/video"
PYTHONPATH="$NA_POST" python -B offline/figures.py "$S" "$V/figures"
python -B offline/video.py "$S" "$V/video"
python -B offline/camera_sources.py "$R" "$V/video/camera_sources.json"
python -B offline/camera.py "$R" "$V/video" "$V/video"
```

## 资源与发布

首次编译期间的主机事件和 256 步阶段显存错误分别记录。[isolate.py](isolate.py)只记录已退出的旧运行当时如何迁移作用域，不能用于当前 motor。新单链从启动时即放进独立的用户单元，主存软阈值 9 GiB，硬上限 10 GiB，交换上限 256 MiB。

GitHub 仅接受已脱敏、审核和提交的当前分支文件。Windows 上 [publish.py](publish.py) 通过已登录的 GitHub CLI 和本地裸缓存转送提交，拒绝非快进并校验文件对象及模式。训练机器不保存本次发布的凭据。
