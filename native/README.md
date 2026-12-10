# 第二开发平台 · 原生 Linux 复现实验

当前分支 codex/dev2-native-20261210 的报告在 [reports/dev2](../reports/dev2/)。原有 WSL 成绩保留在 reports/phase1。新实验根为 ~/research/NA-runs，独立 venv 为 .na-py310。本分支没有改动上游训练、评估、物理模型、损失、数据和选模条件。根目录 run_wsl.sh 仍是原版。

## 检查正在运行的实验

在第二开发平台的本仓库根目录执行。以下只读取现有队列。原始主日志、配置及模型保存在该平台，不向公开仓库上传原始设备记录、原始 CSV、NPZ、权重或环境目录。

```bash
source native/activate.sh
R=$(cat "$NA_RUNS_DIR/records/current-r1")
Q=$(find "$R" -maxdepth 1 -type d -name 'queue-*' -print -quit)
tmux has-session -t na-dev2-r2
cat "$Q/events.tsv"
tail -c 1400 "$Q/weight.log"
tail "$R/native-process.tsv"
cat "$R/native-scope.jsonl"
tail "$R/native-follow.log"
systemctl --user status na-dev2-follow.service --no-pager
```

R1 的原始运行目录为 NA-R1-7u9ih7fM，队列 queue-AKzmR8H3。R2-W 首条训练目录为 NA-R2-weight-YQEk7PpK。完整日志在 NA-runs/logs、各运行的 console.log、train.log、队列日志和各阶段 outputs/logs_*/run_*。所有阶段的配置都在本机相应工作树的 configs 下。训练权重在 outputs，阶段评估在该链的 evaluated-*，原版输入校验摘要在 raw_audit。记录环境和训练曲线时分别使用整卡和当前程序的资源采样。

只有在需要更新当前快照时才运行下面的命令，链名和任务名必须对应已经有训练及验证事件的阶段。

```bash
source native/activate.sh
PYTHONPATH="$NA_POST" python -B native/snapshot.py weight weight_all
```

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

## 训练边界与恢复

训练前先将本次核验后的 r1 数据放入该分支 reports/dev2/r1，保留旧结果。用 offline/control.py 单独构建 controls-native 的训练和计分输入，用 offline/test_control.py 检查隔离。切勿将独立补丁应用到原版源码。

```bash
python -B offline/control.py "$R" "$NA_RUNS_DIR/controls-native" reports/dev2/control
python -B offline/test_control.py "$NA_RUNS_DIR/controls-native" reports/dev2/control
```

首次运行 R2 时，已在训练中把此项目迁入临时用户控制组，详见 [R2 事件记录](../reports/dev2/r2/)。[isolate.py](isolate.py) 是本次在线迁移的记录。新运行应从启动前通过 systemd 用户作用域保护主机，先检查内存、交换空间和其他任务，避免让训练挤占其他工作。下面是新运行命令，不对当前队列重复执行。

```bash
systemd-run --user --scope -p MemoryHigh=9G -p MemoryMax=10G -p MemorySwapMax=256M bash -c 'echo 1000 > /proc/self/oom_score_adj; exec bash native/train.sh'
```

train.sh 调用隔离副本的 offline/serial.sh，不设置训练截止时间。另一个实验终端在队列建立后运行以下命令。跟随程序只在该队列的输出和退出事件上唤醒。R2 八链全部评估且返回 0 才有 R3 和 R4。中断保留原始记录，按首个失败定位。中间权重不包含完整优化器状态，不能当作无损续训。原始训练若需要重做，应保留失败目录并另建工作树。

```bash
source native/activate.sh
PYTHONPATH="$NA_POST" python -B native/follow.py --test
systemd-run --user --collect --unit=na-dev2-follow -p "WorkingDirectory=$NA_ROOT" -p MemoryMax=10G -p MemoryHigh=9G -p MemorySwapMax=256M -p OOMScoreAdjust=1000 /bin/bash -c 'source native/activate.sh; R=$(cat "$NA_RUNS_DIR/records/current-r1"); export PYTHONPATH="$NA_POST"; python -B native/follow.py > "$R/native-follow.log" 2>&1; echo $? > "$R/native-follow.exit"'
```

跟随程序把链末结果、异常和新日期的首个训练事件写进本分支的 daily 和 reports/dev2/results，禁止调用原 WSL 主分支发布逻辑。R4 从第二平台真实 R1 输入读取，并逐组检查当前原配置及独立模型输出。GitHub 发布使用已登录 Windows 上的 [publish.py](publish.py) 与专用裸 Git 缓存。它只推送已检查并提交的第二平台分支，拒绝非快进更新，按 GitHub 文件树核对全部对象和模式。运行该脚本时以缓存目录为唯一参数，追加 verify 仅进行核验。
