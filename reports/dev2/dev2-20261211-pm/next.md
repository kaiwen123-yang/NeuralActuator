# 下一步与缺失项

## 正在运行的唯一训练

R1 根目录 `NA-R1-7u9ih7fM`，独立队列 `motor-queue-B7k07Rw1`，训练工作目录 `NA-R2-motor-tqxGtdns`。当前只允许按原逻辑继续。从第二开发平台项目根目录只读检查。

```bash
cd "$HOME/research/NeuralActuator"
source native/activate.sh
R=$(cat "$NA_RUNS_DIR/records/current-r1")
M="$R/NA-R2-motor-tqxGtdns"
Q="$R/motor-queue-B7k07Rw1"
W="$R/review/xi-exit-B7k07Rw1"
systemctl --user show na-r2-motor-original.service na-xi-readback-b7k07rw1.service -p MainPID,ActiveState,SubState,NRestarts,RuntimeMaxUSec
cat "$Q/events.tsv" "$Q/follow.log" "$W/listening.json"
tail -2 "$Q/native-process.tsv"
tail -2 "$Q/motor-gpu.csv"
tail -c 700 "$M/train.log"
nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv
```

如需新增全量训练状态，输出到新的本地目录。重读事件较慢，结果按实际读到的事件时间列示。

```bash
export CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu JAX_PLATFORM_NAME=cpu JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=$(mktemp -d "$R/review/motor-read-XXXXXXXX")
PYTHONPATH="$NA_POST" nice -n 19 taskset -c 18,19 python -B native/motor_review.py "$R" "$D/state"
```

## 原队列的结束证据

- 原训练服务未改，RuntimeMaxUSec=infinity，无自动重启。服务在当前登录会话内独立于 SSH。现场 loginctl 显示 Linger=no，未设置随开机恢复，不能保证断电、重启或最后一个登录会话退出后继续。只读窗口或本次终端关闭不会主动杀训练。
- [原 motor 串行脚本](../../../native/motor/offline/serial.sh)只按 start、trained、evaluated、R2-M complete、queue exit=0 顺序结束。出错则保留具体事件和退出码。原训练脚本由带错误传播的 shell 调用，trained 证明它返回 0，非零时 train_failure 给出返回码。队列单独记录 queue.exit。运行时 systemd 临时显示的 ExecMainStatus=0 不能当作成功退出。原跟随器即便使用通用日志措辞也不会调度下一条训练。
- 原有 [eval_chain.py](../../../offline/eval_chain.py)仅复算 best_train 的 raw 与 EMA。独立 [motor_finish.py](../../../native/motor_finish.py) 以 pidfd 等待现有启动器 PID 1650329 退出，进程不改动服务、模型、配置或队列。2026-12-11 19:01:14 起绑定，CPU 18–19、nice 19、无 CUDA、无重启、无定时任务和墙钟上限。运行检查见 [provenance.json](provenance.json) 和[七项逻辑测试](receipt-tests.txt)。
- 正常退出后核查 order、events、queue.exit、训练结束文字、produced.sha256 每个文件和覆盖集合、motor-hashes.txt、motor-eval.log、唯一 evaluated-*/checkpoints.json 与 complete.json、两组 raw/EMA 的任务与分类计数。核对作者[终点保存](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/blob/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator/train_actuator_diffsim.py#L2544-L2554)的 motor_condition_params.pkl 和日志目录 last_params.pkl。周期 _last.pkl 可能更早，保留其哈希。按作者脚本复算 best_train、best_test、终点 last 各 raw/EMA，另加官方 raw。重新生成逐帧标签、预测、指标、CPU 时延、训练曲线和混淆矩阵。
- 正常时读取 `$W/finished.json` 中的相对报告名，位置为 `reports/dev2/motor-xi-final-R2M-XI-…`。原件留在新独立快照。异常时先看 `$W/review-failure-*.json` 与同名本地诊断、原始事件和 systemd 日志，不会重启或重写原训练。等待脚本只在本机生成资料和日记，不保存凭据或自行联网推送，后续成果需脱敏复核后再推开发分支。
- 未收到退出事件时不调用 review。只在已确认队列退出、独立观察单元已结束且无成功回执时，人工排查原因后才有恢复验收入口 `PYTHONPATH="$NA_POST" nice -n 19 taskset -c 18,19 python -B native/motor_finish.py review`。它不提供训练入口。终点未发生前不能据测试替代正式验收。

## 已执行命令与证据

初始检查执行 git status、git log、GitHub 分支比较、systemctl --user show、ps、nvidia-smi、journalctl -k、读取 cgroup 的 memory.events/current/peak、TensorBoard 和原始日志。读取初始提交的 342 个文件并核算 Git 对象，对 Python 做语法解析、JSON 反序列化、shell 做 bash -n。初始文件索引留在 18:44 快照 preflight.tsv。

下面记录本次中途快照的复算顺序，S 必须是新的捕获目录，不在旧快照上重跑。调用前使用本页的 CPU 环境。CPU 使用 JAX 的 MJX 后端，原配置、种子和训练状态均不动。

```bash
cpu_readback() { nice -n 19 taskset -c 18,19 python -B "$@"; }
S=$(cpu_readback native/motor_capture.py "$R")
rc=0
cpu_readback native/motor_xi_cpu.py "$S" > "$S/assess.log" 2>&1 || rc=$?
echo "$rc" > "$S/assess.exit"
test "$rc" -eq 0 && cpu_readback native/motor_xi_check.py "$S" "$S/verified"
PYTHONPATH="$NA_POST" cpu_readback native/motor_evidence.py "$S" "$S/evidence"
NA_CHECK_OMX="$M/code/NeuralActuator" cpu_readback native/test_motor_finish.py
```

## 其余阶段的缺失项

| 阶段 | 未完成项 | 下一项独立入口 |
|---|---|---|
| 一 | 原载荷队列第 2,000 轮第一次 256 步申请约 6.52 GiB，已退出 1。后续原配置、父权重、方向力和大规模训练未完成 | 保留 [故障证据](../review-20261210/failure/)，只在指定 96 GB 服务器核对[原配置清单](../r0/training.tsv)与父子依赖。3060 不启动载荷，不减批量、窗口或预算。R3-I 禁止 |
| 一 | 主文及附录并未逐项重现。母版资产、基线、图表、原始种子有缺失 | 逐项沿用[原表台账](../reproduction/tables.md)和[已有问题](../reproduction/issues.md)。不启动补充算法或另行选模 |
| 二 | OMX 原主从机、完整 100 g 与 BC 示教、实际命令、冻结模型、策略与成功判据 | [资料和试次清单](table-xiii.md)。补齐原件后先离线核验，再由用户安排原机 |
| 三 | H 实际固件、各轴方向、零点、驱动量纲、工具惯性、手眼与时钟、真实指令、力真值 | [硬件](hardware.md)、[离线回读](acquisition.md)。现场设定和负载未定，不接设备 |
| 四 | 同一 PiPER H 模型和黄金回放、精度、时延、热稳态、实机同任务 | 待电脑端完成再按[NX 方案](../reproduction/piper.md)独立核验 |
| 五 | 五阶段证据和逐表验收未齐 | 按[验收台账](../reproduction/acceptance.md)核对版本、哈希、固定划分、失败和复现差异。未冻结 |
