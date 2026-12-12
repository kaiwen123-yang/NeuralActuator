# NeuralActuator · 第二平台当前执行说明

当前目标为原论文、原设备、PiPER H 电脑、PiPER H 与 NX、最终验收冻结五阶段复现。先读[主路线](reports/dev2/reproduction/route.md)、[验收](reports/dev2/reproduction/acceptance.md)、[当天档案](daily/)、[本机入口](native/)和[故障与进度](reports/dev2/review-20261210/)。先查工作树和实际 PID、队列、日志，再判断当前状态。主工作分支为 codex/dev2-native-20261210，设备为第二开发平台原生 Linux。

- 不重复启动、重置或打断活动训练。原 R2-W 队列已失败，保留现场。R2-M 已按用户安排于零基 46400 轮后人工提前终止。当前为独立 R2-F，先读[交接记录](reports/dev2/motor-stop-free-20261212/)及现场。禁止重启 motor 或重复启动 free。只允许单 GPU 串行，不设训练截止时间，不创建定时任务。
- 不更改模型、训练课程、优化器、学习率、批量、原划分、目标时序、选模和评估。已有修正材料封存。禁止自动运行 R3-I，R4 不依赖 R3-I。原版缺项只按论文原法标记重建，不引入新算法。
- 未经用户另行安排，不访问硬件、CAN、相机、控制服务和 NX。不得改系统驱动、CUDA、其他项目与设备的结果。日志、权重与原始数据留在运行区。只向用户仓库指定分支推送脱敏材料并复核远端。历史启动说明见 [a25f873 版本](https://github.com/kaiwen123-yang/NeuralActuator/blob/a25f8737a87924de18b58d609f067615f2fb14b3/CODEX_START.md)。
