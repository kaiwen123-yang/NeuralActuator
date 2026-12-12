# 原版复现问题记录

| 现象 | 实际证据 | 相关源码 | 原始数据 | 影响范围 | 对严格复现的影响 |
|---|---|---|---|---|---|
| Franka 不同划分存在相同内容 | [文件对象核对](../r0/raw_audit.json)显示 200 g 的训练 007 与测试 006 字节相同，30 个验证输入均与训练输入重合 | 三份 franka_lift_hold 配置 | data/franka/lift_hold | 三阶段选模和评估 | 保留发布划分可重放，无法证明独立外推 |
| Franka 目标代理含未来状态 | [特征核对](../r0/feature_check.json)和附录 B 说明读取未来第 5 帧位置乘 1.03 | train_actuator_diffsim_franka.py、evaluate_actuator_franka.py | Franka 位置及稀疏命令 | 表 IX | 属于原始离线设定，不支持在线解释 |
| 力与门控标签相差一帧 | 附录 B、训练切片与评估目标对应 t+1 和 t | train_actuator_diffsim.py 1759–1765，evaluate_actuator.py 512–515 | 主平台遥测和力标签 | 力误差与事件切换 | 原时序可复算；不同对齐不能混用 |
| 未测力通道有 −999 | [分任务统计](../r0/tasks.tsv)与原加载器 | load_dataset、load_csv_data、mask_invalid_force | 载荷与测力数据 | 非标载段、横向力及门控 | 按原规则复算，零与未知不能作物理等价解释 |
| 初始 100 步的带载覆盖不均 | [前缀统计](../r0/raw_audit.json)仅 300/700 帧标载，四条抓放均未标载 | evaluate_actuator.py 窗口循环 | 七项载荷 | 表 V、VII | 可复算窗口，不能等同于稳定持物误差 |
| 测试参与权重选择和早停 | 原训练每 100 轮测九任务并更新 best_test | train_actuator_diffsim.py 2148–2384 | 任务 test_datasets | 主要模型和恢复阶段 | 按原版保留。不能将其称为全程未见测试集 |
| 早停提示与力指标不同 | [同一批读数](../r0/force_criterion.tsv)按 Force 有 9/9，按 ForceZ 有 5/9 低于 0.25 N | 训练第 2345–2353、2383 行，评估第 709–732 行 | weight_all 主配置与 R1 九条输出 | 早停文字解释 | 真实执行按 Force，未修改原判断 |
| 原版工况验证标签默认全正常 | [此前核验](../control/preflight.json)里两条受限验证轨迹有 2,220/5,038 帧 | train_actuator_diffsim.py 724–725 | motor_condition 验证集 | 验证工况损失和准确率 | 原版照常保留。J3 测试按单独的受限标签计分 |
| 训练日志不含完整 Fz 和测试门控 | [原始标量与任务明细](../review-20261210/weight-final/milestones.tsv)无逐轮测试 Fz、门值或逐样本预测 | train_actuator_diffsim.py 2187–2331 | R2-W 日志及轮换覆盖的参数文件 | 已覆盖检查点的历史轮次 | 无法从三轴均值恢复 Fz；早期缺失值保持 NA |
| 6 GiB 卡在 256 步申请失败 | [原始异常脱敏文本](../review-20261210/failure/exception.txt)，申请 7,001,078,936 字节 | 训练第 1786 行、weight_all.yaml | 零基 2000 首次 256 步更新 | R2-W 和三个依赖阶段 | 训练未完成，5000 未到达。检查点没有完整优化器和采样状态 |
| 原版资料缺项 | [检索范围](sources.md)与[逐表清单](tables.md) | teleop、hardware、models 和固定版 16 份 YAML | 100 g 示教、测力计、校准与视觉资料 | II、VI–VIII、XIII–XV、附录 C 等 | 对应部分仅可核对方法或标明重建，尚无原版完整成绩 |
| PiPER 历史示教的动作来自未来实测 | [50 条示教核验](../review-20261210/historical/summary.json)，33,360 行，偏移 50 ms，原始命令行数为 0 | 历史数据对齐清单和 demo_io.py | 既有 T01、T02、V01 | PiPER 适配 | 不能作为原论文同步真实命令或完整力监督 |
| J2 告警前后的观测不连续 | [历史状态](../review-20261210/historical/j2.tsv)中 18:09 无过流，18:14 与 18:17 有标志，19:24 清除 | 原现场记录器初末快照 | 2026-11-24 历史文件 | J2 事件归因 | 缺首次触发和连续电流，不支持根因判断或替代表 XI |
| 协议电流符号与解析路径不一致 | 归档协议的无符号描述与 SDK 有符号解释存在差异，低速母线字段均为零 | SDK parser.py、协议第 433–468 行 | 23 份独立原始采样 | 电流符号、温压和时序适配 | 不能仅据原始字段宣布量纲和符号已标定 |
| 工况模型的力损失权重为零但力仍参与早停 | [前 154 次逐任务检查](../review-20261211/stop-check.tsv)中受限 200 g 的 Force 最低显示 0.31 N | motor_condition.yaml 与训练程序 2331–2377 行 | 四条 OMX 工况测试轨迹 | R2-M 的结束判定 | 即使 J3 全对、位置通过，力项仍可阻止早停。保持原版 |
| R2-M 在 34500 后短时和全程误差同时升高 | [测试和训练证据](../motor-31165-20261212/)中 34600 前 10 步 2.438°，36600 全程 55.767°，45800 起位置恢复 | train_actuator_diffsim.py 1625–1634、2148–2168，models/transformer.py 271–324，evaluate_actuator.py 279–385 | 原版四条 motor 测试轨迹与同期训练事件 | raw 动力学与 J3 分类 | 原始表现保留。无转折时的梯度和优化器状态，无法判定唯一诱因 |
| 控制台 Weighted Loss 总计未计入工况项 | [逐批损失](../motor-31165-20261212/batches.tsv)在 34600 的总计 2.12511 含工况 1.61792 | train_actuator_diffsim.py 1625–1634、2059–2064 | motor 原始训练事件 | 诊断时会低估总损失 | 使用实际 Train_Total 交叉核验，不影响原目标函数 |
