# 2026-12-12　D54 训练日档

北京时间 02:03:22。当天完整通过 0 项，累计通过 0/15。仅计正常结束且原始权重和两种参数评估均核验通过的配置。R2-M 在第二平台，未在本机验收。

|编号|含义|训练配置|状态|最新零基轮次|更新事件数|窗口|末次测试|训练退出|评估退出|
|---|---|---|---|---:|---:|---:|---:|---:|---:|
|W1|载荷首训|weight_all|训练中|4321|4322|256|4300|—|—|
|W2|载荷第一阶段微调|weight_all_ft1|待执行|—|—|—|—|—|—|
|W3|载荷第二阶段微调|weight_all_ft2|待执行|—|—|—|—|—|—|
|W4|固定夹爪空载微调|no_load_no_gripper_ft|待执行|—|—|—|—|—|—|
|S1|六向接触外力|force_sensor|失败|2445|2446|256|2400|1|—|
|F1|固定夹爪空载首训|no_load_no_gripper|训练中|—|—|—|—|—|—|
|F2|活动夹爪空载|no_load_with_gripper|训练中|—|—|—|—|—|—|
|P1|Franka 举持首训|franka_lift_hold|训练中|—|—|—|—|—|—|
|P2|Franka 第一阶段微调|franka_lift_hold_ft1|待执行|—|—|—|—|—|—|
|P3|Franka 第二阶段微调|franka_lift_hold_ft2|待执行|—|—|—|—|—|—|
|O1|SO-101 载荷|so101_weight|待执行|—|—|—|—|—|—|
|U1|举持子集|lift_hold|训练中|—|—|—|—|—|—|
|U2|抓放子集|pick_place|训练中|—|—|—|—|—|—|
|X1|SO-101 扩展首训|so101_extended|待执行|—|—|—|—|—|—|
|X2|SO-101 扩展微调|so101_extended_ft|待执行|—|—|—|—|—|—|

并行执行中的配置为 W1、F1、F2、P1、U1、U2。每个进程使用原始 batch 和独立优化器。整卡显存和 GPU 利用率包含同卡进程，不能按训练进程重复累加。

## 当天状态变化

- 01:03:05　S1 失败，运行目录 S1-force_sensor-bn1cm4f2。
- 01:26:18　F1 失败，运行目录 F1-no_load_no_gripper-oy5x3wx8。
- 01:26:19　F2 失败，运行目录 F2-no_load_with_gripper-zw1rcl6c。
- 02:02:55　F1 准备，运行目录 F1-no_load_no_gripper-sfnjxv2c。
- 02:02:56　F1 训练中，运行目录 F1-no_load_no_gripper-sfnjxv2c。
- 02:03:02　F2 准备，运行目录 F2-no_load_with_gripper-ejbilzih。
- 02:03:03　F2 训练中，运行目录 F2-no_load_with_gripper-ejbilzih。
- 02:03:07　P1 准备，运行目录 P1-franka_lift_hold-egr_mn9i。
- 02:03:09　P1 训练中，运行目录 P1-franka_lift_hold-egr_mn9i。
- 02:03:13　U1 准备，运行目录 U1-lift_hold-3ly_p9dq。
- 02:03:15　U1 训练中，运行目录 U1-lift_hold-3ly_p9dq。
- 02:03:19　U2 准备，运行目录 U2-pick_place-471shviy。
- 02:03:21　U2 训练中，运行目录 U2-pick_place-471shviy。

## 已有证据与待办

- [W1 清单](../reports/server96/r2/W1/manifest.json)记录原配置、数据、父权重与执行状态。
  最近训练损失 0.7880996，验证损失 9.674452781677246，完成 43 次测试。各窗口首条训练事件为 {'128': 0, '256': 2000}。
- [S1 清单](../reports/server96/r2/S1/manifest.json)记录原配置、数据、父权重与执行状态。
  最近训练损失 60.58649，验证损失 58.29594421386719，完成 24 次测试。各窗口首条训练事件为 {'128': 0, '256': 2000}。
  失败类型或所缺依赖为 RuntimeError。显存不足信号为 False，NaN 终止信号为 True。完整原始错误仅保留在服务器，未自动降低配置或从失败快照重训。
- [F1 清单](../reports/server96/r2/F1/manifest.json)记录原配置、数据、父权重与执行状态。
- [F2 清单](../reports/server96/r2/F2/manifest.json)记录原配置、数据、父权重与执行状态。
- [P1 清单](../reports/server96/r2/P1/manifest.json)记录原配置、数据、父权重与执行状态。
- [U1 清单](../reports/server96/r2/U1/manifest.json)记录原配置、数据、父权重与执行状态。
- [U2 清单](../reports/server96/r2/U2/manifest.json)记录原配置、数据、父权重与执行状态。

下一候选为 W2，启动前复核任务依赖与原文件摘要。
原版测试参与选模和早停，后续实机与跨机验收尚待单独核实。
