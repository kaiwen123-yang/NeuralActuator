# NeuralActuator 离线复核入口

固定作者提交为 `3926da3d8631fbe7d7f42ac6f6d116608a001d03`。本目录只处理已保存的公开测试样本、原始资产或文件级实验模板，不能发送机器人指令。训练服务的优先级逻辑单列在 [ops96](../ops96/core_priority.py)。

## 已部署的离线检查

在已准备好的 Jetson 项目根目录执行以下命令。首条仅做路径与清单核对，另两条分别新建输出目录，使用原矩阵设置和独立的 highest 精度对照。

```bash
bash check_recordings.sh verify
bash check_recordings.sh default
bash check_recordings.sh check-fp32
```

每条记录重置八帧历史，所有计算都要求实际 GPU 后端。输入目录 bundle01 的清单摘要绑定本轮验证过的私有数据包。仅使用可信来源与已核验摘要。测试输出在 results 下，不对外发布权重和逐帧数组。

## 工作站

[nx/desktop.sh](nx/desktop.sh) 在 WSL 的已有原版环境复制测试特征、核对原始权重 SHA-256 并重新生成 CPU 与 GPU 数值对照。第一个参数指向新的空目录，第二个参数指向保存原版 R1 的 NA-runs。默认命名与本机已核验的测量目录一致。现有结果不覆盖。脚本的私有输入依赖包括原始 R1 工作树、原版模型、21 份 measured 结果及 paired.json。

[nx/bootstrap.sh](nx/bootstrap.sh) 仅用于全新 Jetson 目录。三个参数分别是新项目路径、同一 Jetson 上可重定位的 Python 3.11 运行目录和具有兼容 JAX CUDA 12 插件的受信任源环境。不会在源环境安装依赖。部署后把 bundle01、replay.py、run_nx.sh 和 check_recordings.sh 放入项目目录，用 verify 核对。两台 GPU 的通用 runner 与板端 shell 相互独立，板端 shell 核对 aarch64。板端仅为离线复核设置 XLA 兼容参数。

将板端两次成功的 measured 目录分别放到电脑的 results/orin02 与 results/orin03，保留 CPU、桌面 GPU 对照的 pc01、gpu01、gpu02，然后运行 `python compare.py 工作目录 新对照目录`。脚本拒绝缺失记录、错误设备和摘要不匹配。比较图由 [plot.py](nx/plot.py) 在发布电脑生成。

## 第二开发平台

[dev2/rehearse.sh](dev2/rehearse.sh) 使用第二平台的原始离线仓库 `3ec5882` 及专用实验目录，不执行原训练队列。执行前从本机使用 [prepare_dev2.py](nx/prepare_dev2.py) 打包仅含参考张量和已核对个人分支附录 F 读取函数的 input_dev2，放入第二平台新实验目录的 private/input_dev2。另准备 acquisition 虚拟环境及 incoming 离线 wheel 目录，依赖及哈希见[消息记录](../reports/server96/preparation-20261212/dev2/wire/wire.json)。保留平台原始路径结构。脚本依次核对采集字段、模型、示教存档、表格、消息和仪表用例，不会给设备发包。

各类结果和实机缺口见[本次报告](../reports/server96/preparation-20261212/README.md)。
