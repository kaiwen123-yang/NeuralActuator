# R0-L · 复核覆盖范围

核对变更前 a25f873 的 native、offline、reports/dev2、daily 和其余版本化说明，共 125 个文件，其中 19 份 Markdown。脚本和结构化记录按文件完整读取，Python 解析语法树、Bash 检查语法、表格逐行解析、图片加载、视频完整解码。SHA-256 与字节数见[仓库范围](repository.tsv)。

[日志范围](log_index.tsv)是 22:18:33 前读取时的文件字节快照，涵盖准备、安装、核验、R1 及当时已有 R2、资源、CPU 诊断和测试程序。原始日志保留在实验区；后续的模型退出、原队列和编译记录见[专门回执](../failure/receipt.tsv)，motor 见[独立快照](../motor-300/)。识别到的历史警告涉及原 WSL 检查、NVML、下载断开和 CPU 隐藏 GPU 时的插件探测，不能将命中条数直接解释成失败任务数。
