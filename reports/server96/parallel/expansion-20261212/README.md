# D54 六路扩容核验与故障记录

- [12 月 12 日工作档案](../../../../daily/2026-12-12-server96-expansion.md)记载正式成绩、干预及用户指定的恢复方式。
- [显存组合](capacity.json)与[各个窗口](shapes.tsv)分别记录独立峰值叠加和实测窗口。七路的 SO-101 数值仅采用 XLA 临时空间下界。
- [S1 数值失败](S1-incident.json)与[中途权重](S1-intermediate.tsv)单独存档。
- [MPS 事件](MPS-incident.json)、[F1 原运行](F1-incident.json)、[F2 原运行](F2-incident.json)记录了两个被意外中断的正式任务，保留原始退出状态。
- [协作退出校验](cooperative-exit.json)为专用诊断服务的独立软件测试。该结果不能保证 MPS 对所有硬件或内核错误均可隔离。
