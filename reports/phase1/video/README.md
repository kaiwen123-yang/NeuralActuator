# OMX 离线轨迹对照

## [三栏合集 · 相机实拍、关节记录和物理仿真](omx_camera.mp4)

R1-V 包含空载、400 g 举持、500 g 抓放与六向测力共九个片段，时长 114.5 秒，1792×720、20 fps。左栏为 NAD 实拍，中栏为 CSV 姿态回放，右栏为 MJX 预测。三栏版已完整解码并抽查全部章节。

[作者说明](https://huggingface.co/datasets/frankzydou/NAD/blob/88838bce278e381a830a71af83e27dfbb1dac414/README.md#videos)指出相机与遥测独立启停。各片段按归一化进度并排展示，左侧保留相机原时间，右侧保留遥测时间。500 g 抓放相机 21.08 s、遥测约 12.3 s，两个时钟不能用来测量延迟或定位接触。定量比较仅用中右两栏的记录与预测。

[相机来源与文件校验](camera_sources.json) · [章节起点与解码结果](camera_playback.json)。九个 CSV 均与 Git 固定版字节一致，九个 MP4 均与 NAD 的 LFS SHA-256 一致。原始相机文件仅保留在实验区。

## 双栏定量回放

左侧青色为公开记录的关节位置回放，右侧橙色为发布权重驱动的 MJX 滚动。两侧使用同一 MuJoCo 模型和视角。下方实线代表记录或质量标签，虚线代表模型输出。红箭头按上游绘制逻辑缩放并在地面附近裁短，数值以曲线为准。没有合成物体运动或添加音轨。

| 片段 | 内容 | 时长 | 帧数 |
|---|---|---:|---:|
| [R1-F 空载往返](free.mp4) | 第 2 轴角度与全臂姿态 | 22.00 s | 440 |
| [R1-W 举持 400 g](hold.mp4) | 全段名义竖直力与预测 | 13.60 s | 272 |
| [R1-W 抓放 500 g](pick.mp4) | 包含夹取和放开阶段 | 12.35 s | 247 |
| [R1-S 六方向](directions.mp4) | 先后为 +X、−X、+Y、−Y、+Z、−Z | 66.55 s | 1,331 |

采样随各 CSV 时间戳选最近的记录帧。原评估把位置对齐下一帧、力对齐当前帧，视频沿用相同索引。四个双栏文件不含实拍。400 g 和 500 g 按名义质量标注，六方向用传感器三分量，图中显示对应主轴。缺测力按发布评估映射为零。

四个文件均为 1280×720、20 fps、H.264、yuv420p。用 ffprobe 统计帧数并以 FFmpeg 从头到尾解码，再用 OpenCV 在 9 个片段各抽取前、中、后三帧检查画面和曲线。[分段及来源摘要](segments.json) · [播放核验与视频 SHA-256](playback.json)

## 来源与许可

Zhiyang Dou 等，NeuralActuator，RSS 2026。[NAD 数据](https://huggingface.co/datasets/frankzydou/NAD/tree/88838bce278e381a830a71af83e27dfbb1dac414)与[作者代码](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/3926da3d8631fbe7d7f42ac6f6d116608a001d03/NeuralActuator)采用 [MIT 许可](LICENSE-NeuralActuator.txt)。OMX 模型来自 [ROBOTIS MuJoCo Menagerie](https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie)，沿用上游修改的模型和 [Apache 2.0 许可](LICENSE-OMX.txt)。本次依据本机滚动结果重绘两种颜色的模型，加入曲线、标签和对照实拍，不分发原始权重及网格文件。
