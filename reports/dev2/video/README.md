# R1-V · 记录轨迹与 MJX 对照

[观看 114.5 秒三栏合集](omx_camera.mp4)。左栏为作者 NAD 相机原片，中栏为 CSV 关节记录，右栏为本轮发布权重的 MJX 预测。相机和遥测有独立起止时钟，画面以各自相对进度并排，原相机时间同时显示。不能据此读取相机到模型延迟。

| 双栏视频 | 帧数 | 时长 | 内容 |
|---|---:|---:|---|
| [OMX 空载往返](free.mp4) | 440 | 22.00 s | 关节记录与预测 |
| [400 g 载荷举持](hold.mp4) | 272 | 13.60 s | 竖直名义载荷与预测 |
| [500 g 抓放](pick.mp4) | 247 | 12.35 s | 标载、释放及响应 |
| [六方向外力](directions.mp4) | 1,331 | 66.55 s | ±X、±Y、±Z 测力传感器记录和预测 |

左右两侧用相同机器人模型和视角。位置取下一帧，力取当前帧。未合成持物运动。载荷由质量换算，方向实验采用传感器测量。箭头长度受可视化裁剪，以数值曲线为准。

四段双栏和三栏分别为 1280×720 和 1792×720，H.264、20 帧/秒、无音轨。ffprobe 计数、FFmpeg 严格完整解码均通过，共 4,580 个输出帧。对双栏每个片段的 10%、50%、90% 及三栏各段中点另行抽帧检查。九条录像均已与[作者 NAD](https://huggingface.co/datasets/frankzydou/NAD/tree/88838bce278e381a830a71af83e27dfbb1dac414)的 LFS SHA-256 和 CSV 匹配。

[双栏解码与摘要](playback.json) · [逐段输入摘要](segments.json) · [三栏解码与分段](camera_playback.json) · [实拍来源](camera_sources.json) · [NeuralActuator 许可](LICENSE-NeuralActuator.txt) · [OMX 模型许可](LICENSE-OMX.txt)
