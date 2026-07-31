# 视频 RAG

开启后，`.mp4`、`.mkv`、`.mov` 和 `.webm` 会进入统一摄取流程：

1. `pyscenedetect` 检测镜头并抽取中点帧；无镜头变化时按固定间隔用 ffmpeg 抽帧。
2. `faster-whisper` 生成带 `start_ms`、`end_ms` 的转写段。
3. 关键帧进入视觉向量集合，转写进入文本索引。
4. 检索结果按视频来源和时间邻近关系聚合为 `video_segments`。

## 配置

```yaml
video_ingestion:
  enabled: true
  frame_interval_seconds: 10
  asr_model: small
  device: cpu
  compute_type: int8
  max_duration_minutes: 60
  output_dir: ./data/db/video_frames
```

安装可选依赖并确认 ffmpeg 可用：

```powershell
pip install -e ".[video]"
ffmpeg -version
```

模型名也可以替换成本地目录。默认关闭时，视频扩展名不会进入允许摄取的格式集合，
其他文档类型不受影响。

## 可复现的 5 秒样例

Windows 下可生成一段包含 “architecture diagram” 语音的蓝色视频：

```powershell
.\scripts\generate_video_smoke_fixture.ps1
```

输出位于忽略目录
`data/benchmarks/video_smoke/architecture-demo.mp4`，大小必须低于 10 MB。
集成测试使用真实 ffmpeg 和真实 `VideoLoader`，但注入确定性转写器，以验证：

- 抽帧文件真实生成；
- 转写 chunk 获得精确时间窗；
- 帧向量写入视觉索引；
- 文本与图像命中合并为带原视频路径、开始/结束时间的片段。

运行：

```powershell
python -m pytest tests/unit/test_video_loader.py `
  tests/unit/test_video_metadata.py `
  tests/unit/test_video_segment_assembler.py `
  tests/integration/test_video_rag_e2e.py -q
```

真实 ASR 只作为手动小流量验收：对上述一个样例运行 `faster-whisper tiny`，检查转写中
是否出现预期短语。它不是默认 CI 测试，也不会触发任何付费 API。

2026-07-29 本机验收曾因 Hugging Face 网络/证书访问失败而安全阻断。经用户批准后，
在阿里云主机使用真实 `faster-whisper tiny`、CPU `int8` 对 1 条样例完成 ASR，
转写结果为 `[0.000s-2.000s] Architecture Diagram.`；同时由真实 ffmpeg 生成
时间戳为 0 的关键帧。该结果只证明模型下载、ASR、抽帧和时间戳链路可用，不代表
语音识别基准成绩。确定性集成测试继续负责双路索引和片段回传的离线回归。
