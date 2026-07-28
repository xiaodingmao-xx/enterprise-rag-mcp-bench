# 视频 RAG

## 能力

开启后，`.mp4`、`.mkv`、`.mov` 和 `.webm` 会进入统一摄取流程：

1. `pyscenedetect` 检测镜头，每个镜头取中点帧；
2. 没有镜头变化时，按配置间隔用 ffmpeg 抽帧；
3. `faster-whisper` 生成带 `start_ms` / `end_ms` 的转写段；
4. 帧进入视觉向量集合，转写进入原有 dense + sparse 文本索引；
5. 查询结果按时间邻近聚合，MCP 元数据返回 `video_segments`。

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

安装系统 ffmpeg 和可选依赖：

```powershell
pip install -e ".[video]"
ffmpeg -version
```

模型也可以配置成本地目录，适合无法直连 Hugging Face 的服务器。
默认关闭时，视频扩展名不会出现在允许摄取的格式中，其他文件类型不受影响。
