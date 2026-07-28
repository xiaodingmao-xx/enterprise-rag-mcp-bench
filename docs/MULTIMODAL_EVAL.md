# 多模态检索评估

## 默认安全边界

公开数据集脚本默认只跑 3 条：

```powershell
python scripts/run_vidore_eval.py --limit 3
python scripts/run_mmdocrag_eval.py --limit 3
```

超过 3 条必须显式增加 `--allow-large-run`。这能避免误下载完整数据集、
意外占满磁盘或在 CPU 上启动长时间模型任务。

## 2026-07-28 小样本结果

| 路径 | 数据 | 样本数 | Recall@5 | nDCG@5 | 说明 |
|---|---|---:|---:|---:|---|
| caption-only | 项目图像锚定集 | 3 | 0.6667 | 0.2652 | Phase 1 基线 |
| DashScope joint embedding | 项目图像锚定集 | 3 | 1.0000 | 1.0000 | Phase 1 双路结果 |
| DashScope joint embedding | `vidore/docvqa_test_subsampled` | 3 | 1.0000 | 0.8770 | 真实公开数据的前 3 条，仅作连通性冒烟 |
| ColPali page | 精确 MaxSim 合约集 | 2 页 | 1.0000 | 1.0000 | 离线确定性合约，不冒充 ViDoRe 正式数字 |
| ColPali page | ViDoRe | — | — | — | 暂不运行全集；待有足够磁盘/GPU的主机运行 3 条 |

公开 ViDoRe 的 3 个查询目标页排名分别为 1、2、1。这个样本过小，
不能用于模型优劣结论，只证明真实数据下载、图文联合嵌入和排名计算可用。

## ViDoRe 页面检索

安装页面检索依赖后运行：

```powershell
pip install -e ".[page-retrieval]"
python scripts/run_vidore_eval.py `
  --dataset vidore/docvqa_test_subsampled `
  --limit 3 `
  --top-k 5 `
  --device cuda
```

脚本采用流式读取，只取前 `limit` 条，页面向量写入
`data/benchmarks/vidore_smoke/`。输出包含逐查询排名、Recall@5 和 nDCG@5。

## MMDocRAG

仓库内置小型 golden set 继续用于离线回归：

```powershell
python scripts/run_mmdocrag_eval.py `
  --dataset tests/fixtures/mmdocrag_golden_test_set.json `
  --limit 3 `
  --markdown
```

真实数据应先转换为相同的 JSON 合约并完成语料摄取，再把文件传给
`--dataset`。本轮没有运行完整 MMDocRAG。

## 环境记录

- 本机：真实 DashScope 三条 ViDoRe joint-embedding 冒烟通过。
- 本机：真实 ffmpeg 三秒视频抽帧与本地 `faster-whisper tiny` 加载通过。
- 阿里云RAG：可连接，但无 GPU、根分区仅剩约 1.8GB，未强行部署 ColPali。
- Windows 的 `ctranslate2 4.8.1` 出现原生访问冲突，验证
  `ctranslate2 4.6.0` 可用，因此视频可选依赖约束为 `<4.7`。
