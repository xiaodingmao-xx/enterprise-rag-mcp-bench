# 多模态检索评估

## 小样本安全边界

公开数据脚本默认最多运行 3 条：

```powershell
python scripts/run_vidore_eval.py --limit 2
python scripts/run_mmdocrag_eval.py --source huggingface --limit 3
```

超过 3 条必须显式添加 `--allow-large-run`。本轮不运行完整数据集。

## 已测结果

| 路径 | 数据 | 样本数 | Recall@5 | nDCG@5 | 说明 |
|---|---|---:|---:|---:|---|
| caption-only | 项目图像锚定集 | 3 | 0.6667 | 0.2652 | Phase 1 基线 |
| DashScope joint embedding | 项目图像锚定集 | 3 | 1.0000 | 1.0000 | Phase 1 双路结果 |
| DashScope joint embedding | `vidore/docvqa_test_subsampled` | 3 | 1.0000 | 0.8770 | 仅连通性冒烟，不代表完整基准 |
| ColPali page | 精确 MaxSim 合约集 | 2 页 | 1.0000 | 1.0000 | 离线确定性合约，不冒充 ViDoRe |
| ColPali page | ViDoRe | — | — | — | 本轮资源预检阻断，未运行模型 |
| MMDocRAG public | Hugging Face | — | — | — | 仅在实际获取 3 条并完成检索后填写 |

这些集合过小，只能证明下载、嵌入、索引和排名链路可用，不能用于模型优劣结论。

## ViDoRe / ColPali

脚本输出固定包含 `provider`、`model`、`dataset`、`sample_count`、
`recall_at_5`、`ndcg_at_5` 和逐查询 `rank`。在任何数据或模型下载前，会检查：

- 模型缓存盘至少有 15 GB 可用空间；
- `datasets`、`torch`、`transformers`、`colpali_engine`、`lancedb`；
- 可用内存与 CPU/CUDA 设备。

2026-07-29 本机预检结果：

- H 盘缓存路径仅余 `14.77 GB`，低于 15 GB 硬门槛；
- `datasets`、`lancedb` 可用；
- `torch`、`transformers`、`colpali_engine` 不可用；
- 未安装 `psutil`，可用内存字段为 `null`。

因此本轮没有下载 ColPali 模型或 ViDoRe 数据，也没有填写虚构指标。资源满足后复现：

```powershell
python scripts/run_vidore_eval.py `
  --dataset vidore/docvqa_test_subsampled `
  --model vidore/colqwen2.5-v0.2 `
  --limit 2 `
  --top-k 5 `
  --cache-dir data/benchmarks/vidore_smoke/model_cache
```

输出保存在忽略目录 `data/benchmarks/vidore_smoke/results/`。

## MMDocRAG

仓库 fixture 继续用于离线回归：

```powershell
python scripts/run_mmdocrag_eval.py `
  --source fixture `
  --dataset tests/fixtures/mmdocrag_golden_test_set.json `
  --limit 3 `
  --markdown
```

公共数据模式使用流式读取，只规范化前 `limit` 条为
`query`、`expected_sources`、`language`、`modality`；缺少可解析目标来源的记录会被拒绝。
2026-07-29 已从官方 `MMDocIR/MMDocRAG/dev_15.jsonl` 真实流式读取并规范化前 3 条，
结果保存在忽略目录。官方媒体只提供约 1.05 GB 的 `doc_pdfs.zip` 和约 2.23 GB 的
`images.zip`，无法只下载这 3 条引用的媒体，因此本轮没有下载压缩包、没有运行检索，
上表指标继续留空。只有真实公共数据完成检索后，才会填写指标。

## 视频链路

真实 ffmpeg 的 5 秒样例、抽帧、时间戳元数据、文本/视觉双路索引与片段回传已通过。
`faster-whisper tiny` 的真实模型下载因当前 Hugging Face 网络/证书访问失败且本地无缓存
而阻断，详见 [视频 RAG](VIDEO_RAG.md)。
