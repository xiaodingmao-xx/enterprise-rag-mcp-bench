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
| ColPali page | `vidore/docvqa_test_subsampled` | 2 | 1.0000 | 1.0000 | 阿里云 2 核 CPU、bfloat16 真实模型冒烟 |
| MMDocRAG public | Hugging Face | — | — | — | 按用户要求跳过图片推理，不采用指标 |

这些集合过小，只能证明下载、嵌入、索引和排名链路可用，不能用于模型优劣结论。

## ViDoRe / ColPali

脚本输出固定包含 `provider`、`model`、`dataset`、`sample_count`、
`recall_at_5`、`ndcg_at_5` 和逐查询 `rank`。在任何数据或模型下载前，会检查：

- 模型缓存盘至少有 15 GB 可用空间；
- `datasets`、`torch`、`transformers`、`colpali_engine`、`lancedb`；
- 可用内存与 CPU/CUDA 设备。

2026-07-29 本机预检曾因空间与依赖不足安全阻断。经用户批准后，改在阿里云主机
`/data/rag_multimodal_cache/vidore` 缓存模型，以 2 核 CPU、`bfloat16` 完成 2 条
真实推理：

- provider：`colpali`；
- model：`vidore/colqwen2.5-v0.2`；
- 两条查询的正确页面均排第 1；
- Recall@5 与 nDCG@5 均为 `1.0000`；
- 报告：`20260729_154309_vidore_smoke.json`（服务器忽略目录，不提交）。

复现命令：

```powershell
python scripts/run_vidore_eval.py `
  --dataset vidore/docvqa_test_subsampled `
  --model vidore/colqwen2.5-v0.2 `
  --limit 2 `
  --top-k 5 `
  --device cpu `
  --dtype bfloat16 `
  --cache-dir /data/rag_multimodal_cache/vidore `
  --minimum-free-gb 8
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
2026-07-29 已从官方 `MMDocIR/MMDocRAG/dev_15.jsonl` 真实流式读取并规范化前 3 条。
利用 Hugging Face 压缩包的 HTTP Range 能力，只提取了这 3 条关联的 15 张候选图，
没有下载或解压完整图片集。随后用户要求跳过文档图片推理，因此不读取、不采用该任务
输出的指标，上表继续留空；这 3 条记录和媒体只保存在服务器忽略目录。

## 视频链路

真实 ffmpeg 的 5 秒样例、抽帧、时间戳元数据、文本/视觉双路索引与片段回传已通过。
阿里云主机还使用 `faster-whisper tiny`、CPU `int8` 对 1 条样例完成真实 ASR，
得到 `[0.000s-2.000s] Architecture Diagram.`，详见 [视频 RAG](VIDEO_RAG.md)。
