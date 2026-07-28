# Phase 1 多模态检索验收结果

执行日期：2026-07-28

## 真实服务冒烟

- 服务：阿里云百炼 `multimodal-embedding-v1`
- 图片向量维度：1024
- 文本向量维度：1024
- 架构图与对应文本的余弦相似度：0.429051
- `search_by_image` 带凭据端到端测试：通过

## 图片锚定消融

数据集：`tests/fixtures/multimodal_golden_test_set.json`

- 8 张真实 PNG：2 张目标图、6 张 hard negative
- 6 个查询：中英文各 3 个
- 评价口径：按目标图片 `source_path` 精确匹配，不使用 `has_image` 代理命中
- Top K：5
- Dual-path 视觉 RRF 权重：2.0

| 模式 | Recall@5 | Precision@5 | MRR@5 | nDCG@5 |
| --- | ---: | ---: | ---: | ---: |
| caption_only | 0.6667 | 0.1333 | 0.1417 | 0.2652 |
| dual_path | 1.0000 | 0.2000 | 1.0000 | 1.0000 |

原始本地报告：`eval/results/20260728_204007.json`。该目录按仓库规则不提交，
本文件保留可审计的核心结果。

## 说明

本组样本刻意包含 caption 缺失/低质量场景，用于验证联合视觉嵌入是否能弥补
caption-only 的召回缺口。它是小型工程验收集，不应替代 Phase 2 的 ViDoRe 或
MMDocRAG 公共基准。
