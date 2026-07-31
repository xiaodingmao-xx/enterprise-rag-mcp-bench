# 多模态 RAG：图文联合嵌入与以图搜

Phase 1 在原有 caption 检索之外增加了独立的视觉向量通道。默认保持关闭，
所以升级后不会加载视觉模型，也不会调用云端接口；开启后，图片和查询文本进入
同一个联合嵌入空间，并与 Dense、BM25 结果通过加权 RRF 融合。

## 配置

复制 `config/settings.example.yaml` 为本地 `config/settings.yaml`，然后设置：

```yaml
vision_embedding:
  enabled: true
  provider: dashscope
  model: multimodal-embedding-v1
  dimensions: 1024
  retrieval_top_k: 20
  retrieval_weight: 0.5
```

阿里云百炼通道从环境变量 `DASHSCOPE_API_KEY` 读取凭据。不要把密钥写入 YAML
或提交到仓库。无云端凭据时可将 `provider` 改为 `local`；本地模型依赖按需加载，
且可用性可通过 provider 的 `available()` 检查。

## 数据流

1. 摄取流程照常抽取并登记 PDF 图片。
2. `ImageEmbedder` 将图片写入独立的 `{collection}__vision` 集合。
3. 图片 metadata 保留 `tenant_id`、ACL、来源页码、原始 chunk 和 caption。
4. 文本查询同时执行 Dense、BM25、Vision 三路召回；任一路故障时其余通道继续工作。
5. `search_by_image` 接受上传目录内的图片路径或 Base64 图片，并返回匹配图片及关联文本。

支持 JPG、PNG、BMP，默认最大 3 MiB。文件路径必须位于服务端允许的上传目录内；
Base64 输入只会暂存到该目录，并在请求结束后删除单个临时文件。

## MCP 调用

```json
{
  "name": "search_by_image",
  "arguments": {
    "image": "<允许目录内的路径或 Base64>",
    "collection": "default",
    "top_k": 5,
    "mode": "multimodal"
  }
}
```

`mode` 可选 `images`、`text` 或 `multimodal`。租户隔离和 ACL 与
`query_knowledge_hub` 使用同一请求上下文。

## 离线验证与消融

```powershell
python -m pytest -m "not llm" -q
python scripts/prepare_multimodal_eval.py --config config/settings.yaml
python scripts/run_ablation_eval.py --config config/settings.yaml --dataset tests/fixtures/multimodal_golden_test_set.json --collection golden_multimodal --top-k 5 --modes caption_only,dual_path --vision-enabled --vision-weight 2.0 --markdown
```

Golden set 含 6 个图片锚定查询，真值通过 `expected_image_ids` 或
`expected_image_sources` 描述。`image_evidence_recall@5` 只在目标图片被检回时计分；
旧的 `image_hit@5` 元数据代理指标仍保留用于兼容历史报告。

带凭据的真实冒烟测试应显式使用 `llm` 标记运行，避免 CI 或日常测试产生云端费用。
