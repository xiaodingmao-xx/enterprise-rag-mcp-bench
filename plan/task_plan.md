# 多模态 RAG 与严格免费额度升级进度

分支：`feat/multimodal-p1`

状态：`[x]` 完成，`[~]` 已实现但受外部资源阻断，`[ ]` 待完成。

## 多模态能力

- [x] 图文联合 Embedding 抽象、Factory/Registry、DashScope 与本地 Provider。
- [x] 图片向量写入 `{collection}__vision` 独立集合，保留租户与 ACL metadata。
- [x] 文本、视觉、页面检索与 RRF 融合。
- [x] MCP `search_by_image`、页面检索模式与 HTTP/MCP 合约。
- [x] 视觉 Embedding 的 SHA-256 + provider/model/dimensions SQLite 缓存。
- [x] ColPali 页面接口、LanceDB 多向量存储与确定性 MaxSim 合约测试。
- [x] ffmpeg 关键帧、时间戳 ASR metadata、双路索引与视频片段回传。
- [x] 5 秒确定性语音视频生成器与真实 ffmpeg 端到端测试。
- [x] ViDoRe ColPali 2 条实测：阿里云 2 核 CPU、`bfloat16` 真实推理完成，
  Recall@5 与 nDCG@5 均为 1.0000。
- [x] `faster-whisper tiny` 真实 ASR：阿里云 CPU `int8` 对 1 条样例完成，
  返回 `[0.000s-2.000s] Architecture Diagram.` 并生成真实关键帧。
- [x] MMDocRAG 公共 JSONL 真实流式读取并规范化 3 条。
- [~] MMDocRAG 3 条媒体检索：已用 HTTP Range 仅提取前 3 条关联的 15 张候选图，
  后按用户要求跳过文档图片推理；不读取、不采用该任务指标。

## 百炼“免费额度用完即停”

- [x] 默认关闭、所有候选默认未确认的公开配置。
- [x] 只允许 `confirmed_free_tier_only: true` 且未过期、未持久标记耗尽的候选。
- [x] 候选按到期时间排序。
- [x] 仅精确 `403 AllocationQuota.FreeTierOnly` 标记耗尽并自动尝试下一个模型。
- [x] 其他 403 立即停止；429 不标记耗尽；无普通付费模型回退。
- [x] 原子 JSON 状态与单模型清除命令，不提供批量清除。
- [x] 文本生成适配器与 Factory。
- [x] `qwen3.7-text-embedding` 适配器；因控制台显示未开启，本轮不做真实调用。
- [x] `qwen3.5-ocr` 适配器与显式 `bailian_free_tier` OCR 后端。
- [x] Trace 仅记录模型、切换原因、次数和 token 统计，不记录请求内容或密钥。
- [x] 文本真实冒烟 1 次：命中 `qwen3.7-max-2026-05-20`，返回 `OK`。
- [x] OCR 真实冒烟 1 次：命中 `qwen3.5-ocr`。
- [x] 未调用未开启的 Flash、文本 Embedding 或不支持该开关的多模态生成模型。

## 质量与发布

- [x] OpenAI Embedding 配置 Mock 回归修复。
- [x] Ragas / LangChain Community 依赖组合修复。
- [x] 缺本机配置的真实 API ingestion 测试归入 `llm` 标记。
- [x] MCP E2E 客户端持续排空 stderr，避免日志管道反压卡住响应。
- [x] 默认 sparse backend 统一为 `sqlite_fts5`。
- [x] 显式启用 `query_rewrite.provider: llm` 时由 `LLMFactory` 创建 rewriter。
- [x] 拆分 `query_knowledge_hub` 的 schema、格式化与响应处理职责；
  `search_by_image.py` 已降至 300 行以内。
- [x] 完整离线测试：1854 passed、1 skipped、59 deselected。
- [x] 用户要求停止视频测试后，补跑非视频离线回归：
  1843 passed、1 skipped、70 deselected。
- [x] Ruff correctness、`pip check`、差异检查与 Python 编译检查均通过。
- [x] 已提交并推送至 Draft PR #2；提交 `0d8a467` 对应 GitHub Actions CI run #7
  已完成且结论为 `success`。

## 验收约束

- 不运行完整公开数据集；每项真实能力最多 3 次调用。
- 不提交 API Key、模型缓存、生成媒体或评估结果缓存。
- `enabled: false` 时保持原行为且零外部调用。
- 只有真实模型完成推理后才填写对应指标。
