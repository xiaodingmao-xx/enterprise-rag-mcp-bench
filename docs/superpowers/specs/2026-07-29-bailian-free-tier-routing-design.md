# 百炼严格免费额度模型路由设计

## 1. 背景与目标

Modular RAG MCP Server 已支持通过百炼兼容接口调用文本生成、文本向量、
视觉向量和重排模型，但当前模型选择是静态配置。模型免费额度耗尽后，调用方
无法自动切换到另一个仍有免费额度的模型，也缺少应用侧的“禁止付费回退”边界。

本功能新增一个能力感知的严格免费额度路由层：

- 只调用用户明确确认已在百炼控制台开启“免费额度用完即停”的模型。
- 当前模型返回 `403 AllocationQuota.FreeTierOnly` 时，自动尝试同一能力的
  下一个已确认模型。
- 所有候选不可用时立即停止，不回退到任何未确认模型或按量付费 Provider。
- 根据免费额度过期时间优先使用更早到期的模型。
- 将模型选择、切换原因和响应 Token 用量写入现有日志与 Trace。

平台侧的“免费额度用完即停”开关是避免产生额外费用的最终保障。应用不能
查询或替代这个开关，因此 `confirmed_free_tier_only` 是用户对控制台状态的
显式声明，而不是应用自动探测的结果。

官方依据：

- https://help.aliyun.com/zh/model-studio/model-usage-statistics
- https://help.aliyun.com/zh/model-studio/error-code/
- https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api/

## 2. 范围

### 2.1 包含

- 文本生成：现有 `BaseLLM` / `LLMFactory` 调用链。
- OCR：现有图片文字识别或视觉解析调用链，模型为 `qwen3.5-ocr`。
- 文本向量：现有 `BaseEmbedding` / `EmbeddingFactory` 调用链。
- 严格白名单、到期时间过滤、额度耗尽切换、结构化错误和 Trace。
- 单元测试、配置示例和运维文档。

### 2.2 不包含

- `wan*`、`happyhorse*`、`qwen-image*` 等图像或视频生成能力。
- 未明确开启“免费额度用完即停”的视觉向量与重排模型。
- 自动操作百炼控制台、自动开启或关闭免费额度开关。
- 将本地 Token 统计作为百炼控制台剩余额度的权威来源。
- 在所有免费候选耗尽后转为资源包、节省计划或按量付费。

## 3. 方案选择

采用 Factory 上层的能力路由器，不修改每个模型 Provider 的核心协议，也不增加
独立代理服务。

```text
业务调用
  -> FreeTierRouterFactory
     -> FreeTierLLMRouter
        -> BailianLLM(model=A)
        -> 403 AllocationQuota.FreeTierOnly
        -> BailianLLM(model=B)
     -> FreeTierEmbeddingRouter
        -> BailianTextEmbedding(model=C)
```

该方案保留现有 Factory + Registry 架构，便于单元测试和逐能力启用，同时避免
引入额外服务。

## 4. 配置设计

在 `src/core/settings.py` 和 `config/settings.example.yaml` 增加：

```yaml
bailian_free_tier:
  enabled: false
  strict: true
  base_url: "${BAILIAN_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
  api_key: "${DASHSCOPE_API_KEY:-}"
  exhausted_state_path: "./data/db/bailian_free_tier_state.json"
  capabilities:
    text_generation:
      - model: "qwen3.7-max-2026-05-20"
        expires_at: "2026-08-20T23:59:59+08:00"
        confirmed_free_tier_only: false
      - model: "qwen3.7-max-2026-05-17"
        expires_at: "2026-08-24T23:59:59+08:00"
        confirmed_free_tier_only: false
      - model: "qwen3.7-max-preview"
        expires_at: "2026-08-24T23:59:59+08:00"
        confirmed_free_tier_only: false
      - model: "qwen3.7-plus-2026-05-26"
        expires_at: "2026-09-01T23:59:59+08:00"
        confirmed_free_tier_only: false
      - model: "qwen3.7-max-2026-06-08"
        expires_at: "2026-09-08T23:59:59+08:00"
        confirmed_free_tier_only: false
      - model: "kimi-k2.7-code"
        expires_at: "2026-09-14T23:59:59+08:00"
        confirmed_free_tier_only: false
      - model: "glm-5.2"
        expires_at: "2026-09-15T23:59:59+08:00"
        confirmed_free_tier_only: false
    ocr:
      - model: "qwen3.5-ocr"
        expires_at: "2026-09-14T23:59:59+08:00"
        confirmed_free_tier_only: false
    text_embedding:
      - model: "qwen3.7-text-embedding"
        expires_at: "2026-10-13T23:59:59+08:00"
        confirmed_free_tier_only: false
        dimensions: 1024
```

规则：

1. 公共示例配置默认关闭，所有候选也默认未确认，防止仅复制示例就产生外部调用。
2. `enabled: true` 且 `strict: true` 时，只选择
   `confirmed_free_tier_only: true` 且未过期的模型。
3. 同一能力按 `expires_at` 升序选择；相同到期时间保持配置顺序。
4. 文本向量模型在控制台开启用完即停前保持 `false`，不能被严格路由器调用。
5. 严格模式禁止配置普通 Provider 作为兜底。
6. 时间统一解析为带时区的 ISO 8601；缺少时区或格式错误时配置加载失败。
7. 用户私有且不提交 Git 的 `config/settings.yaml` 根据已核对的控制台状态，把
   文本生成候选和 `qwen3.5-ocr` 标记为 `true`；`qwen3.7-text-embedding`
   在用户手动开启平台开关前继续保持 `false`。

## 5. 组件设计

### 5.1 配置模型

新增 frozen dataclass：

- `FreeTierModelSettings`
- `FreeTierCapabilitySettings`
- `BailianFreeTierSettings`

配置加载时验证：

- 模型名称非空且同一能力内不重复。
- 到期时间合法并带时区。
- `strict` 模式至少有一个已确认的文本生成模型。
- 向量维度为正整数。
- API Key 不写入日志或异常文本。

### 5.2 路由核心

新增 `src/libs/model_routing/free_tier_router.py`：

- `FreeTierCapability`：`text_generation`、`ocr`、`text_embedding`。
- `FreeTierCandidate`：运行时不可变候选。
- `FreeTierExhaustedError`：所有免费候选不可用。
- `FreeTierConfigurationError`：严格模式配置不安全。
- `FreeTierModelRouter`：候选过滤、排序、调用和错误分类。

路由器接收可注入的 `invoke(model, request)` 函数，不直接依赖 HTTP 客户端，以便
复用于 LLM、OCR 和 Embedding。

### 5.3 Provider 适配

- `FreeTierLLM` 实现 `BaseLLM`，为每次尝试构造指定模型的 `BailianLLM`。
- `BailianTextEmbedding` 实现 `BaseEmbedding`，使用百炼文本向量接口，并区分
  `query` / `document` 输入类型。
- OCR 通过轻量适配器接入现有图片处理流程；不把 OCR 模型混入普通文本生成。
- Factory 仅在 `bailian_free_tier.enabled` 时返回对应包装器；关闭时保持现有行为。

## 6. 错误处理与费用安全

### 6.1 可切换错误

只有同时满足以下条件才标记当前模型额度耗尽并尝试下一个：

- HTTP 状态码为 403。
- 百炼响应错误码精确等于 `AllocationQuota.FreeTierOnly`。

错误码从 JSON 响应的 `code`、`error.code` 或兼容接口等价字段读取，不根据自然语言
消息模糊匹配。

### 6.2 不可切换错误

- 其他 403：权限、业务空间或模型授权错误，立即返回。
- 400/404：请求或模型配置错误，立即返回。
- 401：密钥错误，立即返回。
- 429：沿用 Provider 的有限退避重试，不标记额度耗尽。
- 5xx/网络错误：按现有重试策略处理；严格模式下不能转向普通付费 Provider。

### 6.3 所有候选耗尽

抛出 `FreeTierExhaustedError`，错误中只包含能力、已尝试模型和安全说明，不包含
API Key。上层 MCP/API 返回可操作的信息：

> 已确认的免费模型额度均不可用。系统已停止请求，未回退到按量付费模型。

### 6.4 耗尽状态

精确 403 后把模型记录到本地状态文件，避免每次请求重复尝试已耗尽模型。状态写入
采用临时文件原子替换，并包含：

- model
- capability
- exhausted_at
- reason_code
- configured_expires_at

读取失败时记录 warning 并从空状态启动。用户更新免费额度或控制台设置后，可通过
显式管理命令清除单个模型状态；不提供批量删除。

## 7. 可观测性

每次请求记录：

- capability
- selected_model
- attempted_models
- switch_count
- switch_reason
- prompt/input tokens
- completion/output tokens
- total tokens

不记录完整提示词、文档正文、图片内容或 API Key。本地 Token 数仅用于审计调用，
不展示为“剩余额度”。

## 8. 测试策略

所有外部调用在离线测试中 mock，并遵循测试先行：

1. 只选择已确认且未过期的候选。
2. 按到期时间排序。
3. 精确免费额度 403 后切换。
4. 非额度 403 不切换。
5. 429 不标记额度耗尽。
6. 全部耗尽时返回结构化错误。
7. 严格模式不存在普通 Provider 回退。
8. 状态文件跨实例生效，且单模型清除有效。
9. API Key 不出现在日志和异常中。
10. LLM、OCR、Embedding 三类适配器保持既有接口契约。
11. `enabled: false` 时现有行为零回归。

真实百炼冒烟最多每类 2–3 条，必须带 `llm` 标记且不进入默认 CI。

## 9. 与多模态升级收尾的关系

实现本功能后继续完成以下收尾项：

1. 图像嵌入内容哈希缓存。
2. 带语音短视频的端到端摄取、时间戳查询和以图搜帧。
3. ViDoRe/ColPali 与 MMDocRAG 各 2–3 条真实小样本验证；资源不足时保留可复现命令
   和明确的未测标记，不伪造数字。
4. 修复离线测试基线和配置缺失导致的测试错误。
5. 统一 sparse 默认值，接通或移除 `LLMQueryRewriter` 死代码。
6. 拆分超长 MCP 工具文件，更新 `plan/task_plan.md`。
7. 创建 Draft PR、运行 CI、处理失败后再申请合并。

## 10. 验收标准

- 已确认模型发生 `AllocationQuota.FreeTierOnly` 时自动切到下一个已确认模型。
- 未确认或已过期模型从不被调用。
- 所有已确认候选耗尽后请求停止，测试证明不存在付费 Provider 回退。
- OCR 与文本生成可使用对应免费模型；文本向量在控制台未确认前保持禁用。
- 外部真实冒烟不超过每类 3 条。
- 新增模块单测、离线回归、关键 Ruff 检查和 CI 均通过。
- 文档明确说明平台开关才是最终费用保障。
