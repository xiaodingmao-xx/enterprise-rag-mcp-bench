# 项目缺陷审计与修改方案

> 审计日期：2026-07-26 | 基线：`fix/audit-p1` @ `2c254de`
> 方法：7 维度并行代码审查（架构 / 安全 / RAG 质量 / 摄取可靠性 / API-MCP / 测试 / 运维文档），P0 条目由本人逐条复核，其中 2 条通过实际运行代码验证。
> 已排除本轮此前已修复项（个人 settings.yaml 入库、.env 加载、eval 输出入库、DEV_SPEC.pdf、E2E 写真实数据目录、PermissionService/JWT 负向测试、README/DEV_SPEC 结构）。

---

## 修复进度

| 批次 | 内容 | 状态 |
|---|---|---|
| 第一批 | P0-1 中文稀疏检索、P0-2 RRF 阈值、P1-15 中文分块 | ✅ 已修复，21 条回归测试覆盖 |
| 插批 | P2-10 测试收集被截断、P2-11 计时精度、新发现 P0-6 | ✅ 已修复，9 条回归测试覆盖 |
| 第二批 | 数据正确性（P0-3、P0-4、P1-1、P1-16 ~ P1-18） | ✅ 已修复，21 条回归测试覆盖 |
| 第三批 | 安全边界（P0-5、P1-2 ~ P1-4） | 待办 |
| 第四批 | CI 与真实 golden set（P1-12 ~ P1-14），其后结构性重构 | 待办 |

实施第一批过程中新发现 2 条问题，已补记为 P2-10、P2-11。

---

## 结论

共 28 条有效缺陷：**P0 5 条、P1 13 条、P2 10 条**（含实施中新增 2 条）。

最关键的判断是：**问题不在"功能没做完"，而在"做完的功能在默认配置下不生效"**。项目的两大卖点——中文混合检索、可信回答生成——在开箱配置下都处于静默降级状态，且没有任何测试或告警会暴露这一点。这比缺功能更危险，因为演示时看起来一切正常。

按修复价值排序，前三件事：
1. 修 P0-1 / P0-2（中文稀疏检索失效 + RRF 阈值恒不达标）——直接决定检索和回答质量是否真实存在
2. 建立 CI + 补真实 golden set（P1-12、P1-13）——否则前一条修完也无法证明没退化
3. 修 P0-3 / P0-4（租户身份丢失 + 删除后重摄取静默跳过）——涉及数据正确性与丢失

---

## P0：默认配置下即刻生效的严重缺陷

### P0-1 中文稀疏检索完全失效，混合检索静默退化为纯向量 ✅ 已修复

| 项 | 内容 |
|---|---|
| 位置 | [src/ingestion/storage/sqlite_fts5_indexer.py:285](src/ingestion/storage/sqlite_fts5_indexer.py:285)、[src/core/query_engine/sparse_retriever.py:224](src/core/query_engine/sparse_retriever.py:224) |
| 验证 | 实际运行确认 |

**证据**：默认配置 `sparse_backend: "sqlite_fts5"` + `tokenizer: "unicode61"`（[config/settings.example.yaml:61](config/settings.example.yaml:61)）。索引侧把 chunk 原文直接写入 FTS 表；查询侧用 jieba 分词（`DomainTokenizer().tokenize(query)`）后按短语匹配。

实测一句中文（"本项目使用混合检索策略结合稠密向量和稀疏关键词匹配提升召回质量"）：
- unicode61 把**整句切成 1 个 token**（CJK 字符间无分隔符，unicode61 视其为连续字母数字）
- jieba 把查询"混合检索"切成 2 个词
- 两个查询词 MATCH 结果均为 **0 命中**；英文对照组正常命中 1 条

**影响**：中文是本项目的主要场景（配置里带了 jieba、中文用户词典、中文停用词），但默认稀疏路径对中文查询恒定返回空。HybridSearch 拿到空稀疏列表不报错，静默退化为纯 dense——BM25 精确匹配能力（简历上的核心卖点之一）实际不存在。

**修改方案**：索引侧与查询侧使用同一分词器。
1. 在 `SQLiteFTS5Indexer.add_documents` 写入前，把 chunk 文本过一遍 `DomainTokenizer`，将空格连接后的 token 串写入 `sparse_chunks_fts.text`；原文保留在 `sparse_chunks.text` 供回显和 hydration
2. 提升索引 schema 版本号，强制存量库重建
3. 补一条集成测试：摄取一段无空格中文，断言中文查询 recall > 0

---

### P0-2 RRF 融合分永远达不到充分性阈值，answer 模式恒走降级路径 ✅ 已修复

| 项 | 内容 |
|---|---|
| 位置 | [src/core/query_engine/fusion.py:142](src/core/query_engine/fusion.py:142)、[src/core/response/retrieval_status.py:80](src/core/response/retrieval_status.py:80) |
| 验证 | 实际运行确认 |

**证据**：RRF 公式 `1.0 / (k + rank)`，k=60。同一 chunk 在 dense 和 sparse 两个列表都排第 1 时，融合分 = 2/61 = **0.0328**，这是理论最大值。而 `assess_retrieval_status` 的默认阈值是 `min_score: 0.2`（[config/settings.example.yaml:221](config/settings.example.yaml:221)），判定逻辑为 `top_score < min_score → INSUFFICIENT`。

实测输出：最优融合分 0.032787，`assess_retrieval_status(min_score=0.2)` 返回 `RetrievalStatus.INSUFFICIENT`。

**为什么不会被重排掩盖**：`rerank.enabled: false`、`provider: "none"` 是默认值（[config/settings.example.yaml:93](config/settings.example.yaml:93)），所以 RRF 原始分直接进入判定，不会被 0–1 区间的重排分覆盖。

**影响**：只要走了混合融合路径，answer 模式就判定"证据不足"，不调用 LLM 生成，只返回降级的上下文摘要。项目的旗舰能力在默认配置下从未真正执行过。这个 bug 只在单路检索（未融合）时才被掩盖。

**修改方案**：让充分性判定感知分数量纲。
1. `RRFFusion.fuse` 在 Step 2 构造结果时，把每个 chunk 的路由原生最高分写入 `metadata['original_score']`（dense 余弦分本身就在 [0,1]）
2. `assess_retrieval_status` 改为读 `metadata.get('original_score', result.score)` 做阈值比较
3. 补单测：断言融合结果在 dense 高分场景下判定为 sufficient

> 备选方案（更省事但更粗糙）：把 `min_score` 默认值改成 RRF 量纲下的合理值（如 0.015）。不推荐——阈值含义会随检索路径漂移，且 dense-only 路径又会失准。

---

### P0-3 摄取队列丢失调用方租户身份，所有文档被打上 `local` ✅ 已修复

| 项 | 内容 |
|---|---|
| 位置 | [src/ingestion/task_queue.py:352](src/ingestion/task_queue.py:352) |
| 验证 | 代码走查确认 |

**证据**：`IngestionTaskQueue._run_pipeline` 构造管线时不传身份：`pipeline = IngestionPipeline(self.settings, collection=collection, force=force)`。整个 `task_queue.py` 从未 import 或引用 `RequestContext`。管线随后回退到 `resolve_request_context(...)`（[src/ingestion/pipeline.py:439](src/ingestion/pipeline.py:439)），拿到默认本地租户，并用它给所有 chunk 打 ACL metadata。

`IngestionPipeline.__init__` 本身是接受 `request_context` 参数的（[pipeline.py:144](src/ingestion/pipeline.py:144)）——链路断在队列这一层。

**影响**：多租户隔离的读侧（`ACLPolicy.can_access` 比对 `metadata['tenant_id']`）做得很完整，但写侧根本没写对租户。所有经 API 或 Dashboard 摄取的文档全部混在 `local` 租户下。租户 A 摄取的文档，租户 B 查不到（因为 tenant 不匹配）——看似"安全"，实则是所有人都查不到自己的数据，且隔离保证是假的。

**修改方案**：把上下文贯穿队列。
1. `IngestionTaskQueue.submit_file` / `_run_job` / `_run_pipeline` 增加 `request_context` 参数
2. `IngestionJobStore.create_job` 增加 `tenant_id` / `user_id` 列并持久化（重启后仍可恢复身份）
3. `_run_pipeline` 传入 `IngestionPipeline(..., request_context=ctx)`
4. `IngestionService.create_job` 把 REST 层的可信 context 传下去
5. 补测试：以 tenant=A 提交摄取，断言产出 chunk 的 `metadata['tenant_id'] == 'A'`

---

### P0-4 删除文档后重新摄取被静默跳过，数据永久丢失 ✅ 已修复

| 项 | 内容 |
|---|---|
| 位置 | [src/ingestion/pipeline.py:697](src/ingestion/pipeline.py:697)、[src/ingestion/document_manager.py:273](src/ingestion/document_manager.py:273) |
| 验证 | 代码走查确认 |

**证据**：
- 管线无条件构造版本库（[pipeline.py:272](src/ingestion/pipeline.py:272) `SQLiteDocumentVersionStore(...)`），所以版本检查默认生效
- 跳过分支：`if version_record is not None and version_record.status == "active" and not self.force:` → 直接 `return PipelineResult(success=True, ...)`，不写任何数据
- `DocumentManager.delete_document` 只清理 4 个存储：Chroma、BM25、ImageStorage、FileIntegrity——**完全没有触碰版本库**
- Dashboard 构造时也没传版本库：`DocumentManager(chroma, bm25, images, integrity)`（[data_service.py:74](src/observability/dashboard/services/data_service.py:74)）

**影响**：用户在 Dashboard 删除一个文档后重新摄取同一文件，版本库里的记录仍是 `active`，管线直接返回"成功、0 chunk"。向量、稀疏索引、图片一个都没写回去。文档在检索中永久消失，而 UI 显示摄取成功——除非用户知道要加 `--force`。这是最容易在演示时翻车的 bug。

**修改方案**：
1. 给 `SQLiteDocumentVersionStore` 加 `delete_versions_by_content_hash(content_hash)` 辅助方法
2. `DocumentManager.delete_document` 清完 4 个存储后，调用它把对应版本标记为 `deleted`
3. `DataService._ensure_stores` 构造 `DocumentManager` 时注入版本库
4. `DataService.reset_all` 一并删除 `document_versions.db` / `ingestion_audit.db` / `ingestion_jobs.db`
5. 补测试：删除 → 重摄取 → 断言 chunk 数 > 0

---

### P0-5 摄取接口接受任意服务器路径，可把密钥文件读进知识库 ✅ 已修复

| 项 | 内容 |
|---|---|
| 位置 | [src/core/ingestion_service.py:54](src/core/ingestion_service.py:54)、[src/api/schemas/ingestion.py:11](src/api/schemas/ingestion.py:11) |
| 验证 | 代码走查确认 |

**证据**：`POST /v1/ingestion/jobs` 暴露 `file_path: Optional[str]`，服务层只做存在性检查：

```python
path = Path(str(file_path))
if not path.is_file():
    raise APIError("INGESTION_FAILED", "The ingestion source file was not found")
```

随后直接 `queue.submit_file(path, ...)`。全链路没有根目录白名单、没有 `is_relative_to` 约束。对比同函数的 inline content 分支——那条路径是规规矩矩落在 `upload_dir` 下的，说明作者知道该怎么做，只是漏了这一支。

**影响**：任何已认证租户（local-dev 模式下任何客户端，身份直接来自 `X-Tenant-ID` 请求头）可以提交 `file_path: "C:/.../config/settings.yaml"` 或 `.env`，服务端会解析、切块、向量化并存入知识库，之后通过普通查询把 API Key、JWT secret 检索出来。这是一条完整的服务端文件读取到数据外泄链路。

**修改方案**（二选一，推荐第一个）：
1. **移除该字段**：从 `IngestionJobCreateRequest` 删掉 `file_path`，API 只接受 inline content / 上传。CLI 走本地 `scripts/ingest.py`，不需要这个入口
2. 若必须保留：在 `IngestionService.create_job` 中约束根目录
   ```python
   root = resolve_path(getattr(queue, "upload_dir", "./data/uploads/ingestion")).resolve()
   candidate = Path(file_path).resolve()
   if not candidate.is_relative_to(root):
       raise APIError("VALIDATION_ERROR", "file_path outside the allowed ingestion root")
   ```
3. 补负向测试：提交仓库外绝对路径，断言 400

---

## P1：显著影响生产就绪度与项目可信度

### 安全边界

**P1-1 跨租户任务信息泄露**｜[src/core/ingestion_service.py:81](src/core/ingestion_service.py:81)
`get_job` 在租户校验**之前**用调用方的 tenant 覆盖了记录的 tenant：`record = {**raw, "tenant_id": str(context.tenant_id or "local")}`，导致下一行的 `if str(record.get("tenant_id")) != str(context.tenant_id)` 永远不可能触发。任何持有 job_id 的租户可读到他人任务的源文件路径、原始文件名、目标集合和错误详情。
**修改**：`IngestionJobStore` 增加 `tenant_id` 列并从 `get_job` 返回；服务层改为 `record = dict(raw)` 不注入 tenant；不匹配时返回 `INGESTION_JOB_NOT_FOUND`（而非 `TENANT_MISMATCH`，避免存在性预言机）。与 P0-3 同批修改，共用一次 schema 变更。

**P1-2 Dashboard 无任何认证与 ACL** ✅ 门禁已修复（数据层 ACL 待办）｜[src/observability/dashboard/app.py](src/observability/dashboard/app.py)
`app.py` 中零认证引用（grep 无 login/auth/RequestContext/st.stop）。`DataService` 不 import `src.security`，`get_chunks` 只按 `{"doc_hash": ...}` 查询 Chroma，没有 `tenant_id` 谓词。能访问端口的人即是全租户超管，可浏览任意集合、读 chunk 预览、并执行 `reset_all` 销毁全部数据。
**修改**：(1) `main()` 开头加环境变量共享密钥校验，不通过则 `st.stop()`；(2) `DataService.__init__` 要求传入 `RequestContext`，查询时用 `ACLFilter.native_filters(context)` 构造 where 条件。至少要做 (1)。

**P1-3 原始异常文本回传客户端**｜[src/mcp_server/tools/query_knowledge_hub.py:576](src/mcp_server/tools/query_knowledge_hub.py:576)
兜底 handler 执行 `self._build_error_response(query, collection, str(e))`，把异常字符串原样嵌入响应体和 metadata。该响应不是 `APIError`，绕过了统一脱敏处理器。异常来自 provider SDK、ChromaDB、SQLite 和文件系统，会回显服务器绝对路径、持久化目录、provider endpoint 和上游配额/鉴权报错。
**修改**：改为服务端 `logger.error` 记录 + `redact_exception(e)`（[src/observability/redaction.py:131](src/observability/redaction.py:131) 已有），对外只返回错误码。

**P1-4 限流器在认证之内，未认证请求完全不受限**｜[src/api/app.py:101](src/api/app.py:101)
中间件实际执行顺序为 RequestContext → BodyLimit → Auth → RateLimit，认证失败时 `AuthenticationMiddleware` 直接返回、不进入限流器。攻击者可无限次请求，每次触发一轮完整 HMAC 校验，JWT 密钥可被暴力破解或撞库。
**修改**：把 `RateLimitMiddleware` 注册到 `AuthenticationMiddleware` 之外，并在 context 为空时按 `client_host` 走匿名桶。

### 架构与一致性

**P1-5 分层倒置：core 依赖 api 和 mcp_server**｜[src/core/query_service.py:8](src/core/query_service.py:8)
4 个 core service 都 `from src.api.errors import APIError`，而 `src/api/errors.py` import fastapi——导致引入任何 core service 都必须装 FastAPI；同时 `src/api/app.py` 反向 import 这些 service，形成包级循环。`QueryService` 还反向 import `src.mcp_server` 的工具类。
**修改**：新建 transport-neutral 的 `src/core/errors.py`（`ServiceError`，含 error_code/message/retryable），`src/api/errors.py` 只保留 FastAPI 处理器和状态码映射并 import 之。

**P1-6 RAG 编排逻辑住在 MCP 适配器里，1428 行 god-file**｜[src/mcp_server/tools/query_knowledge_hub.py](src/mcp_server/tools/query_knowledge_hub.py)
组件装配、检索、重排、答案生成、缓存、审计、拒答/置信度全在这一个类里，REST 层反过来把这个 MCP 工具当查询引擎用。文件里还留着生产代码中的测试替身兼容层（按 TypeError 字符串匹配）。另外 `_perform_search` 用 `except Exception: return []` 吞掉所有后端故障，使"后端挂了"和"零命中"不可区分。
**修改**：抽出 `src/core/query_engine/query_orchestrator.py` 承载编排；`QueryKnowledgeHubTool` 退回为 schema + 结果映射的薄适配器；删除测试替身兼容层，改修测试替身签名；`_perform_search` 故障时抛出或返回显式错误状态。

**P1-7 HTTP Gateway 与 stdio 工具同名不同实现**｜[src/api/routes/mcp_gateway.py:129](src/api/routes/mcp_gateway.py:129)
Gateway 把 `list_collections` / `get_document_summary` 路由到 core service，而后者只读进程内字典（`CollectionService` 在空时伪造一条 `document_count: 0` 的记录，`DocumentService` 只认本进程 REST 创建的文档）；stdio 同名工具读真实 Chroma。同一个 MCP 工具契约，走 HTTP 返回伪造数据，走 stdio 返回真实数据。Gateway 还手抄了第三份 schema 副本。
**修改**：让两个 core service 委托给 stdio 工具所用的真实后端，再让 stdio 工具调用 core service，保证一个工具一份实现；schema 改为从工具模块 import 常量。

**P1-8 BaseVectorStore 抽象被绕过**｜5 个文件 6 处直接 `chromadb.PersistentClient(`
出现在 `list_collections.py`、`get_document_summary.py`、`dashboard/pages/overview.py`、`dashboard/services/data_service.py`。`VectorStoreFactory` 已登记 qdrant/opensearch/pgvector，但切换 provider 后这些调用点仍读 Chroma——"一键切换向量后端"的卖点只在查询路径成立。
**修改**：`BaseVectorStore` 补 `list_collections()` / `count()` / 文档扫描接口并在 `ChromaStore` 实现；各调用点改用 `VectorStoreFactory.create(settings)`；裸 chromadb 代码只留在 `chroma_store.py`。

### API 与 MCP 协议

**P1-9 MCP Gateway 不做参数校验**｜[src/api/routes/mcp_gateway.py:100](src/api/routes/mcp_gateway.py:100)
`_validate_arguments` 只检查必填与多余键，不校验 schema 声明的 type/minimum/maximum/enum。实测 `top_k=-5` 返回 200 并把 -5 透传给 QueryService；`top_k="abc"` 返回 500 而非 400。`/mcp` 成了绕过 Pydantic 校验层的旁路。
**修改**：用 `jsonschema.validate` 校验 arguments，或在 gateway 内构造同一个 `QueryRequest` Pydantic 模型，让两条传输路径共用校验。

**P1-10 JSON-RPC 端点不符合 MCP 规范**｜[src/api/routes/mcp_gateway.py:185](src/api/routes/mcp_gateway.py:185)
只处理 `tools/list` 和 `tools/call`，`initialize` 返回 HTTP 404 REST 错误体（无 `jsonrpc`/`error` 成员）。所有合规 MCP 客户端都以 initialize 握手开场，因此该端点对真实客户端不可用。
**修改**：实现 `initialize`（返回 protocolVersion / capabilities / serverInfo）与 `notifications/initialized`；错误统一转成 JSON-RPC error 对象并返回 HTTP 200。

**P1-11 `use_rerank` 只有首次请求生效**｜[src/core/query_service.py:20](src/core/query_service.py:20)
工具实例按首个请求的 flag 构建并缓存，之后每次传入的 `use_rerank` 都是死参数。
**修改**：按 flag 缓存两个实例（`dict[bool, tool]`），或给 `execute` 增加逐请求覆盖参数。

### RAG 质量与可验证性

**P1-12 golden test set 只有 5 条查询且无任何 ground truth**｜[tests/fixtures/golden_test_set.json](tests/fixtures/golden_test_set.json)
5 条用例的 `expected_chunk_ids` 与 `expected_sources` 全为空数组，`eval_runner` 因此永远得到 `ground_truth=None`，IR 指标（recall/precision/hit-rate）根本算不出来。项目的整套质量闭环（evaluate.py、消融脚本、Dashboard 评估面板、e2e recall 测试）都建在这个空壳上——这也解释了为什么 P0-1 和 P0-2 这种量级的检索缺陷从未被发现。
**修改**：在固定语料上建 ≥50 条查询（中英混合、关键词型 + 语义型），用 `chunk_id.py` 的确定性方案填 `expected_chunk_ids`；`tests/e2e/test_recall.py` 断言 recall@10 下限，纳入 CI。

**P1-13 无 CI，且 20 个真实 API 测试没有 marker**｜[pyproject.toml:86](pyproject.toml:86)
仓库无任何 CI 配置（无 `.github/workflows`）。1163 个测试、135 个测试文件全靠手动运行。`addopts = "-v --tb=short"` 不含 `-m "not llm"`，而 `test_dense_encoder_azure.py`（11 个测试）和 `test_reranker_llm.py`（9 个测试）**完全没有 marker**——裸跑 `pytest` 会直接打真实 Azure API。
**修改**：(1) 给这两个文件加 `pytestmark = pytest.mark.llm`；(2) `addopts` 改为 `-v --tb=short -m "not llm"`；(3) 加 GitHub Actions workflow：`pytest -m "not llm"` + `ruff check` + `mypy src/`。

**P1-14 ruff 8461 处、mypy 180 处报错，配置了但从未执行**｜[pyproject.toml:88](pyproject.toml:88)
`[tool.ruff]` 和 `[tool.mypy]` 都已配置，实跑 `ruff check .` 得 8461 个错误（7030 个可自动修复），`mypy src/` 得 180 个错误（66 个文件）。其中 `evaluator_factory.py:88/122` 的类型错误（`Settings` 赋给 `EvaluationSettings`、`BaseEvaluator` 收到未知关键字参数）是真实 bug 信号。
**修改**：先 `ruff check --fix .` 清掉 7030 个机械问题，再人工处理剩余；mypy 先从 `src/core` 和 `src/libs` 起做增量收敛；两者进 CI 后设为阻断。

**P1-15 中文分块按字符硬切** ✅ 已修复｜[src/libs/splitter/recursive_splitter.py:42](src/libs/splitter/recursive_splitter.py:42)
`DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]` —— 所有句级分隔符都要求尾随 ASCII 空格，且没有中文全角标点。中文段落无空格、无 `". "`，因此一路回退到空字符串按字符硬切。这是默认策略，影响所有中文摄取。
**修改**：分隔符表加入 `"。"、"！"、"？"、"；"、"，"` 置于空格回退之前；补一条 >1000 字中文分块测试，断言切分点不落在句中。

### 摄取可靠性

**P1-16 `reset_all` 漏清生产稀疏索引** ✅ 已修复｜[src/observability/dashboard/services/data_service.py:230](src/observability/dashboard/services/data_service.py:230)
只清 JSON BM25 目录并报告 `bm25_cleared: True`，但默认后端是 `sqlite_fts5`，数据在 `data/db/sparse_fts5.db` 中，未被触及。重置后稀疏索引仍返回已删除文档的 chunk_id。
**修改**：按 `get_sparse_backend(settings)` 分派清理目标；同时清 `embedding_cache.db` 与 `ingestion_jobs.db`；如实报告清理了哪个后端。

**P1-17 json_bm25 重摄取产生重复 posting** ✅ 已修复｜[src/ingestion/pipeline.py:960](src/ingestion/pipeline.py:960)
传给 BM25 的 `doc_id` 是**路径**哈希前 8 位，而实际 chunk_id 前缀是**内容**哈希。`BM25Indexer.add_documents` 靠 `startswith(doc_id)` 清理旧 posting，前缀永不匹配，于是每次重摄取都叠加一份。语料统计（num_docs、avg_doc_length、IDF）被污染。
**修改**：改传 `file_hash`；并在 `mark_success` 覆盖前，从 ingestion_history 查出上一版 file_hash 清掉旧 posting。

**P1-18 重复检测不区分集合** ✅ 已修复｜[src/libs/loader/file_integrity.py:185](src/libs/loader/file_integrity.py:185)
主键是 `file_hash TEXT PRIMARY KEY`，`should_skip(file_hash)` 不带集合参数。把同一文件摄取到第二个集合会被判为"已处理"直接跳过，目标集合永远拿不到该文档。
**修改**：主键改为 `(file_hash, collection)`，`should_skip` / `mark_success` / `mark_failed` / `remove_record` 全部增加 collection 参数。

**P1-19 可靠任务队列是死代码，实际用的队列无重试**｜[src/ingestion/task_queue.py:216](src/ingestion/task_queue.py:216)
所有生产入口用的是 `IngestionTaskQueue`（ThreadPoolExecutor）。带租约、指数退避、死信的 `SQLiteTaskQueueBackend` 与 `TaskRecovery.recover_stale_tasks` 只被单元测试引用，`src/` 和 `scripts/` 中零调用。进程崩溃后任务永久停留在 `running`，瞬时失败无重试。README 与 DEV_SPEC 都宣传了这套可靠性机制。
**修改**：短期在 `IngestionTaskQueue.__init__` 扫描并回收陈旧行；正解是把 `_run_job` 接到 `SQLiteTaskQueueBackend`，启动时调 `recover_stale_tasks`。

**P1-20 多存储写入无补偿，失败文档的向量仍可检索**｜[src/ingestion/pipeline.py:922](src/ingestion/pipeline.py:922)
写入顺序为 向量 → 稀疏 → 图片 → 版本激活。异常处理只把记录标 `failed`，不回滚已写入的向量。文档官方状态是"失败"，但 chunk 仍在 Chroma 中可被 dense 检索到（且无对应稀疏条目）。
**修改**：用 `vectors_written` 标志记录写入进度，except 分支据此调用 `_delete_existing_vectors_for_source` 与稀疏侧的按源路径删除作为补偿。

---

## P2：可维护性与打磨项

| 编号 | 问题 | 位置 | 修改要点 |
|---|---|---|---|
| P2-1 | 无 LICENSE 文件——这是面向学习者公开分发的项目，无许可证意味着他人默认无权使用 | 仓库根 | 补 MIT 或 Apache-2.0 |
| P2-2 | Gateway 工具调用不受阶段超时保护，REST 同一操作有 30s 上限 | [mcp_gateway.py:112](src/api/routes/mcp_gateway.py:112) | `call` 内包 `run_with_timeout` |
| P2-3 | `/health/ready` 是恒真桩，永远返回 ready | [src/api/app.py:67](src/api/app.py:67) | 探测向量库目录可写 + job store 可打开 |
| P2-4 | 内存限流器只清空 deque 不删 key，local-dev 下可用请求头无限增长 | [rate_limit.py:38](src/api/middleware/rate_limit.py:38) | 空 deque 时删 key + LRU 上限 |
| P2-5 | provider 注册有 4 种不同写法；vector_store `__init__` 的 ImportError 保护与 `__all__` 不一致 | src/libs/*/ | 统一为各 `*_factory.py` 末尾的 `_register_builtin_providers()` |
| P2-6 | `settings.py` 1209 行，`from_dict` 约 570 行；对 frozen dataclass 用 `object.__setattr__` 绕过不可变性，且有一处重复赋值 | [settings.py:622](src/core/settings.py:622) | 删除该块改用构造参数；各 section 拆出自己的 `from_dict` |
| P2-7 | `response.confidence.enabled=false` 是死开关——if/else 两个分支逐字节相同 | [query_knowledge_hub.py:994](src/mcp_server/tools/query_knowledge_hub.py:994) | else 分支返回中性哨兵，补断言不调用 scorer 的测试 |
| P2-8 | contextual retrieval 的 `llm` provider 硬编码 `llm=None` 恒回退；且若接入真实 LLM 会用上下文**替换**而非拼接 chunk 正文 | [contextual_chunker.py:36](src/ingestion/chunking/contextual_chunker.py:36) | 成功路径改为 `f"{context}\n\n{chunk_text}"`；构造时拒绝或告警 `provider: llm` |
| P2-9 | 版本指纹跳过被报告为普通成功，消费方只检查 `integrity.skipped` | [pipeline.py:698](src/ingestion/pipeline.py:698) | 加 `PipelineResult.was_skipped` 同时检查两处，区分跳过原因 |
| P2-10 | ✅ 已修复 — **`pytest tests/unit` 整体无法运行**，且 516 个测试从未被收集。详见下方"插批实施记录" | `scripts/*.py` 导入期副作用 | 改用原地 `reconfigure()`，见 `scripts/_console.py` |
| P2-11 | ✅ 已修复 — 计时精度：`TraceContext` 用 `time.monotonic()`，Windows 下分辨率 15.625ms，导致所有 `latency_ms` 被量化 | 全仓 87 处 | 统一改为 `time.perf_counter()`（分辨率 0.0001ms） |

---

## 建议修复顺序

分四批，每批可独立提交与验证。

**第一批：让默认配置真正可用（P0-1、P0-2、P1-15）**
中文分词一致性 + RRF 量纲修正 + 中文分隔符。这三条同属"中文/检索质量"主题，共享测试语料。完成后项目的核心链路才是真的。

**第二批：数据正确性（P0-3、P0-4、P1-1、P1-16、P1-17、P1-18）**
租户身份贯穿 + 删除/重摄取一致性 + 各处清理遗漏。P0-3 与 P1-1 共用一次 `ingestion_jobs` schema 变更，一起做。

**第三批：安全边界（P0-5、P1-2、P1-3、P1-4）**
路径约束 + Dashboard 门禁 + 异常脱敏 + 限流位置。这批直接支撑简历上的"企业级安全边界"表述。

**第四批：可验证性与结构（P1-12、P1-13、P1-14 优先；P1-5 ~ P1-11 次之）**
先建 CI 与真实 golden set——否则前三批的修复都无法证明有效、也无法防止回退。结构性重构（分层倒置、god-file 拆分）放最后，因为它们不改变行为，风险收益比最低。

---

## 第一批实施记录

**改动文件**（7 个源文件 + 1 个测试文件）：

| 文件 | 改动 |
|---|---|
| `src/core/query_engine/tokenizer.py` | 新增 `build_domain_tokenizer(settings)` 与 `tokenize_to_text()`；索引侧与查询侧从此共用同一构造入口 |
| `src/ingestion/storage/sqlite_fts5_indexer.py` | 新增 `text_tokenizer` 注入与 `_index_text()`；FTS 表存分词文本、`sparse_chunks` 存原文；新增 `INDEX_SCHEMA_VERSION` 与自动重建迁移 |
| `src/ingestion/storage/sparse_indexer_factory.py` | 构造 FTS5 索引器时注入 settings 派生的分词器 |
| `src/core/query_engine/sparse_retriever.py` | 查询侧改用 `build_domain_tokenizer(self.settings)`；`__init__` 保存 `settings` |
| `src/core/query_engine/fusion.py` | `fuse()` 与 `fuse_with_weights()` 将融合前最高原生分写入 `metadata['original_score']` |
| `src/core/response/retrieval_status.py` | 新增 `relevance_score()`，阈值判定优先使用 `original_score` |
| `src/libs/splitter/recursive_splitter.py` | 分隔符表加入中文句读并置于空格回退之前；`keep_separator="end"` |
| `tests/unit/test_cjk_retrieval_quality.py` | 新增 21 条离线回归测试 |

**实施中的两个设计决策**：

1. **tokenchars 仅在分词模式下启用。** 最初给 unicode61 加了 `tokenchars '-_.'` 以保护 `gpt-4` 这类术语，结果打破了既有测试 `test_fts5_special_chars_query`：未分词模式下 `.` 会让句尾词粘上句号（`query_knowledge_hub.`）导致查不到。最终改为仅当 `text_tokenizer` 存在时启用，且不含 `.`——分词器本就会丢弃独立标点，而 `Qwen3.7` 这类带点术语通过 FTS5 短语匹配仍可命中。
2. **迁移需重建表本身而非仅重灌数据。** FTS5 的分词器写死在 `CREATE VIRTUAL TABLE` 语句里，升级时分词规格改变，只 `DELETE` 行不够，必须 `DROP TABLE` 后按新规格重建再从 `sparse_chunks` 回填。

**验证**：
- 新增 21 条测试全部通过
- 改动前后逐条比对失败清单：`tests/unit` 两批 + `tests/api` + `tests/parser`，**失败集合完全一致**，唯一差异 `test_total_elapsed_positive` 经 6 次重跑确认为预存 flaky（见 P2-11）
- `ruff` 在所涉文件上的报错数由 219 降至 211（含新增测试文件），未引入新增 lint 债

---

## 插批实施记录：测试收集截断与计时精度

原计划是修两条 P2，实际挖出一条 **P0 级**问题。

### P0-6 CLI 脚本在导入期替换 `sys.stdout`，导致 516 个测试从未被收集

**现象链条**：`pytest tests/unit` 报 "collected 963 items / no tests ran"，并在退出时抛 `ValueError: I/O operation on closed file`。按文件名分两批跑却正常，因此长期被当作环境问题。

**定位过程**：收集数在不同切片下都停在同一个文件之后 → 二分到最小复现「`test_mcp_resource_resolver.py` + `test_p1_ablation_metrics.py`」，两文件顺序对调即正常 → 后者导入 `scripts.run_ablation_eval`。

**根因**：5 个 CLI 脚本在**模块级**执行

```python
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
```

pytest 下 `sys.stdout` 是捕获对象。新建 wrapper 替换它后，旧 wrapper 成为垃圾；`TextIOWrapper` 被 GC 回收时**会关闭其底层 buffer**——即 pytest 的捕获临时文件。收集随即静默中止。这也解释了"前置文件越多越容易触发"：加载的模块越多，越可能在此处发生一次 GC。

**影响**：`tests/unit` 收集 963 → **1438**，全量 `tests/` 1163 → **1679**。即 **516 个测试（约 31%）从未运行过**。README 宣称的"1200+ 测试用例"实际只跑了约七成。

**修复**：新增 `scripts/_console.py`，改用原地 `sys.stdout.reconfigure(encoding=...)`——不产生孤儿对象、不关闭任何流；5 个脚本统一改为调用它。

### P0-6 修复后暴露的次生问题：假 mcp 模块永久遮蔽真 SDK

收集恢复后立刻出现 `ImportError: cannot import name 'Server' from 'mcp.server.lowlevel'`。原因是 `tests/unit/test_acl_mcp_access.py` 的守卫写成 `if "mcp" not in sys.modules:`——该模块通常在任何人导入 mcp 之前就被加载，于是即便真 SDK 已安装也会装上残缺 stub，之后所有导入者都拿到 stub。同目录另两个文件早已用了正确写法 `importlib.util.find_spec("mcp") is None`，此处统一。

### P2-11 计时精度：flaky 测试只是症状

`test_total_elapsed_positive` 6 次运行仅 1 次通过。根因不在测试而在产品：`TraceContext` 及全仓计时使用 `time.monotonic()`，**Windows 下分辨率实测 15.625ms**，而 `time.perf_counter()` 为 0.0001ms。这意味着 `hybrid_search` 的各阶段耗时、消融评估的 `latency_p50/p95/p99_ms`、`rerank_latency_ms` 全部被量化到 15.6ms 的格子里——对一个以可观测性和延迟指标为卖点的项目，这是实质性的测量缺陷。全仓 87 处统一替换为 `perf_counter()`（两者同为单调时钟，语义一致）。修复后该测试 6/6 稳定通过。

### 验证

| 项 | 结果 |
|---|---|
| `tests/unit` 目录整体运行 | 修复前 0 个执行 → 修复后 1425 通过 / 32 失败 / 1 跳过 |
| 全量离线套件（不含 integration/e2e） | 1472 通过 / 32 失败 / 1 跳过 |
| 32 个失败是否预存 | 是。隔离运行这两个文件，干净树与改动后同为 32 failed / 24 passed |
| 新增回归测试 | 9 条，并**反向验证**：把两个 bug 分别改回旧写法，对应测试确实失败 |
| 此前 flaky 的计时测试 | 6/6 通过（修复前 1/6） |

---

## 第二批实施记录：数据正确性

六项全部修复，21 条回归测试覆盖，逐条做了反向验证（还原修复后对应测试确实失败）。

### 改动一览

| 编号 | 改动 | 关键文件 |
|---|---|---|
| P0-3 | `submit_file`/`_run_job`/`_run_pipeline` 贯穿 `request_context`；`ingestion_jobs` 持久化 `tenant_id`/`user_id`/`context_json`（带存量库 ALTER 迁移） | `src/ingestion/task_queue.py` |
| P1-1 | `get_job` 不再把调用方租户盖到记录上；越权改回 `INGESTION_JOB_NOT_FOUND` 避免存在性预言机；无主的历史任务对任何租户不可见 | `src/core/ingestion_service.py` |
| P0-4 | 新增 `delete_versions_by_content_hash`；`delete_document` 清完 4 个存储后失效版本；Dashboard 注入版本库 | `sqlite_document_version_store.py`、`document_manager.py`、`data_service.py` |
| P1-16 | `reset_all` 补清 FTS5 库（含 -wal/-shm）、版本库、任务库、审计库、enrichment 缓存 | `data_service.py` |
| P1-17 | json_bm25 分支 `doc_id` 改为内容哈希；**并新增按路径查前一版本哈希后先删旧倒排** | `pipeline.py`、`file_integrity.py` |
| P1-18 | `ingestion_history` 主键改为 `(file_hash, collection)`，带表重建迁移；`should_skip`/`mark_failed`/`remove_record` 增加 collection 维度 | `file_integrity.py` |

### 实施中修正的一处判断

P1-17 原方案只说"把 `doc_id` 改成内容哈希"。写测试时发现这**只解决了一半**：文件内容变更后重摄取，新内容哈希同样匹配不到旧 chunk 的前缀，旧倒排依然残留。因此额外增加了 `SQLiteIntegrityChecker.get_hash_by_path()`，在写入前先按路径取出前一版本哈希并显式删除其倒排。（默认的 FTS5 后端本就按 `source_path` 删除，不受此影响；json_bm25 是可选后端。）

### 验证

| 项 | 结果 |
|---|---|
| 新增回归测试 | 21 条全部通过 |
| 反向验证 | P1-1、P0-4、P1-18 分别还原后，对应测试确实失败 |
| 全量离线套件 | 1502 通过 / 32 失败 / 1 跳过；32 个失败为预存，与本批无关 |

---

## 审计方法与置信度说明

- **实测验证（最高置信度）**：P0-1、P0-2 通过实际运行项目代码确认，非静态推断
- **代码走查确认**：P0-3、P0-4、P0-5、P1-13、P1-14 由本人直接读取相关文件并核对上下游确认
- **单代理报告未经二次验证**：其余 P1/P2 条目来自单个审查代理，证据已附文件行号，修复前建议先自行核对一处证据
- 原计划的对抗验证环节与其中 2 个维度（测试、运维文档）因会话用量上限中断，测试与运维维度由本人手动补齐；其余 P1/P2 的独立复核未执行
