# 项目审计报告：Modular RAG MCP Server

- **审计日期**：2026-07-26
- **审计方法**：6 个维度（架构 / 代码质量 / 测试 / 性能可靠性 / 配置依赖文档 / 安全）并行审查，每项发现经独立对抗性验证（尝试驳回）后保留；安全维度由人工只读复核补充。
- **结果规模**：35 项发现全部通过验证（0 项被驳回，若干项严重度经验证后下调）；其中 P1 共 14 项，P2 共 21 项，无 P0。
- **审计基线**：commit `3f51c1f`（main 分支，工作区 clean）。行号随后续提交可能偏移。

---

## 总体结论

项目整体可运行、设计思路清晰，**没有 P0 级问题**：无提交的真实密钥、无 SQL/FTS5 注入、JWT 实现本身稳健、MCP 资源 URI 有路径穿越防护。

P1 问题集中在四个方面：

1. **发布配置错误**——仓库提交了作者个人云端点配置；README 描述的 .env 流程在代码中不存在。
2. **架构反向依赖与装配漂移**——core 层向上依赖接口层；检索栈装配在 5 个入口重复且已漂移。
3. **巨型文件与死代码**——585 行零引用的死类；三个超过项目自身 800 行硬上限的巨型单元。
4. **测试体系默认即红 + ACL 召回塌陷**——默认 `pytest` 必然失败且会触发付费 API 调用；招牌的多租户安全层实质零负向测试；ACL 后过滤使窄权限用户召回塌陷。

---

## P1：本轮应修复（14 项）

### P1-1 提交的 config/settings.yaml 是作者个人配置，指向私有云端点

- **维度**：配置 | **验证**：CONFIRMED
- **证据**：`config/settings.yaml:14,43,56,132` 硬编码 `https://llm-jsx5kseq9wdhdrdb.cn-beijing.maas.aliyuncs.com/...`（个人阿里云 MaaS 工作空间），provider `bailian` / model `qwen3.7-max`；`.gitignore:62-65` 只忽略 `.qa_backup/.bak`，settings.yaml 本身被 git 追踪；`src/core/settings.py:20` 的 `DEFAULT_SETTINGS_PATH` 直指该文件，无回退。
- **问题**：任何 clone 用户设置 `LLM_API_KEY` 后直接启动，自己的 API key 会以 Bearer 头发送到该第三方网关（`src/libs/llm/openai_llm.py:199-207`），并得到难以排查的失败。同时违反了项目自身 example（模板）/settings（本地）的分离约定。未提交真实密钥（api_key 保持 `${LLM_API_KEY:-}`），故为 P1 而非 P0。
- **修复**：`git rm --cached config/settings.yaml`；将 `config/settings.yaml` 加入 `.gitignore`；只保留通用的 `settings.example.yaml`；`src/core/settings.py` 在 settings.yaml 缺失时回退到 example 并打印 WARNING；更新 README/Setup Skill 的首次运行步骤（copy example → settings.yaml）。

### P1-2 README 描述的 .env 工作流是断的：没有任何代码加载 .env

- **维度**：配置 | **验证**：CONFIRMED
- **证据**：`README.md:259,270` 与 `.env.example:1` 均指导用户将 key 写入 `.env`；全仓库 grep `dotenv|load_dotenv` 零匹配；`src/core/settings.py:39-51`（`_expand_env_placeholders`）只读 `os.environ`；`python-dotenv` 未在 pyproject/requirements 中声明；所有入口（main.py、mcp_server/server.py、scripts/）均不加载 .env。
- **问题**：照文档配置的新用户拿到空 api_key 与下游 401，且没有任何提示 .env 被忽略。
- **修复**：方案 A——pyproject 增加 `python-dotenv`，在 `src/core/settings.py` 加载配置前调用 `load_dotenv(REPO_ROOT / ".env")`；方案 B——修改 README「手动配置环境变量」与 `.env.example` 头注释，明确要求 export 到 shell/系统环境变量。二选一即可，推荐 A（对用户更友好）。

### P1-3 core 层反向依赖 api 与 mcp_server 层；问答编排实现在 MCP 工具里

- **维度**：架构 | **验证**：CONFIRMED
- **证据**：`src/core/query_service.py:8` `from src.api.errors import APIError`，`:22-25` 引入 `QueryKnowledgeHubTool`；同样的 APIError 导入见 `ingestion_service.py:11`、`document_service.py:9`、`permission_service.py:7`；`src/api/errors.py:9-11` 模块级导入 fastapi；`src/mcp_server/tools/query_knowledge_hub.py:25-49` 导入 20+ core 模块并持有完整 grounded-answer 流水线（文件 1428 行）。
- **问题**：依赖箭头两处指反。核心业务逻辑（检索+重排+拒答+引用验证+生成）无法脱离两个接口层独立测试/复用；重构 MCP 工具会静默改变 REST 行为。（验证备注：fastapi 在基础依赖中，故不会出现 import 失败；P1 立足于可维护性影响。）
- **修复**：新建 `src/core/errors.py` 定义领域异常（保留错误码），`src/api/errors.py` 只做 HTTP 映射；将 `QueryKnowledgeHubTool` 的编排主体下沉为 `src/core/answer_service.py`；MCP 工具与 `QueryService` 均改为薄适配器。

### P1-4 检索栈装配代码在 5 个入口重复，且 BM25 路径解析已出现三种写法

- **维度**：架构 | **验证**：CONFIRMED
- **证据**：相同 ~30 行装配块见 `query_knowledge_hub.py:286-332`、`dashboard/pages/evaluation_panel.py:271-301`、`scripts/query.py:134-165`、`scripts/evaluate.py:100-134`、`scripts/run_ablation_eval.py:161-188`。路径解析三种写法：resolve_path（MCP 工具 :322）、cwd 相对路径（dashboard :291、query.py:150、evaluate.py:124）、PROJECT_ROOT 拼接（run_ablation_eval.py:176）。`sparse_indexer_factory.py:49` 仅在 index_dir 为 None 时 resolve，显式传入的相对路径原样透传。
- **问题**：从不同工作目录启动 Dashboard/脚本会静默查询一个不同（很可能为空）的 BM25 索引，评估数字不再反映生产检索；未来任何装配变更需复制 5 份。MCP 工具内的注释表明作者已踩过一次该坑。
- **修复**：在 core 建唯一组合根 `build_retrieval_stack(settings, collection) -> (hybrid_search, reranker)`（如 `src/core/query_engine/composition.py`），由其统一负责 resolve_path 的 index_dir 计算；五处全部改为调用它。

### P1-5 DocumentChunker 吞掉所有 chunker 创建错误并静默降级到 legacy splitter

- **维度**：架构 | **验证**：CONFIRMED
- **证据**：`src/ingestion/chunking/document_chunker.py:81-86` 裸 `except Exception` 无日志回退到 `SplitterFactory.create`；`chunker_factory.py:36-40` 对未知 strategy 抛 ValueError；`settings.py:579` 不校验 strategy 取值；`ingestion.splitter` 是必填键（settings.py:576）故 fallback 几乎总能成功；`_split_legacy`（:175-198）只复制文档级 metadata。
- **问题**：`chunking.strategy` 拼写错误（或 SemanticChunker 依赖缺失等任何构造失败）时，摄取"成功"完成，但 chunk 缺失 section_path/heading_path/page_range 增强，配置被静默忽略，检索质量无声退化、零诊断信号。
- **修复**：ChunkerFactory 的 ValueError 直接 re-raise（配置错误快速失败）；将 legacy fallback 限定为显式的测试/兼容场景；任何走 fallback 的路径打 WARNING。

### P1-6 585 行死代码：_LegacyMetadataEnricher 零引用

- **维度**：代码质量 | **验证**：CONFIRMED
- **证据**：`src/ingestion/transform/metadata_enricher.py:24-608` 定义 `_LegacyMetadataEnricher`；全仓库 grep 仅命中定义行本身——无导入、无工厂注册、无测试。现役 `MetadataEnricher` 自 609 行起，方法集与 legacy 几乎相同。文件共 1246 行，超 800 行硬上限。
- **问题**：同一文件两份平行实现，维护者必须先判断哪份是活的；bug 修到错误副本会静默无效。
- **修复**：删除 24-608 行及随之无用的导入（历史保留交给 git）；文件降至 ~660 行。

### P1-7 query_knowledge_hub.py 是 1428 行的单类巨石

- **维度**：代码质量 | **验证**：CONFIRMED
- **证据**：单类 `QueryKnowledgeHubTool`（:138）：`execute()` 约 240 行（338-577）、`_build_answer_response()` 约 247 行（824-1070）、7 个 `_get_*` 组件 getter（1071-1140）、~15 个双语格式化 helper（1169-1283）、协议注册（1324-1428）。同类超标文件：`hybrid_search.py`（~896 行）、`reranker.py`（~872 行）。
- **问题**：一个 MCP 工具文件同时拥有组件缓存、检索执行、完整可信答案链、双语格式化、审计写入和协议注册；改动任意一点（如拒答行为）需通读整个编排流。超项目 800 行上限 78%。
- **修复**：三段拆分——(1) 答案链编排（`_build_answer_response` + `_get_*` getter）移入 `src/core/response/answer_orchestrator.py`（与 P1-3 的下沉方案合并实施）；(2) 格式化 helper 独立成小模块；(3) 工具类只保留：校验输入 → 调搜索 → 调编排器 → 写审计。

### P1-8 IngestionPipeline.run() 是单个 ~713 行的方法

- **维度**：代码质量 | **验证**：CONFIRMED
- **证据**：`src/ingestion/pipeline.py:406` 起的 `run()` 到下一个方法 `_build_acl_metadata`（:1119）共约 713 行；文件共 1172 行。文件内已有拆分范例：`_process_embeddings`（:280-371）。
- **问题**：加载/解析/分块/精炼/图片描述/增强/嵌入/稀疏索引/向量写入/版本/追踪/错误统计全部在一个方法体内；跨数百行共享的局部变量使阶段边界与失败处理无法单测。
- **修复**：按已在日志中体现的阶段拆为私有方法（`_load_document`、`_chunk`、`_enrich`、`_embed_and_index`……），阶段间传显式 dataclass；`run()` 降为 ~50 行驱动器。

### P1-9 Settings.from_dict 是单个 ~570 行的解析方法

- **维度**：代码质量 | **验证**：CONFIRMED
- **证据**：`src/core/settings.py:559` 起的 `from_dict` 到 `validate_settings`（:1131）约 570 行，内联解析 ~40 个配置段；文件共 1189 行。
- **问题**：新增一个配置字段需要在 570 行函数里编辑，无关段落极易被误伤且难以 review；无法按段测试。
- **修复**：每个配置段 dataclass 自带 `from_mapping(data, path)` 类方法并与 dataclass 同处；`from_dict` 降为组合调用。可选：拆成 `settings/` 包使每个文件 <400 行。

### P1-10 DeepSeek/Azure LLM 是 OpenAILLM 的近逐行拷贝，且已产生漂移

- **维度**：代码质量 | **验证**：CONFIRMED
- **证据**：`deepseek_llm.py:96-232` 与 `openai_llm.py:109-257` 的 chat/_call_api/_parse_error_response 除错误类名与默认 URL 外逐行相同；`azure_llm.py:109-249` 第三次重复；60s 超时硬编码三处（openai:220 / deepseek:195 / azure:212）。OpenAILLM 已原生支持 Azure 认证（:81-100）。`bailian_llm.py:29-99`（99 行薄子类）已示范正确写法。漂移实例：DeepSeek 已有 `_optional_str` 空白串处理而 OpenAI 副本没有。Vision 一对同样重复（`openai_vision_llm.py:238+` 与 `azure_vision_llm.py:259+` 的 preprocess_image 相同）。
- **问题**：~150 行相同 HTTP/错误解析逻辑需三处同步修改，且已开始漂移。
- **修复**：DeepSeekLLM 仿照 BailianLLM 改为 OpenAILLM 薄子类（只覆盖默认 URL、env 变量名、错误前缀）；AzureLLM 删除重复方法、复用 OpenAILLM 内置 Azure 模式（或在 llm_factory 里将 'azure' 直接路由到 OpenAILLM）；`azure_vision_llm.py` 同法改为 OpenAIVisionLLM 子类。

### P1-11 默认 pytest 会真实调用付费 API，且对提交的配置必然失败

- **维度**：测试 | **验证**：CONFIRMED
- **证据**：`pyproject.toml:85` addopts 仅 `-v --tb=short`，无 marker 排除；`tests/conftest.py` 无 auto-skip 钩子，`tests/integration/` 无 conftest。`test_dense_encoder_azure.py:40-47` 在模块 fixture 中断言 provider == "azure"（配置为 "openai"，9 个测试全部 error），全文件零 marker；`test_reranker_llm.py:88-89` 断言 provider == "llm"（配置为 "bailian"），同样无 marker；`test_ingestion_pipeline.py:54-96` 无守卫地跑真实流水线。正确范例已存在：`test_metadata_enricher_llm.py:295-330`（integration+llm marker + env var skipif）。
- **问题**：干净机器上 `pytest` 默认收集并运行 live 集成套件——部分必然失败，配好凭据则静默产生 API 费用；因无 marker，`-m "not integration"` 也排除不掉。默认门是红的，会训练所有人忽略失败。
- **修复**：pyproject addopts 增加 `-m "not integration and not llm and not e2e"`，或在 conftest 用 `pytest_collection_modifyitems` 按目录自动打标并在无 `RUN_LIVE_TESTS=1` 时 skip；两个无 marker 文件补标记，将 provider/api_key 断言改为 `pytest.skip(...)`。

### P1-12 JWT 负向路径与 PermissionService（真实租户隔离）零测试；租户不匹配测试断言的是自己的 stub

- **维度**：测试 | **验证**：CONFIRMED
- **证据**：`tests/api/test_api_security.py:84-87` 中 stub `_Documents.get` 自己抛出 `APIError("TENANT_MISMATCH")`，因此 `test_tenant_mismatch_is_shared_by_rest_and_mcp`（:118-131）只证明了错误映射层；`_token` helper 的 `secret=`/`exp=` 参数从未用坏值调用；grep `TOKEN_EXPIRED|INVALID_TOKEN` 在 tests/ 零命中——`src/api/middleware/auth.py:27-64` 的全部拒绝分支（伪造签名 :40、过期 :49-50、错 iss/aud :54-62、缺 sub :63）与 local-dev 头部身份路径（:89-114）无覆盖；grep `PermissionService|ensure_tenant` 在 tests/ 零命中，而它是接线到 `src/api/app.py:52`、`document_service.py:26,32,69` 的生产代码。
- **问题**：接受伪造/过期 token 的回归会全绿通过。对以多租户 ACL/JWT 为招牌特性的项目，这是测试体系最大的缺口。
- **修复**：新增 `tests/unit/test_permission_service.py`（require_context、ensure_tenant 的匹配/不匹配/空租户+jwt→FORBIDDEN/空租户+local-dev→放行、ensure_record）；扩展 test_api_security.py：过期 token、错密钥、错 audience/issuer、缺 sub、jwt 模式下仅携带 X-Tenant-ID 头必须 401。

### P1-13 E2E 摄取测试写入仓库真实数据库且不清理；隔离 fixture 是死代码

- **维度**：测试 | **验证**：CONFIRMED
- **证据**：`tests/e2e/test_data_ingestion.py:28-42` 的 `temp_data_dir` fixture 全文件零引用；`run_ingest_script`（:68-122）以 PROJECT_ROOT 为 cwd 运行 scripts/ingest.py 且从不传 `--config`，默认路径落在仓库 `data/db/*`；`test_creates_vector_store_data`（:359-363）直接断言 `PROJECT_ROOT/data/db/chroma` 存在；创建 e2e_test_simple/complex/skip/force/dir/persistence 等 collection（force=True、真实 LLM/vision 调用）且无任何 teardown。
- **问题**：运行 e2e 测试会污染开发者的生产 ChromaDB/BM25/图片存储，Dashboard 视图、召回评估、list_collections 结果被测试产物污染；重复运行累积状态还会影响其他测试结果。
- **修复**：生成指向 tmp_path 的临时 settings YAML，经由已有的 `config=` 参数传入（顺便启用或删除 temp_data_dir）；或补 teardown 删除 e2e_* collection 及其 file-integrity 记录。

### P1-14 ACL 后过滤使用固定候选预算，窄权限用户召回塌陷；potential_recall_loss 只记录、从不补偿

- **维度**：性能可靠性（兼安全） | **验证**：CONFIRMED
- **证据**：`src/security/acl_filter.py:27-31` 只把 `tenant_id` 下推为原生过滤，用户/角色/部门 ACL 均为后过滤；`hybrid_search.py:302-321` 在取回恰好 dense_top_k/sparse_top_k（各 20，settings.yaml:90-91）条候选后才过滤，结果只写入 trace（:320），grep 确认 `potential_recall_loss` 无任何消费方——无重查、无升级。关键：`dense_retriever.py:189` 的 3x overfetch 不在 hybrid 路径上——`hybrid_search._run_dense_retrieval`（:596-601）直接调 `retrieve()` 绕过了带乘数的 `search()`。工具层重复同样的无补偿后过滤（query_knowledge_hub.py:489-495）。
- **问题**：可见比例 p 的用户平均只有 20p 条候选进入融合重排：p=10% 时约 2 条；p≤5% 时经常返回空结果——而可访问的相关 chunk 就排在 21 名之后。用户视角完全静默失败。
- **修复**：短期——`potential_recall_loss` 为真时以升级 top_k（如 4x，设 `acl_max_overfetch` 上限）重查再融合；或对携带 user/role/department 约束的请求直接套用已有 3x 系数。长期——把 `acl_users/acl_roles` 下推为 Chroma 原生 `$in`/`$contains` metadata 过滤，让候选预算只花在可访问文档上。

---

## P2：可以之后处理（21 项）

### 架构清理（5 项）

**P2-1 两套平行分块子系统。** `src/libs/splitter` 只注册 'recursive' 一个实现（splitter_factory.py:25-29），spec 承诺的 semantic/fixed_length splitter 不存在（DEV_SPEC.md:1774-1775）；真正的系统是 `src/ingestion/chunking`（9 个策略）。双配置键并存：必填的 legacy `ingestion.splitter`（settings.py:576）+ `ingestion.chunking.strategy`。SplitterFactory 唯一生产消费方是 P1-5 的 fallback。
修复：RecursiveSplitter 收编为 chunking 内部 helper；废弃 SplitterFactory 与必填 legacy 键；文档明确 chunker_factory 为唯一扩展点。

**P2-2 DEV_SPEC 架构章节 5.1-5.3 严重过时。** 目录树（DEV_SPEC.md:1657-1892）缺 src/api（23 个文件）、src/security（5 个）、src/libs/parser（8 个）、全部 5 个 core service；chunking 记为单文件（实际 20 个）；5.3.5 写 "Qdrant / Pinecone / Milvus" 与 3.6.4 及代码（qdrant/opensearch/pgvector）矛盾；接口描述 add/query/delete 与实际 upsert/query 不符（base_vector_store.py:29,67）。**auto-coder skill 以 spec 章节驱动生成代码，过时内容会主动误导后续自动开发。**
修复：按当前目录树重生成 5.1-5.3；对齐 VectorStore 行与接口描述；删除不存在的 splitter 条目。

**P2-3 八个工厂五种注册惯用法；Loader/Chunker 无法注册扩展。** 包 `__init__` 注册（llm 文本、vector_store）、模块加载自注册（llm vision、embedding、splitter）、create() 内 lazy 注册（reranker）、无注册 API 的硬编码 dict（chunker_factory.py:22-32、loader_factory.py:37-47）。另外 `vector_store/__init__.py` 的 `__all__` 含 ChromaStore 但导入是 try/except 可选的——chromadb 缺失时 `from src.libs.vector_store import ChromaStore` 报错。DEV_SPEC.md:552 "实现 Base 接口并在 config 指定即可" 对 Loader/Chunker 不成立。
修复：统一为包 `__init__` 注册；给 loader/chunker factory 增加 register API；`__all__` 按可选导入条件构建。

**P2-4 Qdrant/OpenSearch/PgVector 桩在昂贵流水线跑完后才失败。** 桩的 `__init__` 只校验 url，upsert/query 才抛 NotImplementedError（qdrant_store.py:11-22 等）；配 provider=qdrant 能通过设置校验与工厂创建，整条摄取（含付费 LLM 增强与 embedding 调用）跑完后在首次写入时崩溃，且可能留下部分写入的旁路状态。与工厂自己声明的 Fail-Fast 原则（vector_store_factory.py:28）矛盾。
修复：在桩 `__init__`（或工厂的 RESERVED_PROVIDERS 集合）直接抛错并提示改用 Chroma local 模式。

**P2-5 core.trace 与 observability 双向耦合。** `core/trace/trace_collector.py:18-20`、`trace_context.py:14` 模块级导入 observability 的 logger/redaction/retention；反向 `observability/logger.py:21`、`audit.py:10` 导入 core.settings。今天不崩仅因 settings.py:836 的一处 lazy import——脆弱不变量而非设计边界；spec 自身对 tracing 归属层也前后不一（1702-1705 vs 1967-1969）。
修复：二选一——core/trace 整体移入 observability/trace，或将 redaction/logger/retention 抽为叶子模块（如 src/libs/telemetry）供两层引用。

### 代码质量（2 项）

**P2-6 AzureEmbedding 拷贝了 OpenAIEmbedding 但漏掉后来加的分批修复（潜在漂移）。** azure_embedding.py:156-169 单请求发送全部 texts；openai_embedding.py 已有 `_resolve_max_batch_size`（:114-134）与分批循环（:192-224）。验证发现上游缓解：DenseEncoder（dense_encoder.py:130-143）按 `ingestion.batch_size`（发货值 20）预分批，远低于 Azure 2048 上限，故现实配置下不会失败——但把 batch_size 调大时 'openai' 受保护而 'azure' 不受（AzureEmbedding 也缺 DenseEncoder 尊重的 max_batch_size 属性）。
修复：AzureEmbedding 改为 OpenAIEmbedding 薄子类（其已内置 Azure 认证与分批），仿 BailianLLM 模式。

**P2-7 两个 MCP 工具绕过抽象层自建裸 Chroma 客户端。** `list_collections.py:151-189` 与 `get_document_summary.py:195-235` 各自复制 `chromadb.PersistentClient` 初始化（含风险标志 `allow_reset=True`）并自动建目录，绕过 VectorStoreFactory/ChromaStore（chroma_store.py:111-124 已拥有该初始化）。配置的后端被静默忽略；三处客户端选项会漂移。
修复：抽共享访问器（如 `create_chroma_client(persist_directory)`），或给 BaseVectorStore 增加 list_collections/get_by_document 能力让工具只依赖抽象。

### 测试补强（3 项）

**P2-8 E2E 召回回归门是恒真式。** `tests/e2e/test_recall.py:34-35` 两个阈值均为 0.0；:137-140、:188-190 把搜索异常折算为 0.0 分；断言 `avg >= 0.0` 永真——检索栈全坏也通过。另 `HybridSearch(settings)` 只传 settings 使四个组件为 None，search() 抛 RuntimeError 又被 except 吞掉（验证更正：参数绑定本身合法，缺的是组件装配）。
修复：经真实组合根构建引擎（配合 P1-4）；golden 数据就绪后阈值提到有意义水平（如 0.5）或先 xfail；搜索自身异常应计为失败而非 0 分。

**P2-9 ACL 继承测试是恒真式。** `tests/unit/test_security_acl.py:78-94` 自己执行"继承"（document.metadata.update(acl) + {**acl}），断言两边都是 acl[key]，恒真。真实传播点 `pipeline.py:733-737,796-800` 的 `chunk.metadata.update(acl_metadata)` 零测试——删掉它整套测试仍绿，而租户隔离在检索侧即告失效。
修复：让 Document 走真实的管道阶段，断言产出 chunk 上带 tenant_id/document_id/visibility。

**P2-10 核心 service 层零测试。** grep 全 tests/ 对 QueryService/DocumentService/CollectionService/IngestionService 零命中；唯一触及 src/api 的测试（test_api_security.py:93-98）全部以 stub 替换 services。payload 校验（如 INVALID_QUERY 空查询检查，query_service.py:34-36）、use_rerank 透传、租户作用域读取的回归都会静默发布。
修复：新增 `tests/unit/test_core_services.py`，注入 fake tool/store，配合 P1-12 的 PermissionService 测试。

### 性能与可靠性（6 项）

**P2-11 MCP 查询热路径每次请求全量重建检索组件。** `query_knowledge_hub.py:478` 每次 execute 调 `_ensure_initialized`，方法体（261-336）无早退守卫，无条件重建 ChromaStore（PersistentClient + get_or_create_collection + count() 往返，全程持模块级 _CHROMA_LOCK）+ 全部检索器——与其自身 docstring（264-274 "Cached until collection changes"）直接矛盾，:279-281 注释承认 "Always rebuild"。并发查询在锁上串行化。
修复：恢复 docstring 描述的设计——按 `_current_collection`（:334 已跟踪）守卫重建；跨进程新鲜度依赖 Chroma 快照读；需要显式刷新就用廉价的过期检查（count 或版本文件）。

**P2-12 查询缓存在文档更新/删除后不失效。** `clear_query_cache`（query_knowledge_hub.py:214-217）零调用方；`_build_cache_key`（219-252）不含任何随语料变化的成分；默认 TTL 300s（settings.yaml:249-252）。已删除文档的内容（含脱敏预览）最长继续可见 5 分钟；摄取在别的进程运行，进程内钩子也无从触发。合规删除场景需注意。
修复：摄取存储阶段结束时递增 per-collection 版本（写 `data/db/{collection}.version` 或复用稀疏索引 mtime），并纳入缓存键；或按部署需求下调 TTL 并文档化时滞窗口。

**P2-13 embedding 缓存 SQLite 无 WAL/busy_timeout/重试、逐 chunk 单 SELECT、永不清理。** `embedding_cache.py:174-175` 裸 sqlite3.connect（对照同库 sqlite_fts5_indexer.py:293-301 的正确写法）；get_many 逐 chunk 一条 SELECT（:53-80）;全文件无 DELETE——被删文档与弃用 model/dimension 组合的向量永久累积（1536 维 ~30KB+/行）。dashboard+CLI 并发时 set_many 可能 'database is locked' 中断摄取（pipeline.py:296-321 无 try/except）。
修复：`_connect` 套用 FTS5 同款 pragma 与 retry-on-locked；get_many 改单条 `WHERE content_hash IN (...)`；增加按 updated_at 的 prune 方法。

**P2-14 json_bm25 后端：每查询全量加载索引、每文档 O(N²) 重建。** `sparse_retriever.py:274-292` 每次 search 从磁盘重读整个 JSON 索引；`bm25_indexer.py:311-362` 的 add_documents 将全部既有 postings 还原后对旧+新整体 build；:536-542 以 indent=2 全量重写。发货配置是 sqlite_fts5（settings.yaml:94）所以默认路径安全，但 **settings.py:227 与 :1001 的代码默认值仍是 json_bm25**——YAML 省略该键的部署会踩中。
修复：代码默认值改为 "sqlite_fts5"（一行）；若保留 json_bm25：按 mtime/size 缓存加载、去掉 indent=2、README 写明语料规模上限。

**P2-15 json_bm25 写入只有进程内锁，跨进程并发摄取静默丢文档。** `storage_locks.py:9-27` 纯 threading 原语；bm25 JSON 的 add_documents 是无跨进程保护的 read-modify-write（load→merge→build→save），dashboard 摄取与 CLI 摄取重叠时后写者胜、前者的 postings 无声消失；grep msvcrt/fcntl/portalocker/filelock 零命中。sqlite_fts5 后端已是跨进程安全的（BEGIN IMMEDIATE + WAL + busy_timeout + 有界重试，sqlite_fts5_indexer.py:293-323），是既成范例。仅在显式选择 json_bm25 且真正并发时触发，故 P2。
修复：在 bm25_indexer 内对 `{collection}_bm25.json.lock` 加文件锁（msvcrt.locking/fcntl/portalocker）；或宣布 json_bm25 不支持多进程、写入全部走 SQLiteFTS5Indexer。

**P2-16 裸 HTTP LLM/rerank 调用无重试。** src/libs 全域 grep retry/backoff 零命中；8 个裸调用点全部单次尝试（openai_llm.py:219-237 等），摄取侧 5 并发 worker 驱动（chunk_refiner.py:19）易触发 429，每次 429 被当作 per-chunk fallback 吞掉（chunk_refiner.py:394-396 返回 None）——chunk 静默以未精炼/未增强状态发货。验证发现的既有缓解：Reranker 层已有可配置重试（reranker.py:706-727，发货配置关闭，settings.yaml:142-145）且失败降级为不重排；答案生成失败返回 grounded fallback（retryable=True）；整任务级摄取失败走可重试任务队列。剩余实际影响是限流下的静默质量退化。
修复：先把 `rerank.retry` 配置打开；再抽共享 `src/libs/http_retry.py`（有界指数退避+jitter，尊重 Retry-After，仅对 429/5xx/超时重试），包进各 client 的 `_call_api`。

### 配置、依赖与文档（5 项）

**P2-17 requirements.txt 与 pyproject 已漂移。** requirements.txt:20-22 的 httpx/requests/sentence-transformers 不在 pyproject [project.dependencies]（当前 httpx/requests 经 openai/streamlit 传递可得，cross_encoder 有带安装指引的 ImportError 且默认 rerank 是 bailian，故无现行用户面故障——但传递依赖变更会静默破坏）。
修复：pyproject 作为唯一事实源——补 httpx/requests；sentence-transformers 入新的 `rerank` extra（拖 torch，太重不宜进核心）；requirements.txt 缩为 `-e .[dev]`。

**P2-18 运行产物被 git 追踪。** eval/results/ 下 4 个 2026-07-05 时间戳结果文件（个人本地一次运行，非项目 fixture）被提交；每次跑评估脚本都会弄脏工作区并诱导误提交。DEV_SPEC.pdf 是 DEV_SPEC.md 的二进制副本，膨胀仓库且必然过时。
修复：`.gitignore` 加 `eval/results/`（配 .gitkeep），`git rm --cached` 四个文件；`git rm` DEV_SPEC.pdf，需要 PDF 时在 release 产物中生成。

**P2-19 README FAQ #4 与自身及代码矛盾。** README.md:729-733 声称"目前默认实现了 PDF Loader"并引导用户让 AI 新增 Word/Markdown/HTML loader——而 README.md:302-313 已文档化多格式摄取，markdown/html/docx/text/code loader 全部存在。照 FAQ 操作会产出重复 loader 与冲突注册。
修复：重写 FAQ #4——指出既有 loader 与 `ingestion.supported_extensions` 配置，将 FAQ 定位改为真正不支持的格式（.doc/.pptx/.xlsx）。

**P2-20 配置引用的词典文件不存在且静默跳过；路径按 cwd 解析。** settings.yaml:112-113 与 example:79-80 指向 config/domain_terms.txt、config/stopwords.txt——config/ 下无任何 .txt；tokenizer.py:27-30 的 exists() 守卫静默跳过且相对路径按进程 cwd 解析（MCP client 以其他 cwd 拉起 server 时即使建了文件也读不到）。缓解：README 点名的术语（gpt-4 等）由内置 preserve_patterns 正则保护（tokenizer.py:17），只有文件式用户词典与停用词是死的；sparse_encoder.py:69 默认还以空配置构造 tokenizer，配置根本传不到该消费方。
修复：随仓库发布模板文件；tokenizer 路径经 settings.resolve_path() 解析；配置路径缺失打 WARNING；把配置接通到 sparse_encoder。

**P2-21 wheel 安装的顶层包名叫 'src'。** pyproject.toml:101-102 `packages = ["src"]` + 入口 `src.mcp_server.server:main`，src/__init__.py 存在——安装即向 site-packages 投放最通用的包名，与任何同样打包的项目冲突、与 sys.path 上的本地 src/ 相互遮蔽。
修复：hatch 的 sources 重写（`"src" = "modular_rag_mcp_server"`）或迁移为标准 src-layout；同步更新入口点与全部 `from src.` 导入。

---

## 安全补查（人工只读复核）

自动化安全维度代理被平台护栏误拦，以下由人工用只读工具复核：

| 检查面 | 结论 |
|---|---|
| JWT（src/api/middleware/auth.py） | **稳健**：算法白名单仅 HS256（挡 alg 混淆/none 攻击，:37,:70）、`hmac.compare_digest` 常量时间比较（:40）、空密钥 fail-closed（:29）、exp 强制且带 leeway（:45-52）、iss/aud 配置即校验、sub 必需、local-dev 模式被 production 环境显式拒绝（:90-91） |
| SQL/FTS5 注入（sqlite_fts5_indexer.py） | **无注入**：全部参数化占位符；MATCH 词项经 `_quote_term` 双引号转义（:445-450）后仍作为绑定参数传入（:212） |
| 路径穿越（mcp_server/resources/resource_uri.py） | **有防护**：显式拒绝 `%2f`/`%5c` 编码段（:78-80），URI 结构严格校验 |
| 提交的密钥 | **无**：settings.yaml 的 api_key 均为 `${VAR:-}` 占位符（但见 P1-1 的个人端点问题） |

**遗留的安全相关事项**（已列入上文）：P1-1（key 会发往第三方端点）、P1-12（安全层零负向测试）、P1-14（ACL 后过滤，兼召回问题）、P2-12（已删内容缓存暴露 ≤300s）。次要观察：local-dev 模式的头部身份默认授予 admin 角色（auth.py:104）——已被 production 环境守卫，可接受，但建议默认角色收敛为非 admin。

---

## 建议修复顺序

1. **第一批（一个 commit 可完成，收益最大）**：P1-1 + P1-2（配置发布）、P2-18（仓库卫生，顺手）。
2. **第二批（让 CI 变绿可信）**：P1-11（测试默认门）、P1-13（E2E 隔离）、P1-12（安全层负向测试）。
3. **第三批（检索正确性）**：P1-14（ACL 召回补偿）、P1-4（组合根统一，顺带修 BM25 路径漂移）、P1-5（fallback 快速失败）。
4. **第四批（结构性重构，需回归测试保护）**:P1-3 + P1-7（编排下沉与拆分合并实施）、P1-8、P1-9、P1-6（先删死代码，零风险）、P1-10。
5. P2 各项按接触到对应模块时顺手处理。

## 审计限制

- 基于静态阅读，未实际运行测试套件与服务（会话内 Bash 受平台分类器故障限制）。
- 行号对应审计时的工作区状态（commit `3f51c1f`），后续提交可能偏移。
- 安全维度为人工抽查核心面，覆盖深度低于其他自动化维度。
