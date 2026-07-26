# 多模态 RAG 升级执行计划（Multimodal Upgrade Plan）

> **文档用途**：本文档是交给 AI 编码代理（Codex）的自包含执行计划。执行者只需本文档 + 仓库代码即可开工，无需其他会话上下文。
> **生成日期**:2026-07-27。基线 commit:`cc02b11`（分支 `fix/audit-p1`）。
> **总目标**:把本项目从「单机纯文本 RAG + 图片 caption 旁路」升级为「**开源自托管多模态 RAG MCP Server**:文本 / 图像 / 视频统一索引 + 跨模态检索」。该生态位（开源 + 自托管 + MCP 形态 + 多模态）目前无成型竞品。

---

## 0. 必读：执行规范（所有 Phase 通用）

1. **语言与环境**:Windows 10 本机，Python 项目（`pyproject.toml`），无 Docker。Shell 为 PowerShell/Git Bash，路径注意反斜杠兼容。
2. **测试必须默认离线**:`pyproject.toml` 的 `addopts` 已含 `-m "not llm"`。任何会调用付费 API（DashScope/DeepSeek/OpenAI）的新测试**必须**加 `pytestmark = pytest.mark.llm`。裸跑 `pytest` 打真实 API = 严重违规。
3. **CI 必须保持绿色**:`.github/workflows/` 已有门禁（测试 + 关键 lint 规则）。每次提交前本地跑：
   ```bash
   python -m pytest -q
   ruff check src/ --select F821,F811,F401
   ```
4. **提交规范**:Conventional Commits，英文，小步提交，每个功能点独立 commit。不要把无关改动混进一个 commit。**禁止提交任何密钥**；凭据一律走环境变量（本机已有 `DASHSCOPE_API_KEY`、`DEEPSEEK_API_KEY` 系统环境变量）。
5. **代码风格**（仓库既有约定）：
   - 单文件 200–400 行，超 400 行必须拆模块（现有 `query_knowledge_hub.py` 1428 行是反面教材，不要模仿）。
   - 所有新组件走 **Factory + Registry** 模式，对齐 `src/libs/*/**_factory.py` 的既有写法。
   - 全部函数带 type hints；模块级 `logger = logging.getLogger(__name__)`；禁止 `print`。
   - 配置全部进 `config/settings.example.yaml` + `src/core/settings.py` 的 frozen dataclass，支持 `${ENV:-default}` 展开。新增重型功能默认 `enabled: false`，但必须在 example yaml 里写清楚如何开启。
6. **不要动的东西**:`src/core/response/` 可信答案链（claim 抽取→引用校验→拒答→置信度）、`src/security/` ACL/多租户、`src/core/trace/` 追踪——这些是要复用的资产，多模态数据必须**接入**它们而不是绕过。
7. **每个 Phase 完成的定义**:代码 + 单测（离线）+ `settings.example.yaml` 更新 + 一段 README 增量 + 验收命令全部通过。做不完的子项在 `plan/task_plan.md` 里标 `[~]` 并写明卡点。

---

## 1. 现状快照（2026-07-27，执行者需要知道的事实）

### 1.1 已经修好的地基（第 0 步，勿重做）

| 项 | 状态 | Commit |
|---|---|---|
| 评估闭环：`expected_sources` 源级 ground truth 接入 IR 指标 | ✅ | `cc02b11` |
| Golden set 填真值（12 条中英混合问题，锚定仓库自身文档） | ✅ | 同上 |
| GitHub Actions CI（测试门禁 + lint 门禁） | ✅ | `c166be6` |
| 进程被杀后任务卡 `running` → 标记失败 | ✅ | `6f6f3d7` |
| Dashboard 共享密钥鉴权 | ✅ | `49648ae` |
| P0-5 任意文件读取 → `file_path` 限制在 upload 目录 | ✅ | `01bc1d5` |
| 裸 `pytest` 离线化（`-m "not llm"`） | ✅ | `a0bb75f` |
| 租户上下文透传 + delete/re-ingest 修复 | ✅ | `a8284c0` |

### 1.2 现有多模态相关资产（升级时直接复用）

- **Vision LLM 封装**:`src/libs/llm/azure_vision_llm.py`、`openai_vision_llm.py`、`base_vision_llm.py`（含 `ImageInput`）。
- **图片管线**:`src/ingestion/transform/image_captioner.py`（328 行）——PDF 图片抽取 → Vision LLM 生成 caption → 拼进 chunk 文本。`src/ingestion/storage/image_storage.py`（469 行）——图片落盘 + `image_index.db`（`image_id → path`）。
- **答案回传图片**:`src/core/response/multimodal_assembler.py`（426 行）——读图 → base64 → MCP `ImageContent`，已接线在 `response_builder.py`。
- **融合与重排**:`src/core/query_engine/fusion.py`（RRF，k=60，含加权变体 `fuse_with_weights`）。`src/libs/reranker/reranker_factory.py` 中 **`qwen_vl`/`qwen3_vl` 枚举已存在**（bailian_reranker.py，DashScope 通道）——钩子是现成的。
- **评估**:`src/observability/evaluation/multimodal_metrics.py`（`modality_recall@k` / `image_hit@k` / `table_hit@k`，目前是元数据代理指标）；`scripts/run_ablation_eval.py`（638 行，dense/BM25/hybrid/hybrid+rerank 消融）；`scripts/run_mmdocrag_eval.py`（556 行）。
- **中文链路**:jieba `DomainTokenizer` 贯通索引与查询两侧（`src/core/query_engine/tokenizer.py`）。

### 1.3 核心缺口（本计划要补的）

1. **没有视觉嵌入空间**：全库所有向量都是文本向量。图片可检索性 = caption 那句话的质量。全仓 grep `CLIP|colpali|siglip|image_embedding` 零命中。
2. **不能以图搜**:`query_knowledge_hub` 的 `query` 参数只接受字符串（`src/mcp_server/tools/query_knowledge_hub.py:74-77`）。
3. **视频、音频为零**:loader 只认 `.pdf .md .txt .html .htm .docx .py .js .java`（`src/libs/loader/loader_factory.py:17-47`）。
4. **向量后端只有 Chroma**:`qdrant_store.py` / `opensearch_store.py` / `pgvector_store.py` 均为 22 行 `NotImplementedError` stub。
5. **多模态指标是代理指标**:`image_hit@k` 只检查 chunk 是否带 `has_image` 标签，不度量视觉证据是否真被检回。

### 1.4 架构选型结论（调研已定，执行者不需要重新调研）

2026 年多模态 RAG 三条主流路线：
- ① **caption-and-index**（图转文再索引）——本项目现状，业界最低配；
- ② **统一视觉嵌入**（joint embedding，图文同空间）——Phase 1 目标；
- ③ **页面截图 + late-interaction**（ColPali/ColQwen 系，免 OCR 多向量检索）——Phase 2 目标。

嵌入模型选型（按 2026 基准）：**开源 Qwen 系 VL 嵌入（GME/Qwen3-VL-2B）跨模态检索反超闭源 API，可自托管、中文友好**；DashScope 云端提供 `multimodal-embedding` 系列（本机已有 API key）。备选：BGE-VL、jina-clip-v2。

对标基准：视觉文档检索 **ViDoRe**（nDCG@5）、通用跨模态 **M-BEIR**（Recall@5/10）、真 **MMDocRAG**。

---

## 2. Phase 1：图像联合嵌入 + 双路检索（核心增量，最高优先级）

**目标**：新增一条视觉向量索引，与现有文本索引并行成双路检索，跨模态 RRF 融合；MCP 支持以图搜。做完后"文搜图 / 图搜文"真正基于共享嵌入空间而非 caption。

### 2.1 新增视觉嵌入抽象层

**位置**:`src/libs/embedding/multimodal/`（新目录，对齐现有 factory 模式）

```
src/libs/embedding/multimodal/
├── __init__.py                 # Factory + Registry + __all__
├── base_vision_embedding.py    # 抽象基类
├── dashscope_vision_embedding.py   # DashScope multimodal-embedding（云端，优先实现）
└── local_vision_embedding.py       # sentence-transformers 加载 jina-clip-v2 / BGE-VL（本地，可选实现）
```

**接口契约**（`base_vision_embedding.py`）：

```python
@dataclass(frozen=True)
class VisionEmbeddingResult:
    vector: list[float]
    model: str
    dimensions: int

class BaseVisionEmbedding(ABC):
    @abstractmethod
    def embed_image(self, image_path: str) -> VisionEmbeddingResult: ...
    @abstractmethod
    def embed_text(self, text: str) -> VisionEmbeddingResult: ...   # 同一空间的文本侧编码，供"文搜图"
    @abstractmethod
    def embed_images_batch(self, image_paths: list[str]) -> list[VisionEmbeddingResult]: ...
```

要点：
- `embed_text` 必须用**同一个联合模型**的文本塔，不能复用现有 `text-embedding-3-small`（不同空间不可比）。
- DashScope 实现走 `dashscope` SDK 或 HTTP，key 从 `DASHSCOPE_API_KEY` 读取；带重试与超时，对齐 `src/libs/embedding/openai_embedding.py` 的错误处理风格。
- 本地实现 lazy-import（模型不装则 `available()` 返回 False），参考 `src/libs/parser/ocr_parser.py:26-27` 的守卫写法。
- 配置段（`settings.example.yaml` 新增）：

```yaml
vision_embedding:
  enabled: false            # 默认关，开启示例见注释
  provider: "dashscope"     # dashscope | local | none
  model: "multimodal-embedding-v1"
  dimensions: 1024          # 以实际模型为准
  batch_size: 8
  timeout_seconds: 30
```

- `src/core/settings.py` 加对应 frozen dataclass 字段；写 settings 解析单测。

### 2.2 摄取侧：图片向量入库

**改动点**:`src/ingestion/pipeline.py` 图片处理阶段（`image_captioner` 之后新增一步，不要塞进现有 750 行的 `run()`，抽独立模块）：

**新文件**:`src/ingestion/transform/image_embedder.py`（≤300 行）
- 输入：`image_storage` 已落盘的图片（复用 `image_index.db` 的 `image_id → path`）。
- 输出：写入**独立的视觉向量集合**，命名约定 `{collection}__vision`（与文本集合并列，不混存——维度不同）。
- 每条向量的 metadata 必须包含：`image_id`、`source_path`、`page_number`（如有）、`chunk_id`（关联的文本 chunk）、`tenant_id`、`caption`（复用已有 caption，供展示）。**`tenant_id` 必须写入，否则 ACL 断裂。**
- 失败策略：单图嵌入失败记 warning 并跳过，不能让整个 ingestion job 失败；计数进 trace（`record_stage`）。
- `vision_embedding.enabled: false` 时该步骤完全跳过，零开销。

### 2.3 查询侧：双路检索 + 跨模态融合

**新文件**:`src/core/query_engine/vision_retriever.py`（≤300 行）
- `retrieve(query_text: str, top_k: int) -> list[RetrievalResult]`：用 `embed_text` 编码查询 → 查 `{collection}__vision` 集合 → 返回带 `modality: "image"` 标记的结果。
- `retrieve_by_image(image_path: str, top_k: int) -> list[RetrievalResult]`：以图搜图/搜文。
- 结果结构对齐现有 `dense_retriever.py` 的返回契约（含 `source_path`、score、metadata），确保能直接进 `fusion.py`。

**改动**:`src/core/query_engine/hybrid_search.py`
- 现有链路：dense + sparse → RRF → rerank。新链路：dense + sparse + **vision** 三路 → RRF（`fusion.py` 的 `fuse_with_weights`，vision 路权重可配，默认 0.5）→ rerank。
- vision 路结果在最终 contexts 中带 `modality` 字段；`multimodal_assembler.py` 据此回传 `ImageContent`（这条已有，验证接通即可）。
- ACL：vision 集合的结果同样过 `src/security/acl_filter.py`，metadata 里有 `tenant_id` 即可复用。

### 2.4 MCP 入口：以图搜

**方案**：新增独立 MCP 工具，**不要**继续往 1428 行的 `query_knowledge_hub.py` 里塞。

**新文件**:`src/mcp_server/tools/search_by_image.py`（≤300 行）
- 参数 schema:`image`（base64 字符串或服务端已受限 upload 目录内的路径——路径校验必须复用 `01bc1d5` 引入的 upload 目录白名单函数，不得重新实现）、`top_k`、`collection`、`mode`。
- 注册进 `src/mcp_server/protocol_handler.py:214-231` 的工具表。
- 返回：跨模态检索结果（文本 chunk + 图片），复用现有 response builder。

### 2.5 评估：让多模态指标算真数

- `tests/fixtures/golden_test_set.json` 新增 6–10 条**图片锚定**的查询（例如针对仓库文档中确实存在的架构图/表格截图），`expected_sources` 指向对应图片的 `source_path`。
- `multimodal_metrics.py` 增加真实判据模式：命中 = 检回结果的 `image_id`/`source_path` 与 ground truth 匹配（替代 `has_image` 标签代理）。保留旧代理模式向后兼容。
- `scripts/run_ablation_eval.py` 增加一档消融：`caption-only`（现状） vs `caption+vision`（双路）。**这组对比数字是本 Phase 的核心交付物。**

### 2.6 Phase 1 验收标准

```bash
# 1. 全部离线测试绿
python -m pytest -q
# 2. 新模块单测存在且通过（mock 嵌入 API，禁真实调用）
python -m pytest tests/unit/test_vision_embedding*.py tests/unit/test_vision_retriever*.py -q
# 3. 带凭据的端到端冒烟（人工/llm 标记，不进 CI）
python -m pytest -m llm tests/integration/test_vision_e2e.py -q
# 4. 消融出数：caption-only vs dual-path 的 recall@5 / nDCG@5 对比表
python scripts/run_ablation_eval.py --modes caption_only,dual_path
```

硬性验收：(a) `vision_embedding.enabled: false` 时行为与升级前完全一致（回归零破坏）；(b) 开启后 MCP `search_by_image` 能完成一次真实的以图搜文；(c) 消融表格产出且 dual-path 的 image 相关查询 recall 高于 caption-only。

---

## 3. Phase 2：ColPali 页面级 late-interaction + 真基准

**目标**：对 PDF 增加页面截图多向量索引（免 OCR 路线），接入真实公开基准，产出三档消融数字（caption-only / joint-embedding / ColPali）。

### 3.1 页面渲染与多向量索引

- **页面截图**：复用已有 PyMuPDF（`fitz`，已在 `pdf_loader.py` 依赖里）渲染每页 PNG（150 DPI 起步），落盘到 `data/db/page_images/{doc_hash}/{page:04d}.png`。
- **模型**:`colpali-engine` 加载 `ColQwen2.5`（或 `vidore/colpali-v1.3`）。**注意**：本机无 GPU 保证，实现必须支持 CPU 推理（慢但可跑通小语料）+ 可配置 `device`。lazy-import + `available()` 守卫。
- **多向量存储**：Chroma **不支持** multi-vector/MaxSim。方案：
  - 新文件 `src/libs/vector_store/lancedb_store.py`——把三个空 stub 之一还成真的（LanceDB 单机友好、原始媒体与向量同存、支持自定义打分）。页面多向量存 LanceDB 表：`(doc_id, page, patch_idx, vector)`。
  - 打分用 Python 实现 MaxSim（`numpy einsum`），先精确后优化；语料在千页量级内可接受。
  - 存储量预警：ColPali 每页约 1030 个 128 维向量 ≈ 0.5MB/页。在 `settings.example.yaml` 注释里写明。
- 配置段 `page_retrieval:`（`enabled: false` 默认，`provider: colpali`，`device: cpu`）。

### 3.2 查询侧

- **新文件**:`src/core/query_engine/page_retriever.py`——查询文本 → ColPali 文本塔多向量 → MaxSim 对页面打分 → 返回 `(source_path, page, score)`，`modality: "page"`。
- 融合：page 路作为第四路进 RRF，或作为独立 `mode="page"` 检索模式（推荐后者先做，融合调优放后）。
- MCP:`query_knowledge_hub` 加 `mode: "page"` 枚举值（这是小改，可以进现有 schema），返回页面截图 `ImageContent` + 页码定位。

### 3.3 真基准接入

- `scripts/run_vidore_eval.py`（新）：跑 ViDoRe v1 的 1–2 个子集（如 `docvqa`、`tabfquad`），产出 nDCG@5。数据集从 HuggingFace `vidore/*` 下载，缓存到 `data/benchmarks/`（gitignore）。
- `scripts/run_mmdocrag_eval.py` 改为可选加载**真 MMDocRAG 数据集**（当前喂的是自造数据）；保留自造小集作为离线冒烟。
- **核心交付物**：三档消融表（caption-only / dual-path / ColPali page）× 两个指标（recall@5、nDCG@5）× 中英两组查询。

### 3.4 Phase 2 验收标准

- LanceDB store 通过 `base_vector_store.py` 契约测试（新增契约测试文件，同时跑 Chroma 与 LanceDB，一套断言两个后端——顺手把"可插拔向量后端是假的"这条短板还掉）。
- `page_retrieval.enabled: false` 时零回归。
- ViDoRe 子集跑通并产出 nDCG@5 数字（哪怕 CPU 慢，小子集可完成）。
- 三档消融表写入 `docs/MULTIMODAL_EVAL.md`（新文档）。

---

## 4. Phase 3：视频链路

**目标**：视频文件可摄取，帧向量 + ASR 转写双通道入索引，MCP 返回带时间戳的片段定位。做完后「文本/图像/视频统一索引 + 跨模态检索」叙事完整成立。

### 4.1 摄取

- **Loader**:`src/libs/loader/video_loader.py`（新），注册 `.mp4 .mkv .mov .webm` 进 `loader_factory.py`。
- **关键帧**:`ffmpeg`（用户系统需安装，`shutil.which("ffmpeg")` 守卫）按镜头切分抽帧——用 `pyscenedetect` 做 shot detection，每 shot 取 1 帧；无场景变化时按固定间隔（默认 10s）兜底。帧落盘复用 `image_storage.py`。
- **ASR**:`faster-whisper`（CPU int8 可跑），产出带时间戳的转写段落。lazy-import + 守卫。
- **入索引**：
  - 帧图片 → Phase 1 的 `image_embedder` → `{collection}__vision`（metadata 加 `video_source`、`timestamp_ms`、`shot_id`）；
  - 转写文本 → 按时间窗聚合成 chunk（复用现有 chunking，metadata 带 `start_ms`/`end_ms`）→ 正常文本双索引（dense + sparse）。
- 配置段 `video_ingestion:`（`enabled: false` 默认；`frame_interval_seconds`、`asr_model: "small"`、`max_duration_minutes` 上限保护）。

### 4.2 查询与回传

- 检索无需新链路：帧走 vision 路，转写走文本路，天然被 Phase 1 的三路融合覆盖。
- **时间戳聚合**：新文件 `src/core/response/video_segment_assembler.py`——同一视频命中的帧与转写按时间邻近合并成片段 `(video, start_ms, end_ms, evidence)`，MCP 返回片段定位 + 代表帧 `ImageContent`。
- Golden set 加 3–5 条视频锚定查询（准备 1–2 个短测试视频进 `tests/fixtures/media/`，注意体积 <10MB，或用脚本生成合成视频）。

### 4.3 Phase 3 验收标准

- `ffmpeg`/`faster-whisper` 缺失时 loader 报清晰错误且不影响其他格式摄取。
- 端到端：ingest 一个测试视频 → 文本查询命中转写内容并返回正确时间戳 → 帧查询（以图搜）命中对应画面。
- 离线单测覆盖：时间窗聚合逻辑、shot 兜底逻辑、metadata 完整性（全部 mock ffmpeg/whisper 输出，不依赖真实二进制）。

---

## 5. 顺带清理项（做主线任务路过时顺手修，不单独立项）

| 项 | 位置 | 说明 |
|---|---|---|
| MCP HTTP 网关 `initialize` 未实现 | `src/api/routes/mcp_gateway.py:185` | 合规 MCP 客户端无法握手；Phase 1 加 MCP 工具时顺手修，并补参数类型/范围校验（`top_k=-5` 目前返回 200） |
| `LLMQueryRewriter` 死代码 | `src/core/query_engine/hybrid_search.py:375-384` | 工厂永远不构造它；接活或删除，二选一 |
| 默认 sparse 后端不一致 | `src/core/settings.py:234`（`json_bm25`） vs `settings.example.yaml`（`sqlite_fts5`） | 统一为 `sqlite_fts5` |
| `query_knowledge_hub.py` 1428 行 | `src/mcp_server/tools/` | Phase 1 只要求**不再增长**；Phase 2 起如需改它先拆（schema/handler/formatting 三段） |

---

## 6. 优先级与依赖关系

```
Phase 1（图像联合嵌入 + 双路检索）        ← 最高优先级，独立可交付
   ├── 2.1 嵌入抽象层 → 2.2 摄取 → 2.3 查询 → 2.4 MCP → 2.5 评估（严格顺序）
Phase 2（ColPali + 真基准）               ← 依赖 Phase 1 的评估框架；LanceDB store 可并行先做
Phase 3（视频）                           ← 依赖 Phase 1 的 image_embedder 与 vision 检索路
```

- 每个 Phase 单独开分支（`feat/multimodal-p1` 等），完成后合入。
- **P1 做完就有独立的简历叙事**（双路跨模态检索 + 消融数字），P2/P3 是增量；不要求一次做完三个 Phase。
- 遇到与本计划冲突的仓库现实（接口对不上、行号漂移），以仓库代码为准，在 `plan/task_plan.md` 记录偏差后继续，不要停下等确认。

---

## 7. 风险与边界

1. **成本**:DashScope 多模态嵌入按量计费。测试语料控制在百图以内；嵌入结果必须走缓存（对齐 `embedding_cache.py` 的 SQLite 缓存模式，key = 图片内容 hash + model）。
2. **存储与延迟**:ColPali 多向量吃存储（约 0.5MB/页），视频帧向量同理。单机 SQLite/Chroma 撑图文可以，视频量大前必须先落 LanceDB（Phase 2 已含）。
3. **CPU 推理**:ColPali/whisper 在无 GPU 机器上慢。所有本地模型路径必须：可配 device、小语料可跑通、缺依赖时优雅降级（`available()` 守卫），绝不能让缺 GPU 导致测试或摄取崩溃。
4. **Windows 兼容**:ffmpeg 路径、文件锁（SQLite WAL 已有先例）、路径分隔符。新代码统一 `pathlib.Path`。
5. **不要过度设计**：本项目定位是可自托管的教学级/作品集级系统，不是分布式生产系统。不引入 Redis/K8s/消息队列；LanceDB 是本计划允许的唯一新存储依赖。
