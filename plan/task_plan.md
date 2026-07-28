# 审计修复执行计划

依据：[audit-report.md](audit-report.md)。分支：`fix/audit-p1`。每批一个 Conventional Commit（本地，不推送）。

## 状态图例
- [ ] 待办  [~] 进行中  [x] 完成  [-] 跳过（写明原因）

## 新任务：重写润色 DEV_SPEC.md + README.md（2026-07-26）✅ 完成（未提交）

- [x] README.md 全文重排：目录补全、P1 章节归位到"核心功能详解"（9 个小节按流水线顺序）、快速开始连续编号 1-7 并新增 Dashboard/API 启动步骤、消融评估去重合并、FAQ #4 更新为已支持多格式、核心能力表新增 Trusted Answering 和 Reliable Ingestion 两行、技术亮点新增企业级安全边界
- [x] DEV_SPEC.md 结构修复：删 skeleton 注释、版本 0.1 草案 → 1.0、目录重建（编号 + 顶级锚点 + 3.x 子目录）、3.6/3.6.1-4/3.7 降级为 H3（内部小节 H4）、3.7 从文件末尾移回 3.6.4 之后、修 ReSearch → Claude/Cursor、search_documentation → query_knowledge_hub、Splitte 笔误
- 校验：代码围栏配对（52/54 偶数）、第 3 章 3.0→3.7 顺序正确、旧散落标题零残留、README 目录锚点与 H2 一一对应

## 第一批：配置发布 + 仓库卫生 ✅ commit 3b3d538
- [x] P1-1 移除提交的个人 settings.yaml，.gitignore 忽略，settings.py 回退到 example
- [x] P1-2 接通 .env 加载（python-dotenv + settings.py）
- [x] P2-18 eval/results/ 入 .gitignore；移除 DEV_SPEC.pdf

## 第二批：测试体系
- [~] P1-11 默认 pytest 排除 live 测试（conftest 自动打标 + addopts）
- [~] P1-13 E2E 摄取测试隔离到 tmp_path
- [~] P1-12 PermissionService 单测 + JWT 负向用例

## 第三批：检索正确性
- [ ] P1-14 ACL 后过滤召回补偿
- [ ] P1-4 检索栈组合根统一（5 处装配去重）
- [ ] P1-5 DocumentChunker 配置错误快速失败

## 第四批：结构重构
- [ ] P1-6 删除 _LegacyMetadataEnricher 死代码
- [ ] P1-10 DeepSeek/Azure LLM 改薄子类
- [ ] P1-9 Settings.from_dict 按段拆分
- [ ] P1-8 IngestionPipeline.run() 按阶段拆分
- [ ] P1-3/P1-7 编排下沉 core + query_knowledge_hub 拆分

## 顺手 P2（接触对应模块时处理）
- [ ] P2-14 settings.py 默认 sparse_backend 改 sqlite_fts5（随 P1-9）
- [ ] P2-16 打开 rerank.retry 配置（随配置改动）

## 验证基线
- 修完 P1-11 后：`.venv/Scripts/python -m pytest`（默认=unit only）应全绿
- 每批结束跑一次单测回归

## 多模态升级（2026-07-28）

依据：[multimodal_upgrade_plan.md](multimodal_upgrade_plan.md)。工作树分支：
`feat/multimodal-p1`。

- [~] MM-P1.1 视觉嵌入抽象、Factory/Registry、DashScope/Local provider 与配置
- [ ] MM-P1.2 图片向量摄取与 `{collection}__vision` 独立集合
- [ ] MM-P1.3 视觉检索、三路 RRF 融合与 ACL
- [ ] MM-P1.4 MCP `search_by_image` 与 HTTP gateway 校验
- [ ] MM-P1.5 真实图片命中指标、消融评估与文档
- [ ] MM-P2 ColPali 页面检索、LanceDB 与 ViDoRe/MMDocRAG 基准
- [ ] MM-P3 视频关键帧、ASR 与时间戳片段回传

### 执行偏差记录

- `auto-coder` 约定的 `.Codex/skills/auto-coder` 同步脚本未纳入仓库，因此直接以
  `plan/multimodal_upgrade_plan.md` 和本文件作为进度源。
- 2026-07-28 升级前完整离线基线：1713 selected，1672 passed，1 skipped，
  34 failed，6 errors。错误集中于工作树缺少被忽略的 `config/settings.yaml`；
  失败集中于既有 OpenAI embedding Mock 与 `max_batch_size`、Ragas/当前
  `langchain-community` 版本，以及 MCP 子进程漏响应。上述均发生在多模态代码改动前，
  后续分别报告，不混入多模态实现。
