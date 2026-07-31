# Quality and Release Closeout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the offline suite green, remove touched-path structural debt, synchronize plan status, and deliver a reviewed PR with passing CI.

**Architecture:** Fix each existing failure family with a regression test, then extract focused MCP modules without changing schemas. Complete release work only after a fresh full offline suite and GitHub Actions pass.

**Tech Stack:** Python 3.11, pytest, Ruff, Git, GitHub Actions.

## Global Constraints

- Preserve user changes and never use destructive recursive filesystem commands.
- Every bug fix starts with a failing focused test.
- `query_knowledge_hub` public schema and handler function remain backward compatible.
- Default sparse backend becomes `sqlite_fts5` consistently in code and YAML.
- Do not claim CI success without checking the workflow run for the exact commit SHA.
- Do not merge while required checks are pending or failing.

---

### Task 1: Make integration settings self-contained

**Files:**
- Modify: `tests/integration/test_ingestion_pipeline.py`
- Modify: shared test fixture only if one already exists in `tests/conftest.py`

- [ ] **Step 1: Reproduce the six errors**

Run:

```powershell
python -m pytest tests/integration/test_ingestion_pipeline.py -q
```

Expected: six `Settings file not found: config/settings.yaml` errors.

- [ ] **Step 2: Add a test-local settings fixture**

Copy `config/settings.example.yaml` into `tmp_path / "settings.yaml"` and load that path. Override external providers with deterministic test doubles; do not restore a committed personal settings file.

- [ ] **Step 3: Verify and commit**

```powershell
python -m pytest tests/integration/test_ingestion_pipeline.py -q
git add tests/integration/test_ingestion_pipeline.py tests/conftest.py
git commit -m "test(ingestion): isolate integration settings"
```

---

### Task 2: Fix OpenAI embedding mock compatibility

**Files:**
- Modify: `src/libs/embedding/openai_embedding.py`
- Modify: `tests/unit/test_embedding_providers_smoke.py`

- [ ] **Step 1: Reproduce the focused failures**

Run:

```powershell
python -m pytest tests/unit/test_embedding_providers_smoke.py -q
```

Expected: failures where an auto-created `Mock.embedding.max_batch_size` is coerced with `int()`.

- [ ] **Step 2: Write a failing real-settings regression**

Assert absent/`None` max batch uses provider defaults, valid positive integers work, and actual invalid strings raise. Do not use an unconfigured recursive `Mock` as the settings contract.

- [ ] **Step 3: Implement strict optional-int parsing**

Treat only `None` as absent in production. Update legacy tests to use `SimpleNamespace` with explicit fields so mocks cannot invent configuration.

- [ ] **Step 4: Verify and commit**

```powershell
python -m pytest tests/unit/test_embedding_providers_smoke.py tests/unit/test_embedding_factory.py -q
git add src/libs/embedding/openai_embedding.py tests/unit/test_embedding_providers_smoke.py
git commit -m "fix(embedding): use explicit provider settings in tests"
```

---

### Task 3: Restore Ragas test compatibility

**Files:**
- Modify: `pyproject.toml`
- Modify: `src/observability/evaluation/ragas_evaluator.py`
- Modify: `tests/unit/test_ragas_evaluator.py`

- [ ] **Step 1: Reproduce Ragas failures**

Run `python -m pytest tests/unit/test_ragas_evaluator.py -q`.

Expected: import failure for removed `langchain_community.chat_models.vertexai`.

- [ ] **Step 2: Add import-boundary regression**

Patch the evaluator's lazy import seam rather than importing `ragas` while collecting unit tests. Assert validation and text extraction work with a fake Ragas module.

- [ ] **Step 3: Pin a compatible optional dependency set**

Choose a Ragas/LangChain combination verified by `pip check` and official package constraints. Keep Ragas optional; absence must yield one clear installation error.

- [ ] **Step 4: Verify and commit**

```powershell
python -m pytest tests/unit/test_ragas_evaluator.py -q
python -m pip check
git add pyproject.toml src/observability/evaluation/ragas_evaluator.py tests/unit/test_ragas_evaluator.py
git commit -m "fix(eval): isolate optional Ragas imports"
```

---

### Task 4: Fix MCP subprocess response completion

**Files:**
- Modify: `src/mcp_server/server.py`
- Modify: `src/mcp_server/protocol_handler.py`
- Modify: `tests/e2e/test_mcp_client.py`

- [ ] **Step 1: Reproduce the two failures with untruncated output**

Run:

```powershell
python -m pytest tests/e2e/test_mcp_client.py::TestMCPClientE2E::test_tools_call_get_document_summary_missing tests/e2e/test_mcp_client.py::TestMCPClientE2E::test_multiple_tool_calls_same_session -vv -s
```

- [ ] **Step 2: Add response-order regression assertions**

For one initialized session, send IDs 1–3 and assert exactly one response per request ID, even when a tool returns an application error.

- [ ] **Step 3: Fix the diagnosed transport boundary**

Await each handler result, serialize one JSON-RPC response, flush stdout, and keep application errors in `result.isError` rather than dropping the request ID.

- [ ] **Step 4: Verify and commit**

```powershell
python -m pytest tests/e2e/test_mcp_client.py tests/e2e/test_mcp_entrypoints.py -q
git add src/mcp_server tests/e2e/test_mcp_client.py
git commit -m "fix(mcp): preserve stdio responses per request"
```

---

### Task 5: Align sparse defaults and query rewriting

**Files:**
- Modify: `src/core/settings.py`
- Modify: `src/core/query_engine/hybrid_search.py`
- Modify: `src/core/query_engine/query_rewriter.py`
- Modify: `config/settings.example.yaml`
- Create: `tests/unit/test_query_rewriter_factory.py`

- [ ] **Step 1: Write failing defaults and factory tests**

```python
def test_sparse_default_matches_example():
    assert RetrievalSettings.__dataclass_fields__["sparse_backend"].default == "sqlite_fts5"


def test_llm_rewriter_provider_constructs_llm_rewriter(fake_llm):
    settings = settings_with_query_rewrite(enabled=True, provider="llm")
    assert isinstance(HybridSearch._build_query_rewriter(settings), LLMQueryRewriter)
```

- [ ] **Step 2: Verify RED**

Run `python -m pytest tests/unit/test_query_rewriter_factory.py -q`.

- [ ] **Step 3: Implement consistent defaults and LLM construction**

Set both parser fallback and dataclass default to `sqlite_fts5`. Construct `LLMQueryRewriter` through `LLMFactory` only when explicitly enabled; otherwise preserve rule-based/noop behavior.

- [ ] **Step 4: Verify and commit**

```powershell
python -m pytest tests/unit/test_query_rewriter_factory.py tests/unit/test_config_loading.py tests/unit/test_p1_retrieval_enhancements.py -q
git add src/core/settings.py src/core/query_engine/hybrid_search.py src/core/query_engine/query_rewriter.py config/settings.example.yaml tests/unit/test_query_rewriter_factory.py
git commit -m "fix(retrieval): align sparse defaults and LLM rewriting"
```

---

### Task 6: Split oversized MCP query tool without behavior change

**Files:**
- Create: `src/mcp_server/tools/query_knowledge_hub_schema.py`
- Create: `src/mcp_server/tools/query_knowledge_hub_formatting.py`
- Create: `src/mcp_server/tools/query_knowledge_hub_handlers.py`
- Modify: `src/mcp_server/tools/query_knowledge_hub.py`
- Modify: `src/mcp_server/tools/search_by_image.py`
- Existing tests: `tests/e2e/test_query_knowledge_hub_modes.py`
- Existing tests: `tests/unit/test_query_knowledge_hub_page_mode.py`
- Existing tests: `tests/unit/test_search_by_image.py`

- [ ] **Step 1: Capture current public contracts**

Add snapshot-style assertions for tool name, input schema, mode enum, handler signature, error metadata, and multimodal content blocks.

- [ ] **Step 2: Verify characterization tests pass before refactor**

Run the three existing test files. The purpose is to freeze behavior, so they must pass before moving code.

- [ ] **Step 3: Extract schema and formatting**

Move pure schema constants/builders to `query_knowledge_hub_schema.py`; move answer/context/error string formatting to `query_knowledge_hub_formatting.py`. Keep imports and re-exports in the original module.

- [ ] **Step 4: Extract handlers**

Move page-mode routing, context response assembly, and answer response assembly into focused functions/classes in `query_knowledge_hub_handlers.py`. Keep the MCP registration entrypoint in the original module.

- [ ] **Step 5: Reduce `search_by_image.py` below 300 lines**

Reuse the new formatting module and move no duplicate schema/formatting code back into the file.

- [ ] **Step 6: Verify behavior and size**

```powershell
python -m pytest tests/e2e/test_query_knowledge_hub_modes.py tests/unit/test_query_knowledge_hub_page_mode.py tests/unit/test_search_by_image.py -q
Get-ChildItem src/mcp_server/tools/query_knowledge_hub*.py,src/mcp_server/tools/search_by_image.py | ForEach-Object { "$($_.Name) $((Get-Content $_).Count)" }
```

Expected: tests pass; every newly focused module is at most 400 lines and `search_by_image.py` is at most 300.

- [ ] **Step 7: Commit**

```powershell
git add src/mcp_server/tools/query_knowledge_hub*.py src/mcp_server/tools/search_by_image.py tests/e2e/test_query_knowledge_hub_modes.py tests/unit/test_query_knowledge_hub_page_mode.py tests/unit/test_search_by_image.py
git commit -m "refactor(mcp): split knowledge hub tool responsibilities"
```

---

### Task 7: Full verification and progress synchronization

**Files:**
- Modify: `plan/task_plan.md`
- Modify: `docs/MULTIMODAL_EVAL.md`
- Modify: `docs/VIDEO_RAG.md`

- [ ] **Step 1: Run focused multimodal and free-tier suites**

Run all new unit/integration tests from the other two plans. Expected: zero failures.

- [ ] **Step 2: Run full offline suite**

```powershell
python -m pytest -q -m "not llm"
```

Expected: zero failures and zero errors. Record pass/skip/deselect counts.

- [ ] **Step 3: Run lint and dependency checks**

```powershell
python -m ruff check src/ --select F821,F811,F401
python -m pip check
git diff --check
```

Expected: all exit zero.

- [ ] **Step 4: Update progress documents**

Mark completed multimodal items `[x]`, record exact measured sample sizes/metrics, list any resource-blocked real model run as `[~]` with the preflight output, and remove stale claims.

- [ ] **Step 5: Commit**

```powershell
git add plan/task_plan.md docs/MULTIMODAL_EVAL.md docs/VIDEO_RAG.md
git commit -m "docs(multimodal): close upgrade acceptance status"
```

---

### Task 8: Push, Draft PR, CI, review, and merge

**Files:**
- No source files unless CI/review finds defects.

- [ ] **Step 1: Push the verified branch**

```powershell
git push origin feat/multimodal-p1
```

- [ ] **Step 2: Create Draft PR**

Target the repository default branch. Summarize Phase 1–3, free-tier safety, measured 2–3-sample results, and the exact offline test result.

- [ ] **Step 3: Inspect exact-SHA GitHub Actions**

Wait for all required checks on the PR head SHA. If a check fails, fetch the failed job logs, reproduce locally, write a failing test, fix, commit, and push.

- [ ] **Step 4: Request review and resolve findings**

Use the code-review skill, address only actionable feedback, rerun focused and full verification, then mark the PR ready.

- [ ] **Step 5: Merge only after all gates pass**

Required state: clean worktree, branch synchronized, all required checks green, no unresolved review threads, and user-approved merge method. After merge, verify the default branch contains the final commit.
