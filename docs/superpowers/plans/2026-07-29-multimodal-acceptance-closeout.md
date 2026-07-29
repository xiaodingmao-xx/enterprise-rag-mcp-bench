# Multimodal Acceptance Closeout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the remaining multimodal acceptance gaps with content-hash caching, a reproducible speech-video flow, and honest two-to-three-sample public evaluations.

**Architecture:** Add a small SQLite cache beside the existing text cache, create deterministic fixture-generation and end-to-end smoke commands, and keep evaluation runners capped at three samples unless explicitly overridden. Real benchmark results are recorded only when the named model actually ran.

**Tech Stack:** Python 3.11, SQLite, hashlib, ffmpeg, faster-whisper, LanceDB, ColPali, Hugging Face datasets, pytest.

## Global Constraints

- Never run more than three public benchmark samples in this closeout.
- Do not label DashScope joint-embedding output as ColPali output.
- Do not download a ColPali model until disk/RAM preflight chooses a cache location with at least 15 GB free.
- Generated media and model caches remain ignored; committed fixture generators must be deterministic.
- Missing GPU may make ColPali slow but must not break offline tests.
- No paid API call is allowed outside marked `llm` smoke tests.

---

### Task 1: Content-hash cache for vision embeddings

**Files:**
- Create: `src/ingestion/embedding/vision_embedding_cache.py`
- Modify: `src/ingestion/transform/image_embedder.py`
- Modify: `src/core/settings.py`
- Modify: `config/settings.example.yaml`
- Create: `tests/unit/test_vision_embedding_cache.py`
- Modify: `tests/unit/test_image_embedder.py`

**Interfaces:**
- Produces: `SQLiteVisionEmbeddingCache.get(image_path, provider, model, dimensions)`
- Produces: `SQLiteVisionEmbeddingCache.set(image_path, provider, model, vector)`

- [ ] **Step 1: Write failing cache tests**

```python
def test_same_bytes_different_paths_reuse_vector(tmp_path):
    first = tmp_path / "a.png"
    second = tmp_path / "b.png"
    first.write_bytes(PNG_BYTES)
    second.write_bytes(PNG_BYTES)
    cache = SQLiteVisionEmbeddingCache(tmp_path / "vision.db")
    cache.set(first, provider="dashscope", model="m", vector=[0.1, 0.2])
    assert cache.get(second, provider="dashscope", model="m", dimensions=2) == [0.1, 0.2]


def test_cache_isolated_by_model_and_dimensions(tmp_path):
    image = tmp_path / "a.png"
    image.write_bytes(PNG_BYTES)
    cache = SQLiteVisionEmbeddingCache(tmp_path / "vision.db")
    cache.set(image, provider="dashscope", model="model-a", vector=[0.1, 0.2])
    assert cache.get(
        image, provider="dashscope", model="model-b", dimensions=2
    ) is None
    assert cache.get(
        image, provider="dashscope", model="model-a", dimensions=3
    ) is None
```

- [ ] **Step 2: Verify RED**

Run `python -m pytest tests/unit/test_vision_embedding_cache.py -q`.

Expected: import failure.

- [ ] **Step 3: Implement SQLite cache**

Use SHA-256 of file bytes plus provider, model, and dimension as the unique key. Store vector JSON, created timestamp, and byte size. Use WAL and parameterized SQL.

- [ ] **Step 4: Write failing ImageEmbedder reuse test**

Create two stored image records with identical bytes and assert the fake provider receives one call while two vector-store records are upserted.

- [ ] **Step 5: Verify ImageEmbedder RED**

Run `python -m pytest tests/unit/test_image_embedder.py -q`.

Expected: provider called twice.

- [ ] **Step 6: Integrate cache and settings**

Add `vision_embedding.cache_enabled` and `vision_embedding.cache_path`. Cache failures log warning and call the provider; they do not abort ingestion.

- [ ] **Step 7: Verify GREEN and commit**

```powershell
python -m pytest tests/unit/test_vision_embedding_cache.py tests/unit/test_image_embedder.py -q
git add src/ingestion/embedding/vision_embedding_cache.py src/ingestion/transform/image_embedder.py src/core/settings.py config/settings.example.yaml tests/unit/test_vision_embedding_cache.py tests/unit/test_image_embedder.py
git commit -m "feat(multimodal): cache vision embeddings by content"
```

---

### Task 2: Reproducible speech-video fixture and end-to-end contract

**Files:**
- Create: `scripts/generate_video_smoke_fixture.ps1`
- Create: `tests/integration/test_video_rag_e2e.py`
- Modify: `docs/VIDEO_RAG.md`

**Interfaces:**
- Produces: generated ignored file `data/benchmarks/video_smoke/architecture-demo.mp4`

- [ ] **Step 1: Write failing end-to-end test**

The test invokes the real `VideoLoader` with real ffmpeg, injects a deterministic transcriber returning “architecture diagram”, indexes one transcript chunk and one frame through fake vector providers, queries both paths, and asserts returned `video_segments` contain the original video plus correct start/end timestamps.

- [ ] **Step 2: Verify RED**

Run:

```powershell
python -m pytest tests/integration/test_video_rag_e2e.py -q
```

Expected: fixture generator/output is absent.

- [ ] **Step 3: Add deterministic Windows fixture generator**

Use `System.Speech.Synthesis.SpeechSynthesizer` to create a WAV saying “architecture diagram”, and ffmpeg color/testsrc filters to create a 4–6 second MP4 under the ignored benchmark directory. Validate final size is below 10 MB.

- [ ] **Step 4: Complete the ingestion/query contract**

The integration test must exercise `VideoLoader`, transcript metadata annotation, `ImageEmbedder`, retrieval result construction, and `VideoSegmentAssembler`; do not test only helper methods.

- [ ] **Step 5: Run real ASR smoke manually**

Run faster-whisper `tiny` against the generated clip and record whether the expected phrase is present. This is a manual acceptance command, not a default CI test.

- [ ] **Step 6: Verify and commit**

```powershell
python -m pytest tests/unit/test_video_loader.py tests/unit/test_video_metadata.py tests/unit/test_video_segment_assembler.py tests/integration/test_video_rag_e2e.py -q
git add scripts/generate_video_smoke_fixture.ps1 tests/integration/test_video_rag_e2e.py docs/VIDEO_RAG.md
git commit -m "test(video): add end-to-end timestamped retrieval smoke"
```

---

### Task 3: Honest two-to-three-sample ColPali ViDoRe run

**Files:**
- Modify: `scripts/run_vidore_eval.py`
- Modify: `docs/MULTIMODAL_EVAL.md`
- Modify: `tests/unit/test_vidore_eval.py`

**Interfaces:**
- Produces: JSON result including `provider`, `model`, `dataset`, `sample_count`, `recall_at_5`, `ndcg_at_5`, and per-query rank.

- [ ] **Step 1: Write failing provenance tests**

Assert the runner refuses to write metrics without provider/model provenance and rejects `limit > 3` unless `--allow-large-run`.

- [ ] **Step 2: Verify RED**

Run `python -m pytest tests/unit/test_vidore_eval.py -q`.

- [ ] **Step 3: Add resource preflight and provenance**

Preflight reports free disk, RAM, device, cache directory, and dependencies. Select an explicit model cache on a drive with at least 15 GB free. Never delete model caches automatically.

- [ ] **Step 4: Run exactly two or three public samples**

Use `vidore/docvqa_test_subsampled`, `vidore/colqwen2.5-v0.2`, and `--limit 2` first. If successful, optionally increase to 3. Save ignored JSON under `data/benchmarks/vidore_smoke/`.

- [ ] **Step 5: Record only measured results**

Replace the ColPali dashes in `docs/MULTIMODAL_EVAL.md` only if actual model inference completed. If resource preflight blocks the run, keep dashes and record the exact preflight output and reproducible command.

- [ ] **Step 6: Verify and commit**

```powershell
python -m pytest tests/unit/test_vidore_eval.py tests/unit/test_colpali_page_embedding.py tests/unit/test_page_indexer_retriever.py -q
git add scripts/run_vidore_eval.py docs/MULTIMODAL_EVAL.md tests/unit/test_vidore_eval.py
git commit -m "test(multimodal): record provenance for ViDoRe smoke"
```

---

### Task 4: Real MMDocRAG three-sample adapter

**Files:**
- Modify: `scripts/run_mmdocrag_eval.py`
- Create: `tests/unit/test_mmdocrag_dataset_adapter.py`
- Modify: `docs/MULTIMODAL_EVAL.md`

**Interfaces:**
- Produces: normalized records `{query, expected_sources, language, modality}`

- [ ] **Step 1: Write failing adapter tests**

Provide three representative public-record dictionaries and assert normalization preserves source ground truth and rejects records without a resolvable target.

- [ ] **Step 2: Verify RED**

Run `python -m pytest tests/unit/test_mmdocrag_dataset_adapter.py -q`.

- [ ] **Step 3: Implement streaming public-data adapter**

Add explicit `--source fixture|huggingface`, stream only `--limit` rows, and retain the existing fixture path. A large run still requires `--allow-large-run`.

- [ ] **Step 4: Run exactly three public samples**

Download only three rows and referenced media. Save result JSON under the ignored benchmark directory.

- [ ] **Step 5: Update measured table and commit**

```powershell
python -m pytest tests/unit/test_mmdocrag_dataset_adapter.py tests/unit/test_vidore_eval.py -q
git add scripts/run_mmdocrag_eval.py tests/unit/test_mmdocrag_dataset_adapter.py docs/MULTIMODAL_EVAL.md
git commit -m "test(multimodal): add real MMDocRAG smoke adapter"
```
