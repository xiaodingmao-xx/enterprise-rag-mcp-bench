"""Regression tests for the batch-1 retrieval quality fixes.

These cover three defects that were silently degrading the default
configuration, each of which had no test coverage before:

1. CJK sparse retrieval returned nothing because the FTS5 index stored raw
   text (unicode61 treats a whole CJK run as one token) while queries were
   segmented with jieba.
2. RRF-fused scores (max ~0.033 for two lists) were compared against a
   native-scale threshold (0.2), so every fused query was judged insufficient.
3. RecursiveSplitter had no CJK separators, so Chinese prose fell through to
   character-level cuts.

All tests are offline: no LLM, embedding, or network access.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.core.query_engine.fusion import RRFFusion
from src.core.query_engine.tokenizer import build_domain_tokenizer
from src.core.response.retrieval_status import (
    RetrievalStatus,
    assess_retrieval_status,
    relevance_score,
)
from src.core.types import Chunk, RetrievalResult
from src.ingestion.storage.sqlite_fts5_indexer import SQLiteFTS5Indexer

CHINESE_TEXT = "本项目使用混合检索策略，结合稠密向量和稀疏关键词匹配，提升召回质量。"


def _settings(**tokenizer_overrides):
    """Minimal settings stub exposing only retrieval.tokenizer."""
    return SimpleNamespace(
        retrieval=SimpleNamespace(tokenizer=dict(tokenizer_overrides))
    )


def _result(chunk_id: str, score: float) -> RetrievalResult:
    return RetrievalResult(chunk_id=chunk_id, score=score, text="text", metadata={})


def _indexer(tmp_path, *, tokenizer: str = "unicode61", segment: bool = True):
    domain = build_domain_tokenizer(_settings())
    return SQLiteFTS5Indexer(
        db_path=str(tmp_path / "sparse.db"),
        tokenizer=tokenizer,
        text_tokenizer=domain.tokenize_to_text if segment else None,
    )


def _add(indexer: SQLiteFTS5Indexer, chunk_id: str, text: str, **kwargs) -> None:
    source_path = kwargs.get("source_path", "doc.md")
    indexer.add_documents(
        chunks=[Chunk(id=chunk_id, text=text, metadata={"source_path": source_path})],
        chunk_ids=[chunk_id],
        collection=kwargs.get("collection", "default"),
        doc_id=kwargs.get("doc_id", "doc-1"),
        source_path=source_path,
    )


def _search(indexer: SQLiteFTS5Indexer, query: str) -> list[dict]:
    keywords = build_domain_tokenizer(_settings()).tokenize(query)
    return indexer.query(keywords, top_k=10)


# ---------------------------------------------------------------------------
# 1. CJK sparse retrieval
# ---------------------------------------------------------------------------


class TestCJKSparseRetrieval:
    def test_chinese_query_matches_chinese_chunk(self, tmp_path):
        """The headline defect: a Chinese query used to return zero hits."""
        indexer = _indexer(tmp_path)
        _add(indexer, "c1", CHINESE_TEXT)

        hits = _search(indexer, "混合检索")

        assert [hit["chunk_id"] for hit in hits] == ["c1"]

    def test_unsegmented_index_cannot_match_segmented_query(self, tmp_path):
        """Guard the root cause: without segmentation the query finds nothing."""
        indexer = _indexer(tmp_path, segment=False)
        _add(indexer, "c1", CHINESE_TEXT)

        assert _search(indexer, "混合检索") == []

    def test_search_returns_raw_text_not_segmented_text(self, tmp_path):
        """Segmentation is an index-side detail; callers still get the original."""
        indexer = _indexer(tmp_path)
        _add(indexer, "c1", CHINESE_TEXT)

        hits = _search(indexer, "混合检索")

        assert hits[0]["text"] == CHINESE_TEXT

    def test_english_retrieval_still_works(self, tmp_path):
        indexer = _indexer(tmp_path)
        _add(indexer, "c1", "Hybrid retrieval combines dense vectors and sparse keywords.")

        assert [hit["chunk_id"] for hit in _search(indexer, "hybrid retrieval")] == ["c1"]

    def test_hyphenated_domain_term_survives_indexing(self, tmp_path):
        """tokenchars keeps 'gpt-4' atomic instead of splitting on '-'."""
        indexer = _indexer(tmp_path)
        _add(indexer, "c1", "我们对比了 gpt-4 和 text-embedding-v4 的表现。")

        assert [hit["chunk_id"] for hit in _search(indexer, "gpt-4")] == ["c1"]

    def test_mixed_language_chunk_matches_both_languages(self, tmp_path):
        indexer = _indexer(tmp_path)
        _add(indexer, "c1", "使用 BM25 稀疏检索提升关键词匹配精度。")

        assert [hit["chunk_id"] for hit in _search(indexer, "BM25")] == ["c1"]
        assert [hit["chunk_id"] for hit in _search(indexer, "稀疏检索")] == ["c1"]

    def test_punctuation_only_chunk_is_not_dropped(self, tmp_path):
        """Text that segments to nothing falls back to raw so the row stays present."""
        indexer = _indexer(tmp_path)
        _add(indexer, "c1", "!!! ???")

        assert indexer.count_chunks("default") == 1

    def test_document_replacement_leaves_no_stale_postings(self, tmp_path):
        indexer = _indexer(tmp_path)
        _add(indexer, "c1", CHINESE_TEXT)
        _add(indexer, "c2", "全新的内容不再提及原来的主题。")

        assert _search(indexer, "混合检索") == []
        assert [hit["chunk_id"] for hit in _search(indexer, "全新")] == ["c2"]

    def test_trigram_backend_skips_segmentation(self, tmp_path):
        """trigram indexes character n-grams and must not be pre-segmented."""
        indexer = _indexer(tmp_path, tokenizer="trigram")

        assert indexer.text_tokenizer is None


class TestIndexSchemaMigration:
    def test_legacy_index_is_rebuilt_and_becomes_searchable(self, tmp_path):
        """A DB written before the fix is migrated in place on next open."""
        db_path = tmp_path / "sparse.db"

        legacy = _indexer(tmp_path, segment=False)
        _add(legacy, "c1", CHINESE_TEXT)
        assert _search(legacy, "混合检索") == []

        # Simulate the pre-fix on-disk state, then reopen with the fixed indexer.
        import sqlite3

        conn = sqlite3.connect(db_path)
        conn.execute("DELETE FROM sparse_index_meta")
        conn.commit()
        conn.close()

        migrated = _indexer(tmp_path)

        assert [hit["chunk_id"] for hit in _search(migrated, "混合检索")] == ["c1"]
        assert migrated.count_chunks("default") == 1

    def test_migration_is_idempotent(self, tmp_path):
        indexer = _indexer(tmp_path)
        _add(indexer, "c1", CHINESE_TEXT)

        reopened = _indexer(tmp_path)

        assert len(_search(reopened, "混合检索")) == 1


# ---------------------------------------------------------------------------
# 2. RRF score scale vs sufficiency threshold
# ---------------------------------------------------------------------------


class TestFusedScoreScale:
    def test_fused_result_preserves_best_native_score(self):
        fused = RRFFusion().fuse([[_result("c1", 0.91)], [_result("c1", 0.77)]])

        assert fused[0].metadata["original_score"] == pytest.approx(0.91)

    def test_rrf_score_alone_cannot_reach_default_threshold(self):
        """Documents the arithmetic that made this a P0."""
        fused = RRFFusion().fuse([[_result("c1", 0.91)], [_result("c1", 0.77)]])

        assert fused[0].score < 0.2

    def test_strong_fused_hit_is_judged_sufficient(self):
        fused = RRFFusion().fuse([[_result("c1", 0.91)], [_result("c1", 0.77)]])

        assert assess_retrieval_status(fused, min_score=0.2) is RetrievalStatus.SUFFICIENT

    def test_weak_fused_hit_is_still_judged_insufficient(self):
        """The threshold must keep rejecting genuinely weak retrievals."""
        fused = RRFFusion().fuse([[_result("c1", 0.05)], [_result("c1", 0.03)]])

        assert assess_retrieval_status(fused, min_score=0.2) is RetrievalStatus.INSUFFICIENT

    def test_unfused_results_still_use_their_own_score(self):
        assert assess_retrieval_status([_result("c1", 0.85)], min_score=0.2) is (
            RetrievalStatus.SUFFICIENT
        )
        assert assess_retrieval_status([_result("c1", 0.05)], min_score=0.2) is (
            RetrievalStatus.INSUFFICIENT
        )

    def test_weighted_fusion_also_preserves_native_score(self):
        fused = RRFFusion().fuse_with_weights(
            [[_result("c1", 0.91)], [_result("c1", 0.77)]], weights=[0.7, 0.3]
        )

        assert fused[0].metadata["original_score"] == pytest.approx(0.91)

    def test_relevance_score_ignores_unparseable_metadata(self):
        result = RetrievalResult(
            chunk_id="c1", score=0.42, text="t", metadata={"original_score": "n/a"}
        )

        assert relevance_score(result) == pytest.approx(0.42)

    def test_empty_results_report_no_results(self):
        assert assess_retrieval_status([], min_score=0.2) is RetrievalStatus.NO_RESULTS


# ---------------------------------------------------------------------------
# 3. Chinese-aware chunking
# ---------------------------------------------------------------------------


class TestChineseChunkBoundaries:
    def _split(self, chunk_size: int = 60):
        from src.libs.splitter.recursive_splitter import RecursiveSplitter

        settings = SimpleNamespace(
            ingestion=SimpleNamespace(chunk_size=chunk_size, chunk_overlap=0)
        )
        return RecursiveSplitter(settings)

    def test_cjk_sentence_marks_precede_space_fallback(self):
        from src.libs.splitter.recursive_splitter import RecursiveSplitter

        separators = RecursiveSplitter.DEFAULT_SEPARATORS

        assert "。" in separators
        assert separators.index("。") < separators.index(" ")
        assert separators.index("。") < separators.index("")

    def test_chinese_prose_splits_on_sentence_marks(self):
        text = "".join(f"这是第{index}个用于验证切分行为的中文句子内容足够长。" for index in range(12))

        chunks = self._split().split_text(text)

        assert len(chunks) > 1
        # Every boundary should land after a sentence mark rather than mid-sentence.
        assert all(chunk.strip().endswith("。") for chunk in chunks[:-1])
