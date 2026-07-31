"""Source-level ground truth must actually produce IR metrics.

The shipped golden set left every expected_chunk_ids empty, so eval_runner
built ground_truth=None and recall/precision/MRR/nDCG were never computed --
the quality loop reported generation metrics only and no retrieval regression
could be detected. These tests pin the source-level path that replaces it.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.observability.evaluation.eval_runner import EvalRunner, GoldenTestCase


class _NoopEvaluator:
    """Stands in for the composite evaluator; contributes no IR metrics."""

    def evaluate(self, **kwargs: Any) -> dict:
        return {"faithfulness": 1.0}


def _chunk(source: str, text: str = "body") -> dict:
    return {"id": f"chunk-of-{source}", "text": text, "metadata": {"source_path": source}}


@pytest.fixture
def runner(monkeypatch: pytest.MonkeyPatch) -> EvalRunner:
    r = EvalRunner.__new__(EvalRunner)
    r.evaluator = _NoopEvaluator()
    monkeypatch.setattr(EvalRunner, "_generate_answer", lambda self, q, c: "answer")
    return r


def _run(runner: EvalRunner, case: GoldenTestCase, chunks: list, top_k: int = 5, monkeypatch=None):
    monkeypatch.setattr(EvalRunner, "_retrieve", lambda self, q, k, c: chunks)
    return runner._evaluate_single(case, top_k=top_k)


class TestSourceLevelMetricsAreComputed:
    def test_a_perfect_retrieval_scores_one(
        self, runner: EvalRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        case = GoldenTestCase(query="what is hybrid search?", expected_sources=["hybrid.md"])
        result = _run(runner, case, [_chunk("docs/hybrid.md")], monkeypatch=monkeypatch)

        assert result.metrics["source_recall@5"] == 1.0
        assert result.metrics["source_mrr@5"] == 1.0

    def test_a_complete_miss_scores_zero_rather_than_being_absent(
        self, runner: EvalRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The failure mode being fixed: metrics silently missing, not zero."""
        case = GoldenTestCase(query="what is hybrid search?", expected_sources=["hybrid.md"])
        result = _run(runner, case, [_chunk("docs/unrelated.md")], monkeypatch=monkeypatch)

        assert result.metrics["source_recall@5"] == 0.0
        assert result.metrics["source_mrr@5"] == 0.0

    def test_rank_position_moves_mrr(
        self, runner: EvalRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        case = GoldenTestCase(query="q", expected_sources=["target.md"])
        chunks = [_chunk("docs/noise.md"), _chunk("docs/target.md")]
        result = _run(runner, case, chunks, monkeypatch=monkeypatch)

        assert result.metrics["source_recall@5"] == 1.0
        assert result.metrics["source_mrr@5"] == pytest.approx(0.5)

    def test_partial_recall_across_several_expected_documents(
        self, runner: EvalRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        case = GoldenTestCase(query="q", expected_sources=["a.md", "b.md"])
        result = _run(runner, case, [_chunk("docs/a.md")], monkeypatch=monkeypatch)

        assert result.metrics["source_recall@5"] == pytest.approx(0.5)

    def test_generation_metrics_are_preserved_alongside(
        self, runner: EvalRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Source metrics merge in; they must not displace the evaluator's."""
        case = GoldenTestCase(query="q", expected_sources=["a.md"])
        result = _run(runner, case, [_chunk("docs/a.md")], monkeypatch=monkeypatch)

        assert result.metrics["faithfulness"] == 1.0
        assert "source_recall@5" in result.metrics

    def test_no_expected_sources_means_no_source_metrics(
        self, runner: EvalRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        case = GoldenTestCase(query="q")
        result = _run(runner, case, [_chunk("docs/a.md")], monkeypatch=monkeypatch)

        assert not any(name.startswith("source_") for name in result.metrics)


class TestSourceNormalization:
    @pytest.mark.parametrize(
        "retrieved",
        [
            "docs/faq.md",
            "docs\\faq.md",
            "H:/Learning/project/docs/faq.md",
            "FAQ.md",
        ],
    )
    def test_a_bare_filename_matches_however_it_was_ingested(
        self, runner: EvalRunner, monkeypatch: pytest.MonkeyPatch, retrieved: str
    ) -> None:
        """Golden sets name documents; retrieval returns absolute paths."""
        case = GoldenTestCase(query="q", expected_sources=["faq.md"])
        result = _run(runner, case, [_chunk(retrieved)], monkeypatch=monkeypatch)

        assert result.metrics["source_recall@5"] == 1.0

    def test_different_documents_do_not_collide(
        self, runner: EvalRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        case = GoldenTestCase(query="q", expected_sources=["faq.md"])
        result = _run(runner, case, [_chunk("docs/faq-archive.md")], monkeypatch=monkeypatch)

        assert result.metrics["source_recall@5"] == 0.0


class TestSourceExtraction:
    def test_reads_source_from_object_metadata(self) -> None:
        class _Result:
            metadata = {"source_path": "docs/a.md"}

        assert EvalRunner._get_source(_Result()) == "docs/a.md"

    def test_reads_source_from_a_flat_dict(self) -> None:
        assert EvalRunner._get_source({"source_path": "docs/a.md"}) == "docs/a.md"

    def test_falls_back_through_alternate_keys(self) -> None:
        assert EvalRunner._get_source({"metadata": {"source": "docs/a.md"}}) == "docs/a.md"
        assert EvalRunner._get_source({"metadata": {"file_path": "docs/a.md"}}) == "docs/a.md"

    def test_missing_source_is_none_not_a_crash(self) -> None:
        assert EvalRunner._get_source({"id": "x"}) is None
