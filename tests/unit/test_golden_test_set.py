"""The golden set must carry usable ground truth.

Every expected_chunk_ids and expected_sources field in the shipped set was an
empty list, so eval_runner built ground_truth=None and no IR metric was ever
computed -- which is why P0-grade retrieval defects survived undetected. These
checks fail if the set regresses to that state.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.observability.evaluation.eval_runner import GoldenTestCase

GOLDEN_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "golden_test_set.json"
REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cases(golden: dict) -> list[GoldenTestCase]:
    return [GoldenTestCase.from_dict(case) for case in golden["test_cases"]]


def test_every_case_has_ground_truth(cases: list[GoldenTestCase]) -> None:
    """The regression this file exists for."""
    ungrounded = [
        case.query
        for case in cases
        if not case.expected_chunk_ids
        and not case.expected_sources
        and not case.expected_image_ids
        and not case.expected_image_sources
    ]
    assert ungrounded == [], f"cases with no ground truth: {ungrounded}"


def test_the_set_is_large_enough_to_average_over(cases: list[GoldenTestCase]) -> None:
    assert len(cases) >= 10


def test_queries_are_unique(cases: list[GoldenTestCase]) -> None:
    queries = [case.query for case in cases]
    assert len(set(queries)) == len(queries)


def test_every_case_has_a_reference_answer(golden: dict) -> None:
    missing = [c["query"] for c in golden["test_cases"] if not c.get("reference_answer")]
    assert missing == []


def test_the_declared_corpus_exists(golden: dict) -> None:
    """A golden set naming files that are not in the repo cannot be reproduced."""
    absent = [name for name in golden["corpus"]["files"] if not (REPO_ROOT / name).is_file()]
    assert absent == [], f"corpus files missing from the repo: {absent}"


def test_expected_sources_resolve_to_corpus_files(golden: dict, cases: list[GoldenTestCase]) -> None:
    """Ground truth must point at documents the declared corpus actually contains."""
    corpus = {Path(name).name.lower() for name in golden["corpus"]["files"]}
    for case in cases:
        for source in case.expected_sources:
            assert Path(source).name.lower() in corpus, (
                f"{case.query!r} expects {source!r}, which is not in the declared corpus"
            )
        for source in case.expected_image_sources:
            assert Path(source).name.lower() in corpus, (
                f"{case.query!r} expects image {source!r}, "
                "which is not in the declared corpus"
            )


def test_chinese_queries_are_represented(cases: list[GoldenTestCase]) -> None:
    """Chinese sparse retrieval was silently dead once (P0-1).

    A golden set with no Chinese query cannot catch that class of defect.
    """
    chinese = [c for c in cases if any("一" <= ch <= "鿿" for ch in c.query)]
    assert len(chinese) >= 3
