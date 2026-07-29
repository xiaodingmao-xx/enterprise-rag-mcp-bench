"""Tests for the public MMDocRAG dataset adapter."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from scripts.run_mmdocrag_eval import (
    _validate_limit,
    iter_normalized_public_records,
    load_huggingface_mmdocrag_test_set,
    normalize_public_mmdocrag_record,
    parse_args,
)


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (
            {
                "question": "Which component retrieves the relevant pages?",
                "doc_name": "retrieval_architecture.pdf",
                "evidence_modality_type": ["text", "image"],
            },
            {
                "query": "Which component retrieves the relevant pages?",
                "expected_sources": ["retrieval_architecture.pdf"],
                "language": "en",
                "modality": ["text", "image"],
            },
        ),
        (
            {
                "query": "图表中的最高值是多少？",
                "expected_sources": ["annual_report_zh.pdf"],
                "language": "zh",
                "modality": "chart",
            },
            {
                "query": "图表中的最高值是多少？",
                "expected_sources": ["annual_report_zh.pdf"],
                "language": "zh",
                "modality": ["chart"],
            },
        ),
        (
            {
                "question": "What evidence supports the conclusion?",
                "evidence": [
                    {"source": "paper-a.pdf", "modality": "table"},
                    {"source": "paper-a.pdf", "modality": "text"},
                    {"source": "paper-b.pdf", "modality": "image"},
                ],
                "lang": "en",
            },
            {
                "query": "What evidence supports the conclusion?",
                "expected_sources": ["paper-a.pdf", "paper-b.pdf"],
                "language": "en",
                "modality": ["table", "text", "image"],
            },
        ),
    ],
)
def test_normalize_public_record_preserves_ground_truth(
    record: dict[str, object],
    expected: dict[str, object],
) -> None:
    assert normalize_public_mmdocrag_record(record) == expected


@pytest.mark.parametrize(
    "record",
    [
        {"question": "Where is the answer?", "evidence_modality_type": ["text"]},
        {"question": "Where is the answer?", "doc_name": "  "},
        {"question": "Where is the answer?", "expected_sources": []},
    ],
)
def test_normalize_public_record_rejects_missing_source_ground_truth(
    record: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match="source ground truth"):
        normalize_public_mmdocrag_record(record)


def test_normalize_public_record_rejects_missing_query() -> None:
    with pytest.raises(ValueError, match="query"):
        normalize_public_mmdocrag_record({"doc_name": "paper.pdf"})


def test_streaming_adapter_consumes_at_most_limit_rows() -> None:
    consumed: list[int] = []

    def records() -> Iterator[dict[str, object]]:
        for index in range(4):
            if index == 3:
                raise AssertionError("adapter consumed more than --limit rows")
            consumed.append(index)
            yield {
                "question": f"Question {index}",
                "doc_name": f"document-{index}.pdf",
                "evidence_modality_type": ["text"],
            }

    normalized = list(iter_normalized_public_records(records(), limit=3))

    assert len(normalized) == 3
    assert consumed == [0, 1, 2]


def test_huggingface_source_streams_explicit_jsonl_and_converts_cases() -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_load_dataset(*args: object, **kwargs: object) -> list[dict[str, object]]:
        calls.append((args, kwargs))
        return [
            {
                "question": "What is shown on the cited pages?",
                "doc_name": "example.pdf",
                "evidence_modality_type": ["text", "image"],
            },
            {
                "question": "Which table contains the result?",
                "doc_name": "report.pdf",
                "evidence_modality_type": ["table"],
            },
        ]

    cases = load_huggingface_mmdocrag_test_set(
        dataset_id="MMDocIR/MMDocRAG",
        data_file="dev_15.jsonl",
        split="train",
        limit=2,
        dataset_loader=fake_load_dataset,
    )

    assert calls == [
        (
            ("json",),
            {
                "data_files": {"train": "hf://datasets/MMDocIR/MMDocRAG/dev_15.jsonl"},
                "split": "train",
                "streaming": True,
            },
        )
    ]
    assert [case.query for case in cases] == [
        "What is shown on the cited pages?",
        "Which table contains the result?",
    ]
    assert cases[0].expected_sources == ["example.pdf"]
    assert cases[0].expected_modalities == ["text", "image"]


def test_cli_exposes_explicit_fixture_and_huggingface_sources() -> None:
    fixture = parse_args(["--source", "fixture"])
    public = parse_args(["--source", "huggingface"])

    assert fixture.source == "fixture"
    assert public.source == "huggingface"
    assert public.hf_dataset == "MMDocIR/MMDocRAG"
    assert public.hf_data_file == "dev_15.jsonl"


def test_large_run_requires_explicit_override() -> None:
    with pytest.raises(ValueError, match="allow-large-run"):
        _validate_limit(4, allow_large_run=False)

    assert _validate_limit(4, allow_large_run=True) == 4
