from argparse import Namespace

import pytest

from scripts.run_vidore_eval import (
    build_report,
    parse_args,
    resource_preflight,
    sample_from_row,
    validate_limit,
    validate_provenance,
)


def test_vidore_cli_accepts_explicit_low_memory_dtype(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["run_vidore_eval.py", "--dtype", "bfloat16"],
    )

    assert parse_args().dtype == "bfloat16"


def test_vidore_smoke_limit_requires_explicit_large_run():
    assert validate_limit(3) == 3
    with pytest.raises(ValueError, match="capped at 3"):
        validate_limit(4)
    assert validate_limit(4, allow_large_run=True) == 4


def test_vidore_row_adapter_accepts_legacy_columns():
    sample_id, query, image = sample_from_row(
        {"questionId": 7, "question": "Where is the chart?", "image": object()},
        0,
    )
    assert sample_id == "7"
    assert query == "Where is the chart?"
    assert image is not None


def test_vidore_report_requires_provider_and_model_provenance():
    assert validate_provenance("colpali", "vidore/colqwen2.5-v0.2") == (
        "colpali",
        "vidore/colqwen2.5-v0.2",
    )
    with pytest.raises(ValueError, match="provider"):
        validate_provenance("", "vidore/colqwen2.5-v0.2")
    with pytest.raises(ValueError, match="model"):
        validate_provenance("colpali", "")


def test_resource_preflight_reports_and_enforces_disk_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "scripts.run_vidore_eval.shutil.disk_usage",
        lambda path: Namespace(total=20 << 30, used=10 << 30, free=10 << 30),
    )
    report = resource_preflight(tmp_path, minimum_free_gb=15)
    assert report["cache_dir"] == str(tmp_path.resolve())
    assert report["free_disk_gb"] == 10.0
    assert report["ready"] is False


def test_vidore_report_exposes_stable_provenance_and_per_query_rank():
    report = build_report(
        provider="colpali",
        model="vidore/colqwen2.5-v0.2",
        dataset="vidore/docvqa_test_subsampled",
        split="test",
        rows=[
            {
                "id": "page-1",
                "query": "Where is the chart?",
                "retrieved": ["page-2", "page-1"],
                "recall_at_5": 1.0,
                "ndcg_at_5": 0.6309,
            }
        ],
        elapsed_seconds=1.25,
        preflight={"ready": True},
    )

    assert report["provider"] == "colpali"
    assert report["model"] == "vidore/colqwen2.5-v0.2"
    assert report["dataset"] == "vidore/docvqa_test_subsampled"
    assert report["sample_count"] == 1
    assert report["recall_at_5"] == 1.0
    assert report["ndcg_at_5"] == 0.6309
    assert report["per_query"][0]["rank"] == 2
