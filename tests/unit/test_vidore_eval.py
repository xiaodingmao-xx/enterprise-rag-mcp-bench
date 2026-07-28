import pytest

from scripts.run_vidore_eval import sample_from_row, validate_limit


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
