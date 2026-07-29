from __future__ import annotations

import json
import logging
from pathlib import Path

from src.libs.model_routing import FreeTierStateStore


def mark_exhausted(store: FreeTierStateStore, model: str) -> None:
    store.mark_exhausted(
        capability="text_generation",
        model=model,
        reason_code="AllocationQuota.FreeTierOnly",
        configured_expires_at="2026-08-20T23:59:59+08:00",
    )


def populated_state(tmp_path: Path, models: list[str]) -> FreeTierStateStore:
    store = FreeTierStateStore(tmp_path / "state.json")
    for model in models:
        mark_exhausted(store, model)
    return store


def test_exhausted_state_survives_new_store_instance(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    mark_exhausted(FreeTierStateStore(path), "qwen-a")

    assert FreeTierStateStore(path).is_exhausted("text_generation", "qwen-a")


def test_clear_model_removes_only_explicit_target(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    store = populated_state(tmp_path, ["a", "b"])

    assert store.clear_model("text_generation", "a") is True

    reloaded = FreeTierStateStore(path)
    assert not reloaded.is_exhausted("text_generation", "a")
    assert reloaded.is_exhausted("text_generation", "b")
    assert reloaded.clear_model("text_generation", "missing") is False


def test_mark_exhausted_writes_auditable_json_and_leaves_no_temp_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "nested" / "state.json"

    mark_exhausted(FreeTierStateStore(path), "qwen-a")

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert payload["exhausted"] == [
        {
            "capability": "text_generation",
            "configured_expires_at": "2026-08-20T23:59:59+08:00",
            "exhausted_at": payload["exhausted"][0]["exhausted_at"],
            "model": "qwen-a",
            "reason_code": "AllocationQuota.FreeTierOnly",
        }
    ]
    assert payload["exhausted"][0]["exhausted_at"].endswith("+00:00")
    assert not path.with_suffix(".json.tmp").exists()


def test_corrupt_json_logs_one_warning_and_starts_empty(
    tmp_path: Path, caplog
) -> None:
    path = tmp_path / "state.json"
    path.write_text("{not-json", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        store = FreeTierStateStore(path)
        assert not store.is_exhausted("text_generation", "qwen-a")
        assert not store.is_exhausted("text_generation", "qwen-a")

    warnings = [
        record
        for record in caplog.records
        if "free-tier state" in record.getMessage().lower()
    ]
    assert len(warnings) == 1
    assert "{not-json" not in warnings[0].getMessage()


def test_two_store_instances_merge_exhaustion_updates(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    first = FreeTierStateStore(path)
    second = FreeTierStateStore(path)

    mark_exhausted(first, "a")
    mark_exhausted(second, "b")

    reloaded = FreeTierStateStore(path)
    assert reloaded.is_exhausted("text_generation", "a")
    assert reloaded.is_exhausted("text_generation", "b")
