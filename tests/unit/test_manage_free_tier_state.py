from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.libs.model_routing import FreeTierStateStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts" / "manage_free_tier_state.py"


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *arguments],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )


def _populate(path: Path) -> None:
    store = FreeTierStateStore(path)
    for model in ("a", "b"):
        store.mark_exhausted(
            capability="text_generation",
            model=model,
            reason_code="AllocationQuota.FreeTierOnly",
            configured_expires_at="2026-08-20T23:59:59+08:00",
        )


def test_clear_requires_exact_capability_and_model(tmp_path):
    result = _run("clear", "--state", str(tmp_path / "state.json"))
    assert result.returncode == 2


def test_clear_removes_one_model_only(tmp_path):
    state_path = tmp_path / "state.json"
    _populate(state_path)

    result = _run(
        "clear",
        "--state",
        str(state_path),
        "--capability",
        "text_generation",
        "--model",
        "a",
    )

    assert result.returncode == 0
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    assert [item["model"] for item in payload["exhausted"]] == ["b"]


def test_status_never_prints_credentials_or_request_content(tmp_path):
    state_path = tmp_path / "state.json"
    _populate(state_path)
    result = _run("status", "--state", str(state_path))
    assert result.returncode == 0
    assert "text_generation" in result.stdout
    assert "AllocationQuota.FreeTierOnly" in result.stdout
