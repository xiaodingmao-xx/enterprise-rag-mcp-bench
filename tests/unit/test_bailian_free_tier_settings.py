"""Tests for the Bailian strict free-tier settings contract."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.core.settings import (
    BailianFreeTierSettings,
    FreeTierCapabilitySettings,
    FreeTierModelSettings,
    SettingsError,
    load_settings,
)

EXAMPLE_SETTINGS = Path("config/settings.example.yaml")


def write_settings(
    tmp_path: Path,
    *,
    enabled: bool = False,
    strict: bool = True,
    text_models: list[dict[str, Any]] | None = None,
    confirmed: bool = False,
    expires_at: str = "2026-08-20T23:59:59+08:00",
    embedding_dimensions: int = 1024,
) -> Path:
    data = yaml.safe_load(EXAMPLE_SETTINGS.read_text(encoding="utf-8"))
    models = text_models
    if models is None:
        models = [
            {
                "model": "qwen",
                "expires_at": expires_at,
                "confirmed_free_tier_only": confirmed,
            }
        ]
    data["bailian_free_tier"] = {
        "enabled": enabled,
        "strict": strict,
        "capabilities": {
            "text_generation": models,
            "ocr": [],
            "text_embedding": [
                {
                    "model": "qwen-embedding",
                    "expires_at": "2026-10-13T23:59:59+08:00",
                    "confirmed_free_tier_only": False,
                    "dimensions": embedding_dimensions,
                }
            ],
        },
    }
    path = tmp_path / "settings.yaml"
    path.write_text(
        yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path


def test_free_tier_settings_default_to_disabled_and_unconfirmed() -> None:
    settings = load_settings(EXAMPLE_SETTINGS)

    assert isinstance(settings.bailian_free_tier, BailianFreeTierSettings)
    assert isinstance(
        settings.bailian_free_tier.text_generation,
        FreeTierCapabilitySettings,
    )
    assert settings.bailian_free_tier.enabled is False
    assert all(
        isinstance(item, FreeTierModelSettings)
        and not item.confirmed_free_tier_only
        and isinstance(item.expires_at, datetime)
        for item in settings.bailian_free_tier.text_generation.models
    )


def test_enabled_strict_mode_requires_confirmed_text_model(tmp_path: Path) -> None:
    path = write_settings(
        tmp_path,
        enabled=True,
        strict=True,
        text_models=[
            {
                "model": "qwen",
                "expires_at": "2026-08-20T23:59:59+08:00",
            }
        ],
    )

    with pytest.raises(SettingsError, match="confirmed text_generation"):
        load_settings(path)


def test_free_tier_expiry_requires_timezone(tmp_path: Path) -> None:
    path = write_settings(
        tmp_path,
        enabled=True,
        confirmed=True,
        expires_at="2026-08-20T23:59:59",
    )

    with pytest.raises(SettingsError, match="timezone"):
        load_settings(path)


@pytest.mark.parametrize("model", ["", "   "])
def test_free_tier_model_name_must_not_be_blank(
    tmp_path: Path,
    model: str,
) -> None:
    path = write_settings(
        tmp_path,
        text_models=[
            {
                "model": model,
                "expires_at": "2026-08-20T23:59:59+08:00",
            }
        ],
    )

    with pytest.raises(SettingsError, match="non-empty"):
        load_settings(path)


def test_free_tier_model_names_must_be_unique_per_capability(
    tmp_path: Path,
) -> None:
    path = write_settings(
        tmp_path,
        text_models=[
            {
                "model": "qwen",
                "expires_at": "2026-08-20T23:59:59+08:00",
            },
            {
                "model": "qwen",
                "expires_at": "2026-08-24T23:59:59+08:00",
            },
        ],
    )

    with pytest.raises(SettingsError, match="duplicate"):
        load_settings(path)


def test_free_tier_dimensions_must_be_positive(tmp_path: Path) -> None:
    path = write_settings(tmp_path, embedding_dimensions=0)

    with pytest.raises(SettingsError, match="positive integer"):
        load_settings(path)
