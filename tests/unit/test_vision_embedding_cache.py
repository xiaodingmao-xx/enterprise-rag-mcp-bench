"""Offline contracts for the content-addressed vision embedding cache."""

from __future__ import annotations

from src.core.settings import load_settings
from src.ingestion.embedding.vision_embedding_cache import (
    SQLiteVisionEmbeddingCache,
)


def test_same_bytes_different_paths_reuse_vector(tmp_path) -> None:
    first = tmp_path / "a.png"
    second = tmp_path / "b.png"
    first.write_bytes(b"same-image-bytes")
    second.write_bytes(b"same-image-bytes")
    cache = SQLiteVisionEmbeddingCache(tmp_path / "vision.db")

    cache.set(
        first,
        provider="dashscope",
        model="joint-model",
        vector=[0.1, 0.2],
    )

    assert cache.get(
        second,
        provider="dashscope",
        model="joint-model",
        dimensions=2,
    ) == [0.1, 0.2]


def test_cache_isolated_by_model_and_dimensions(tmp_path) -> None:
    image = tmp_path / "a.png"
    image.write_bytes(b"image-bytes")
    cache = SQLiteVisionEmbeddingCache(tmp_path / "vision.db")
    cache.set(
        image,
        provider="dashscope",
        model="model-a",
        vector=[0.1, 0.2],
    )

    assert (
        cache.get(
            image,
            provider="dashscope",
            model="model-b",
            dimensions=2,
        )
        is None
    )
    assert (
        cache.get(
            image,
            provider="dashscope",
            model="model-a",
            dimensions=3,
        )
        is None
    )


def test_changed_file_bytes_do_not_reuse_stale_vector(tmp_path) -> None:
    image = tmp_path / "a.png"
    image.write_bytes(b"first-version")
    cache = SQLiteVisionEmbeddingCache(tmp_path / "vision.db")
    cache.set(
        image,
        provider="local",
        model="clip",
        vector=[1.0, 0.0],
    )
    image.write_bytes(b"second-version")

    assert (
        cache.get(
            image,
            provider="local",
            model="clip",
            dimensions=2,
        )
        is None
    )


def test_example_settings_enable_vision_cache_by_default() -> None:
    settings = load_settings("config/settings.example.yaml")

    assert settings.vision_embedding.cache_enabled is True
    assert (
        settings.vision_embedding.cache_path
        == "./data/db/vision_embedding_cache.db"
    )
