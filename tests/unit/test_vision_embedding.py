"""Offline behavior tests for joint text-image embedding providers."""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.libs.embedding.multimodal import (
    DashScopeVisionEmbedding,
    LocalVisionEmbedding,
    VisionEmbeddingFactory,
)


def _settings(*, enabled: bool = True, provider: str = "dashscope") -> Any:
    return SimpleNamespace(
        vision_embedding=SimpleNamespace(
            enabled=enabled,
            provider=provider,
            model="multimodal-embedding-v1",
            dimensions=1024,
            batch_size=8,
            timeout_seconds=1.0,
            max_retries=2,
            base_url="https://dashscope.example/multimodal",
            api_key="test-key",
        )
    )


class RecordingTransport:
    """A deterministic HTTP boundary double returning real response shapes."""

    def __init__(self, vectors: list[list[float]]) -> None:
        self.vectors = iter(vectors)
        self.payloads: list[dict[str, Any]] = []

    def __call__(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        self.payloads.append(payload)
        return {
            "output": {
                "embeddings": [
                    {
                        "index": 0,
                        "type": next(iter(payload["input"]["contents"][0])),
                        "embedding": next(self.vectors),
                    }
                ]
            }
        }


def test_factory_returns_none_without_instantiating_when_disabled() -> None:
    assert VisionEmbeddingFactory.create(_settings(enabled=False)) is None


def test_dashscope_text_and_image_use_the_same_model_space(tmp_path: Path) -> None:
    image_path = tmp_path / "diagram.png"
    image_bytes = b"\x89PNG\r\n\x1a\nfixture"
    image_path.write_bytes(image_bytes)
    transport = RecordingTransport([[0.1, 0.2], [0.3, 0.4]])
    provider = DashScopeVisionEmbedding(_settings(), transport=transport)

    text_result = provider.embed_text("检索架构图")
    image_result = provider.embed_image(str(image_path))

    assert text_result.vector == [0.1, 0.2]
    assert image_result.vector == [0.3, 0.4]
    assert text_result.model == image_result.model == "multimodal-embedding-v1"
    assert text_result.dimensions == image_result.dimensions == 2
    assert transport.payloads[0]["input"]["contents"] == [{"text": "检索架构图"}]
    expected_data_uri = (
        "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
    )
    assert transport.payloads[1]["input"]["contents"] == [{"image": expected_data_uri}]


def test_dashscope_retries_timeout_and_preserves_result() -> None:
    attempts = 0

    def flaky_transport(**_: Any) -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("temporary timeout")
        return {
            "output": {
                "embeddings": [
                    {"index": 0, "type": "text", "embedding": [0.5, 0.6]}
                ]
            }
        }

    provider = DashScopeVisionEmbedding(_settings(), transport=flaky_transport)

    assert provider.embed_text("retry me").vector == [0.5, 0.6]
    assert attempts == 2


def test_dashscope_rejects_missing_image_before_network_call(tmp_path: Path) -> None:
    provider = DashScopeVisionEmbedding(
        _settings(),
        transport=RecordingTransport([[0.1]]),
    )

    with pytest.raises(ValueError, match="does not exist"):
        provider.embed_image(str(tmp_path / "missing.png"))


def test_dashscope_batch_preserves_input_order(tmp_path: Path) -> None:
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    provider = DashScopeVisionEmbedding(
        _settings(),
        transport=RecordingTransport([[1.0, 0.0], [0.0, 1.0]]),
    )

    results = provider.embed_images_batch([str(first), str(second)])

    assert [item.vector for item in results] == [[1.0, 0.0], [0.0, 1.0]]


def test_local_provider_loads_model_lazily_and_embeds_both_modalities(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "pixel.png"
    image_path.write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
            "YAAAAAYAAjCB0C8AAAAASUVORK5CYII="
        )
    )
    loads = 0

    class FakeModel:
        def encode(self, value: Any, **_: Any) -> list[float]:
            return [1.0, 0.0] if isinstance(value, str) else [0.0, 1.0]

    def load_model(model: str, device: str) -> FakeModel:
        nonlocal loads
        loads += 1
        assert model == "jinaai/jina-clip-v2"
        assert device == "cpu"
        return FakeModel()

    settings = _settings(provider="local")
    settings.vision_embedding.model = "jinaai/jina-clip-v2"
    provider = LocalVisionEmbedding(settings, model_loader=load_model)

    assert loads == 0
    assert provider.embed_text("architecture").vector == [1.0, 0.0]
    assert provider.embed_image(str(image_path)).vector == [0.0, 1.0]
    assert loads == 1


def test_factory_registers_local_provider() -> None:
    assert VisionEmbeddingFactory.list_providers() == ["dashscope", "local"]
