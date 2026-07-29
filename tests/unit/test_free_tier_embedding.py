from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest

from src.libs.embedding.base_embedding import BaseEmbedding
from src.libs.model_routing import (
    FreeTierCandidate,
    FreeTierCapability,
    FreeTierExhaustedError,
    FreeTierModelRouter,
)


class _MemoryState:
    def is_exhausted(self, capability: str, model: str) -> bool:
        del capability, model
        return False

    def mark_exhausted(
        self,
        capability: str,
        model: str,
        reason_code: str,
        configured_expires_at: str,
    ) -> None:
        del capability, model, reason_code, configured_expires_at


class _Provider(BaseEmbedding):
    def __init__(self, model: str, calls: list[str], dimensions: int) -> None:
        self.model = model
        self.calls = calls
        self.dimensions = dimensions

    def embed(
        self,
        texts: list[str],
        trace: Any = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        del trace, kwargs
        self.calls.append(self.model)
        return [[float(self.dimensions)] for _ in texts]

    def get_dimension(self) -> int:
        return self.dimensions


def _router(*candidates: FreeTierCandidate) -> FreeTierModelRouter:
    return FreeTierModelRouter(
        candidates={FreeTierCapability.TEXT_EMBEDDING: candidates},
        state=_MemoryState(),
        now=lambda: datetime.fromisoformat("2026-07-29T00:00:00+08:00"),
    )


def test_unconfirmed_embedding_candidate_is_never_called() -> None:
    from src.libs.embedding.free_tier_embedding import FreeTierEmbedding

    calls: list[str] = []
    candidate = FreeTierCandidate(
        model="qwen3.7-text-embedding",
        expires_at=datetime.fromisoformat("2026-10-13T23:59:59+08:00"),
        confirmed_free_tier_only=False,
        dimensions=1024,
    )
    provider = FreeTierEmbedding(
        router=_router(candidate),
        provider_factory=lambda model: _Provider(model, calls, 1024),
        dimensions=1024,
    )

    with pytest.raises(FreeTierExhaustedError):
        provider.embed(["document"])

    assert calls == []


def test_free_tier_embedding_routes_to_confirmed_model() -> None:
    from src.libs.embedding.free_tier_embedding import FreeTierEmbedding

    calls: list[str] = []
    candidate = FreeTierCandidate(
        model="qwen3.7-text-embedding",
        expires_at=datetime.fromisoformat("2026-10-13T23:59:59+08:00"),
        confirmed_free_tier_only=True,
        dimensions=1024,
    )
    provider = FreeTierEmbedding(
        router=_router(candidate),
        provider_factory=lambda model: _Provider(model, calls, 1024),
        dimensions=1024,
    )

    assert provider.embed(["document"], text_type="document") == [[1024.0]]
    assert provider.get_dimension() == 1024
    assert calls == ["qwen3.7-text-embedding"]


def _factory_settings(*, strict: bool, confirmed: bool) -> SimpleNamespace:
    model = SimpleNamespace(
        model="qwen3.7-text-embedding",
        expires_at=datetime.fromisoformat("2026-10-13T23:59:59+08:00"),
        confirmed_free_tier_only=confirmed,
        dimensions=1024,
    )
    return SimpleNamespace(
        embedding=SimpleNamespace(provider="fake"),
        bailian_free_tier=SimpleNamespace(
            enabled=True,
            strict=strict,
            api_key="test-key",
            base_url="https://example.invalid/v1",
            exhausted_state_path="./data/db/test-free-tier-state.json",
            text_embedding=SimpleNamespace(models=(model,)),
        ),
    )


def test_factory_returns_free_tier_embedding_for_confirmed_candidate() -> None:
    from src.libs.embedding.embedding_factory import EmbeddingFactory
    from src.libs.embedding.free_tier_embedding import FreeTierEmbedding

    result = EmbeddingFactory.create(_factory_settings(strict=True, confirmed=True))

    assert isinstance(result, FreeTierEmbedding)
    assert result.get_dimension() == 1024


def test_factory_strict_mode_rejects_missing_confirmed_candidate() -> None:
    from src.libs.embedding.embedding_factory import EmbeddingFactory
    from src.libs.embedding.free_tier_embedding import FreeTierConfigurationError

    with pytest.raises(FreeTierConfigurationError, match="text-embedding"):
        EmbeddingFactory.create(_factory_settings(strict=True, confirmed=False))


def test_factory_non_strict_mode_still_never_falls_back_to_paid_embedding() -> None:
    from src.libs.embedding.embedding_factory import EmbeddingFactory
    from src.libs.embedding.free_tier_embedding import FreeTierConfigurationError

    with pytest.raises(FreeTierConfigurationError, match="text-embedding"):
        EmbeddingFactory.create(_factory_settings(strict=False, confirmed=False))


def test_factory_rejects_mixed_embedding_dimensions() -> None:
    from src.libs.embedding.embedding_factory import EmbeddingFactory
    from src.libs.embedding.free_tier_embedding import FreeTierConfigurationError

    settings = _factory_settings(strict=True, confirmed=True)
    first = settings.bailian_free_tier.text_embedding.models[0]
    second = SimpleNamespace(
        model="another-free-embedding",
        expires_at=datetime.fromisoformat("2026-11-01T23:59:59+08:00"),
        confirmed_free_tier_only=True,
        dimensions=768,
    )
    settings.bailian_free_tier.text_embedding.models = (first, second)

    with pytest.raises(FreeTierConfigurationError, match="same dimensions"):
        EmbeddingFactory.create(settings)
