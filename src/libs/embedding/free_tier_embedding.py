"""Strict free-tier routing wrapper for text embeddings."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.libs.embedding.base_embedding import BaseEmbedding
from src.libs.model_routing import FreeTierCapability, FreeTierModelRouter


class FreeTierConfigurationError(ValueError):
    """Raised when strict free-tier embedding routing is not safely configured."""


class FreeTierEmbedding(BaseEmbedding):
    """Route embedding requests only through eligible free-tier candidates."""

    def __init__(
        self,
        *,
        router: FreeTierModelRouter,
        provider_factory: Callable[[str], BaseEmbedding],
        dimensions: int,
    ) -> None:
        self.router = router
        self.provider_factory = provider_factory
        self.dimensions = dimensions

    def embed(
        self,
        texts: list[str],
        trace: Any = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        self.validate_texts(texts)
        return self.router.invoke(
            FreeTierCapability.TEXT_EMBEDDING,
            lambda model: self.provider_factory(model).embed(
                texts,
                trace=trace,
                **kwargs,
            ),
            trace=trace,
        )

    def get_dimension(self) -> int:
        return self.dimensions
