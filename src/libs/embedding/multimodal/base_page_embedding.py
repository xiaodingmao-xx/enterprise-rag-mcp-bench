"""Contract for late-interaction page embedding providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class PageEmbeddingResult:
    """Patch/token vectors emitted for one page image or one query."""

    vectors: list[list[float]]
    model: str
    dimensions: int


class BasePageEmbedding(ABC):
    """Embed page screenshots and queries into multi-vector representations."""

    @abstractmethod
    def embed_images_batch(
        self,
        image_paths: list[str],
    ) -> list[PageEmbeddingResult]:
        """Embed page images while preserving input order."""

    @abstractmethod
    def embed_query(self, query: str) -> PageEmbeddingResult:
        """Embed one text query for MaxSim late interaction."""

    @classmethod
    @abstractmethod
    def available(cls) -> bool:
        """Return whether the optional inference runtime is installed."""
