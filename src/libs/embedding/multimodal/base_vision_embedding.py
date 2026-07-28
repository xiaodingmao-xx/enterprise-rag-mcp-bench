"""Contracts for embedding text and images into one vector space."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class VisionEmbeddingResult:
    """A vector plus the model identity required to compare it safely."""

    vector: list[float]
    model: str
    dimensions: int


class BaseVisionEmbedding(ABC):
    """Interface implemented by joint text-image embedding providers."""

    @abstractmethod
    def embed_image(self, image_path: str) -> VisionEmbeddingResult:
        """Embed one local image."""

    @abstractmethod
    def embed_text(self, text: str) -> VisionEmbeddingResult:
        """Embed text in the same space used by :meth:`embed_image`."""

    @abstractmethod
    def embed_images_batch(
        self,
        image_paths: list[str],
    ) -> list[VisionEmbeddingResult]:
        """Embed images while preserving their input order."""
