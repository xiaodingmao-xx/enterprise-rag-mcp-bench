"""Local joint text-image embedding provider."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.libs.embedding.multimodal.base_vision_embedding import (
    BaseVisionEmbedding,
    VisionEmbeddingResult,
)


class LocalVisionEmbedding(BaseVisionEmbedding):
    """Lazy sentence-transformers provider for CLIP-compatible models."""

    def __init__(self, settings: Any, **kwargs: Any) -> None:
        config = settings.vision_embedding
        self.model_name = str(config.model)
        self.device = str(getattr(config, "device", "cpu"))
        self._model_loader: Callable[[str, str], Any] = (
            kwargs.get("model_loader") or self._load_sentence_transformer
        )
        self._model: Any = None

    @staticmethod
    def available() -> bool:
        """Return whether the optional local embedding dependency is installed."""
        return importlib.util.find_spec("sentence_transformers") is not None

    def embed_image(self, image_path: str) -> VisionEmbeddingResult:
        path = Path(image_path)
        if not path.is_file():
            raise ValueError(f"Image path does not exist or is not a file: {path}")
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError("Pillow is required for local image embeddings") from exc

        with Image.open(path) as image:
            vector = self._encode(image.convert("RGB"))
        return self._result(vector)

    def embed_text(self, text: str) -> VisionEmbeddingResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text to embed must be a non-empty string")
        return self._result(self._encode(text))

    def embed_images_batch(
        self,
        image_paths: list[str],
    ) -> list[VisionEmbeddingResult]:
        if not image_paths:
            raise ValueError("image_paths must not be empty")
        return [self.embed_image(path) for path in image_paths]

    def _encode(self, value: Any) -> list[float]:
        model = self._get_model()
        vector = model.encode(value, normalize_embeddings=True)
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        if not isinstance(vector, list) or not vector:
            raise RuntimeError("Local vision model returned an empty embedding vector")
        return [float(item) for item in vector]

    def _result(self, vector: list[float]) -> VisionEmbeddingResult:
        return VisionEmbeddingResult(
            vector=vector,
            model=self.model_name,
            dimensions=len(vector),
        )

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = self._model_loader(self.model_name, self.device)
        return self._model

    @staticmethod
    def _load_sentence_transformer(model_name: str, device: str) -> Any:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for local vision embeddings"
            ) from exc
        return SentenceTransformer(
            model_name,
            device=device,
            trust_remote_code=True,
        )
