"""DashScope joint text-image embedding provider."""

from __future__ import annotations

import base64
import logging
import mimetypes
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.libs.embedding.multimodal.base_vision_embedding import (
    BaseVisionEmbedding,
    VisionEmbeddingResult,
)

logger = logging.getLogger(__name__)

Transport = Callable[..., dict[str, Any]]


class VisionEmbeddingError(RuntimeError):
    """Raised when a joint embedding request fails or is malformed."""


class DashScopeVisionEmbedding(BaseVisionEmbedding):
    """Embed local images and text with the same DashScope model."""

    def __init__(self, settings: Any, **kwargs: Any) -> None:
        config = settings.vision_embedding
        self.model = str(config.model)
        self.timeout = float(config.timeout_seconds)
        self.max_retries = int(config.max_retries)
        self.base_url = str(config.base_url)
        self.api_key = (
            kwargs.get("api_key")
            or getattr(config, "api_key", None)
            or os.environ.get("DASHSCOPE_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "DashScope API key is required; set vision_embedding.api_key "
                "or DASHSCOPE_API_KEY"
            )
        self._transport: Transport = kwargs.get("transport") or self._post_json
        self._sleep: Callable[[float], None] = kwargs.get("sleep") or time.sleep

    def embed_image(self, image_path: str) -> VisionEmbeddingResult:
        path = Path(image_path)
        if not path.is_file():
            raise ValueError(f"Image path does not exist or is not a file: {path}")
        mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return self._embed_content({"image": f"data:{mime_type};base64,{encoded}"})

    def embed_text(self, text: str) -> VisionEmbeddingResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text to embed must be a non-empty string")
        return self._embed_content({"text": text})

    def embed_images_batch(
        self,
        image_paths: list[str],
    ) -> list[VisionEmbeddingResult]:
        if not image_paths:
            raise ValueError("image_paths must not be empty")
        return [self.embed_image(path) for path in image_paths]

    def _embed_content(self, content: dict[str, str]) -> VisionEmbeddingResult:
        payload = {
            "model": self.model,
            "input": {"contents": [content]},
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._transport(
                    url=self.base_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    payload=payload,
                    timeout=self.timeout,
                )
                vector = self._extract_vector(response)
                return VisionEmbeddingResult(
                    vector=vector,
                    model=self.model,
                    dimensions=len(vector),
                )
            except (TimeoutError, ConnectionError, OSError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                logger.warning(
                    "DashScope vision embedding attempt %s/%s failed: %s",
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                )
                self._sleep(min(0.25 * (2**attempt), 2.0))
        raise VisionEmbeddingError(
            f"DashScope vision embedding failed after {self.max_retries + 1} attempts"
        ) from last_error

    @staticmethod
    def _extract_vector(response: dict[str, Any]) -> list[float]:
        try:
            raw_vector = response["output"]["embeddings"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as exc:
            raise VisionEmbeddingError(
                "DashScope response is missing output.embeddings[0].embedding"
            ) from exc
        if not isinstance(raw_vector, list) or not raw_vector:
            raise VisionEmbeddingError("DashScope returned an empty embedding vector")
        try:
            return [float(value) for value in raw_vector]
        except (TypeError, ValueError) as exc:
            raise VisionEmbeddingError(
                "DashScope returned a non-numeric embedding vector"
            ) from exc

    @staticmethod
    def _post_json(
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        try:
            import httpx
        except ImportError as exc:
            raise ImportError(
                "httpx is required for DashScope vision embeddings"
            ) from exc

        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                body = response.json()
        except httpx.TimeoutException as exc:
            raise TimeoutError("DashScope request timed out") from exc
        except httpx.RequestError as exc:
            raise ConnectionError("DashScope request failed") from exc
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500]
            raise VisionEmbeddingError(
                f"DashScope returned HTTP {exc.response.status_code}: {detail}"
            ) from exc

        if not isinstance(body, dict):
            raise VisionEmbeddingError("DashScope returned a non-object response")
        return body
