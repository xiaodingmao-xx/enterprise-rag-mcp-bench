"""Bailian OpenAI-compatible text embedding provider."""

from __future__ import annotations

import os
from typing import Any

from src.libs.embedding.base_embedding import BaseEmbedding
from src.libs.model_routing import ProviderCallError


class BailianTextEmbedding(BaseEmbedding):
    """Generate Qwen text embeddings through Bailian's compatible endpoint."""

    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    MAX_BATCH_SIZE = 20
    SUPPORTED_DIMENSIONS = frozenset({256, 512, 768, 1024, 1536, 2048, 2560})

    def __init__(
        self,
        *,
        model: str,
        dimensions: int,
        api_key: str | None = None,
        base_url: str = DEFAULT_BASE_URL,
        client: Any = None,
    ) -> None:
        if dimensions not in self.SUPPORTED_DIMENSIONS:
            raise ValueError(
                "Bailian text embedding dimensions must be one of "
                f"{sorted(self.SUPPORTED_DIMENSIONS)}, got {dimensions!r}"
            )
        resolved_api_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
        if not resolved_api_key:
            raise ValueError(
                "Bailian API key not provided. Set DASHSCOPE_API_KEY or pass api_key."
            )

        self.model = model
        self.dimensions = dimensions
        self.api_key = resolved_api_key
        self.base_url = base_url
        self._client = client

    def embed(
        self,
        texts: list[str],
        trace: Any = None,
        *,
        text_type: str = "document",
        **kwargs: Any,
    ) -> list[list[float]]:
        del trace, kwargs
        self.validate_texts(texts)
        client = self._get_client()
        embeddings: list[list[float]] = []

        for start in range(0, len(texts), self.MAX_BATCH_SIZE):
            batch = texts[start : start + self.MAX_BATCH_SIZE]
            try:
                response = client.embeddings.create(
                    model=self.model,
                    input=batch,
                    dimensions=self.dimensions,
                    encoding_format="float",
                    extra_body={"text_type": text_type},
                )
            except Exception as error:
                raise self._provider_error(error) from error

            try:
                batch_embeddings = [item.embedding for item in response.data]
            except (AttributeError, KeyError, TypeError) as error:
                raise RuntimeError("Bailian embedding response was malformed") from error
            if len(batch_embeddings) != len(batch):
                raise RuntimeError(
                    "Bailian embedding response count did not match the request"
                )
            embeddings.extend(batch_embeddings)

        return embeddings

    def get_dimension(self) -> int:
        return self.dimensions

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as error:
                raise RuntimeError(
                    "OpenAI Python package is required for Bailian embeddings"
                ) from error
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    @staticmethod
    def _provider_error(error: Exception) -> ProviderCallError:
        response = getattr(error, "response", None)
        status_code = getattr(error, "status_code", None)
        if status_code is None:
            status_code = getattr(response, "status_code", 0)

        payload: Any = None
        if response is not None:
            try:
                payload = response.json()
            except Exception:
                payload = None

        error_code = "Provider.Error"
        if isinstance(payload, dict):
            nested = payload.get("error")
            if isinstance(nested, dict) and isinstance(nested.get("code"), str):
                error_code = nested["code"]
            elif isinstance(payload.get("code"), str):
                error_code = payload["code"]

        return ProviderCallError(
            status_code=int(status_code or 0),
            error_code=error_code,
            safe_message="Bailian embedding provider call failed",
        )
