"""Cross-modal retrieval from a collection's dedicated vision vectors."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.core.types import RetrievalResult
from src.libs.embedding.multimodal import VisionEmbeddingFactory
from src.libs.vector_store.vector_store_factory import VectorStoreFactory
from src.security.acl_filter import ACLFilter
from src.security.context import RequestContext


class VisionRetriever:
    """Retrieve images with text or image queries in one vector space."""

    def __init__(
        self,
        *,
        collection: str,
        embedding: Any,
        vector_store: Any,
        default_top_k: int = 10,
    ) -> None:
        self.collection = collection
        self.embedding = embedding
        self.vector_store = vector_store
        self.default_top_k = default_top_k

    @classmethod
    def from_settings(
        cls,
        settings: Any,
        *,
        collection: str,
        provider_factory: Callable[..., Any] | None = None,
        store_factory: Callable[..., Any] | None = None,
    ) -> VisionRetriever | None:
        config = settings.vision_embedding
        if not config.enabled:
            return None
        create_provider = provider_factory or VisionEmbeddingFactory.create
        create_store = store_factory or VectorStoreFactory.create
        embedding = create_provider(settings)
        if embedding is None:
            return None
        vector_store = create_store(
            settings,
            collection_name=f"{collection}__vision",
        )
        return cls(
            collection=collection,
            embedding=embedding,
            vector_store=vector_store,
            default_top_k=int(getattr(config, "retrieval_top_k", 20)),
        )

    def retrieve(
        self,
        query_text: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        trace: Any = None,
        request_context: RequestContext | None = None,
    ) -> list[RetrievalResult]:
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("query_text must be a non-empty string")
        result = self.embedding.embed_text(query_text)
        return self._query(
            result.vector,
            top_k=top_k,
            filters=filters,
            trace=trace,
            request_context=request_context,
        )

    def retrieve_by_image(
        self,
        image_path: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        trace: Any = None,
        request_context: RequestContext | None = None,
    ) -> list[RetrievalResult]:
        result = self.embedding.embed_image(image_path)
        return self._query(
            result.vector,
            top_k=top_k,
            filters=filters,
            trace=trace,
            request_context=request_context,
        )

    def _query(
        self,
        vector: list[float],
        *,
        top_k: int | None,
        filters: dict[str, Any] | None,
        trace: Any,
        request_context: RequestContext | None,
    ) -> list[RetrievalResult]:
        effective_top_k = self.default_top_k if top_k is None else int(top_k)
        if effective_top_k <= 0:
            raise ValueError("top_k must be positive")
        effective_filters = dict(filters or {})
        effective_filters.pop("collection", None)
        if request_context is not None:
            effective_filters.update(ACLFilter.native_filters(request_context))
        raw_results = self.vector_store.query(
            vector=vector,
            top_k=effective_top_k,
            filters=effective_filters or None,
            trace=trace,
        )
        results = self._transform_results(raw_results)
        if request_context is not None:
            results = ACLFilter().filter_results(
                results,
                request_context,
                overfetch_limit=effective_top_k,
            ).results
        return results

    @staticmethod
    def _transform_results(
        raw_results: list[dict[str, Any]],
    ) -> list[RetrievalResult]:
        results: list[RetrievalResult] = []
        for raw in raw_results:
            metadata = dict(raw.get("metadata") or {})
            metadata["modality"] = "image"
            chunk_id = str(raw.get("id") or metadata.get("image_id") or "")
            if not chunk_id:
                continue
            result = RetrievalResult(
                chunk_id=chunk_id,
                score=float(raw.get("score") or 0.0),
                text=str(raw.get("text") or metadata.get("caption") or ""),
                metadata=metadata,
                retrieval_route="vision",
            )
            results.append(result)
        return results
