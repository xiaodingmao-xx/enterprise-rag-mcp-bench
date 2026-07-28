"""Text-to-page retrieval using ColPali late interaction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.core.types import RetrievalResult
from src.libs.embedding.multimodal import PageEmbeddingFactory
from src.libs.vector_store.lancedb_store import LanceDBStore
from src.security.acl_filter import ACLFilter
from src.security.context import RequestContext


class PageRetriever:
    """Retrieve complete PDF page screenshots with MaxSim scoring."""

    def __init__(
        self,
        *,
        collection: str,
        embedding: Any,
        vector_store: Any,
        default_top_k: int = 5,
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
    ) -> PageRetriever | None:
        config = settings.page_retrieval
        if not config.enabled:
            return None
        create_provider = provider_factory or PageEmbeddingFactory.create
        embedding = create_provider(settings)
        if embedding is None:
            return None
        create_store = store_factory or LanceDBStore
        store = create_store(
            settings,
            collection_name=f"{collection}__page",
            persist_directory=config.storage_path,
        )
        return cls(
            collection=collection,
            embedding=embedding,
            vector_store=store,
            default_top_k=int(config.top_k),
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
        effective_top_k = self.default_top_k if top_k is None else int(top_k)
        if effective_top_k <= 0:
            raise ValueError("top_k must be positive")
        effective_filters = dict(filters or {})
        effective_filters.pop("collection", None)
        if request_context is not None:
            effective_filters.update(ACLFilter.native_filters(request_context))
        embedding = self.embedding.embed_query(query_text)
        raw_results = self.vector_store.query_pages(
            embedding.vectors,
            top_k=effective_top_k,
            filters=effective_filters or None,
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
        output = []
        for raw in raw_results:
            metadata = dict(raw.get("metadata") or {})
            metadata["modality"] = "page"
            page = int(raw.get("page") or metadata.get("page_number") or 0)
            metadata["page_number"] = page
            page_id = str(raw.get("id") or "")
            if not page_id:
                continue
            output.append(
                RetrievalResult(
                    chunk_id=page_id,
                    score=float(raw.get("score") or 0.0),
                    text=f"PDF page {page}",
                    metadata=metadata,
                    page_number=page,
                    retrieval_route="page",
                )
            )
        return output
