"""Render and embed PDF pages into a late-interaction LanceDB index."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from src.core.settings import resolve_path
from src.ingestion.transform.page_renderer import PageRenderer
from src.libs.embedding.multimodal import PageEmbeddingFactory
from src.libs.vector_store.lancedb_store import LanceDBStore


@dataclass(frozen=True)
class PageEmbeddingSummary:
    rendered: int
    indexed: int
    failed: int


class PageEmbedder:
    """Index one visual record per PDF page with patch-level vectors."""

    _ACL_FIELDS = {
        "document_id",
        "version_id",
        "owner_id",
        "acl_users",
        "acl_roles",
        "acl_visibility",
        "source_system",
        "acl_department",
        "created_at",
        "updated_at",
    }

    def __init__(
        self,
        *,
        collection: str,
        renderer: Any,
        embedding: Any,
        vector_store: Any,
    ) -> None:
        self.collection = collection
        self.renderer = renderer
        self.embedding = embedding
        self.vector_store = vector_store

    @classmethod
    def from_settings(
        cls,
        settings: Any,
        *,
        collection: str,
        provider_factory: Callable[..., Any] | None = None,
        store_factory: Callable[..., Any] | None = None,
    ) -> PageEmbedder | None:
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
        renderer = PageRenderer(
            output_root=resolve_path(config.page_image_dir),
            dpi=int(config.dpi),
            max_pages=int(config.max_pages),
        )
        return cls(
            collection=collection,
            renderer=renderer,
            embedding=embedding,
            vector_store=store,
        )

    def embed_pdf(
        self,
        *,
        pdf_path: str,
        doc_hash: str,
        source_path: str,
        tenant_id: str,
        acl_metadata: Mapping[str, Any] | None = None,
    ) -> PageEmbeddingSummary:
        if not tenant_id:
            raise ValueError("tenant_id is required for page index ACL isolation")
        rendered = self.renderer.render(pdf_path, doc_hash=doc_hash)
        embeddings = self.embedding.embed_images_batch(
            [str(page.path) for page in rendered]
        )
        if len(embeddings) != len(rendered):
            raise RuntimeError(
                "Page embedding provider returned a different number of results"
            )
        acl_fields = {
            key: value
            for key, value in (acl_metadata or {}).items()
            if key in self._ACL_FIELDS
        }
        records = []
        for page, result in zip(rendered, embeddings):
            page_id = f"{doc_hash}:{page.page_number}"
            image_path = str(page.path)
            records.append(
                {
                    "id": page_id,
                    "doc_id": doc_hash,
                    "page": page.page_number,
                    "vectors": result.vectors,
                    "metadata": {
                        "doc_id": doc_hash,
                        "source_path": source_path,
                        "page_number": page.page_number,
                        "tenant_id": tenant_id,
                        **acl_fields,
                        "modality": "page",
                        "model": result.model,
                        "dimensions": result.dimensions,
                        "width": page.width,
                        "height": page.height,
                        "images": [
                            {
                                "id": page_id,
                                "path": image_path,
                                "page": page.page_number,
                            }
                        ],
                    },
                }
            )
        if records:
            self.vector_store.upsert_page_vectors(records)
        return PageEmbeddingSummary(
            rendered=len(rendered),
            indexed=len(records),
            failed=0,
        )
