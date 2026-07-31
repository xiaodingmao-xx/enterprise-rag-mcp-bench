"""Index registered images in a collection-specific joint vector space."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.core.types import Chunk
from src.ingestion.embedding.vision_embedding_cache import (
    SQLiteVisionEmbeddingCache,
)
from src.libs.embedding.multimodal import VisionEmbeddingFactory, VisionEmbeddingResult
from src.libs.vector_store.vector_store_factory import VectorStoreFactory

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageEmbeddingSummary:
    """Counts emitted by one document's vision indexing stage."""

    discovered: int
    indexed: int
    failed: int


class ImageEmbedder:
    """Embed registered document images without coupling them to text vectors."""

    def __init__(
        self,
        *,
        collection: str,
        image_storage: Any,
        embedding: Any,
        vector_store: Any,
        cache: SQLiteVisionEmbeddingCache | None = None,
        cache_provider: str | None = None,
        cache_model: str | None = None,
        cache_dimensions: int | None = None,
    ) -> None:
        self.collection = collection
        self.image_storage = image_storage
        self.embedding = embedding
        self.vector_store = vector_store
        self.cache = cache
        self.cache_provider = cache_provider
        self.cache_model = cache_model
        self.cache_dimensions = cache_dimensions

    @classmethod
    def from_settings(
        cls,
        settings: Any,
        *,
        collection: str,
        image_storage: Any,
        provider_factory: Callable[..., Any] | None = None,
        store_factory: Callable[..., Any] | None = None,
    ) -> ImageEmbedder | None:
        if not settings.vision_embedding.enabled:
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
        cache = None
        if getattr(settings.vision_embedding, "cache_enabled", True):
            try:
                cache = SQLiteVisionEmbeddingCache(
                    getattr(
                        settings.vision_embedding,
                        "cache_path",
                        "./data/db/vision_embedding_cache.db",
                    )
                )
            except Exception:
                logger.warning(
                    "Vision embedding cache initialization failed; continuing uncached",
                    exc_info=True,
                )
        return cls(
            collection=collection,
            image_storage=image_storage,
            embedding=embedding,
            vector_store=vector_store,
            cache=cache,
            cache_provider=str(settings.vision_embedding.provider),
            cache_model=str(settings.vision_embedding.model),
            cache_dimensions=int(settings.vision_embedding.dimensions),
        )

    def embed_registered_images(
        self,
        *,
        doc_hash: str,
        chunks: Sequence[Chunk],
        chunk_ids: Sequence[str],
        source_path: str,
        tenant_id: str,
        acl_metadata: Mapping[str, Any] | None = None,
        trace: Any = None,
    ) -> ImageEmbeddingSummary:
        """Embed a document's registered images and upsert successful records."""
        if not tenant_id:
            raise ValueError("tenant_id is required for vision index ACL isolation")
        images = self.image_storage.list_images(
            collection=self.collection,
            doc_hash=doc_hash,
        )
        associations = self._build_associations(chunks, chunk_ids)
        acl_fields = {
            key: value
            for key, value in (acl_metadata or {}).items()
            if key
            in {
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
        }
        records: list[dict[str, Any]] = []
        failed = 0

        for image in images:
            image_id = str(image.get("image_id") or "")
            image_path = str(image.get("file_path") or "")
            try:
                result = self._embed_image(image_path)
            except Exception:
                failed += 1
                logger.warning(
                    "Skipping vision embedding for image %s at %s",
                    image_id,
                    image_path,
                    exc_info=True,
                )
                continue

            association = associations.get(image_id, {})
            caption = str(association.get("caption") or "")
            video_fields = {
                key: association[key]
                for key in (
                    "video_source",
                    "timestamp_ms",
                    "start_ms",
                    "end_ms",
                    "shot_id",
                )
                if key in association
            }
            records.append(
                {
                    "id": image_id,
                    "vector": result.vector,
                    "metadata": {
                        "image_id": image_id,
                        "source_path": source_path,
                        "page_number": int(image.get("page_num") or 0),
                        "chunk_id": str(association.get("chunk_id") or ""),
                        "tenant_id": tenant_id,
                        **acl_fields,
                        **video_fields,
                        "caption": caption,
                        "modality": str(association.get("modality") or "image"),
                        "model": result.model,
                        "text": caption or image_id,
                    },
                }
            )

        if records:
            self.vector_store.upsert(records, trace=trace)

        summary = ImageEmbeddingSummary(
            discovered=len(images),
            indexed=len(records),
            failed=failed,
        )
        if trace is not None:
            trace.record_stage(
                "vision_embedding",
                {
                    "enabled": True,
                    "collection": f"{self.collection}__vision",
                    "discovered": summary.discovered,
                    "indexed": summary.indexed,
                    "failed": summary.failed,
                },
            )
        return summary

    def _embed_image(self, image_path: str) -> VisionEmbeddingResult:
        cached_vector = self._get_cached_vector(image_path)
        if cached_vector is not None:
            return VisionEmbeddingResult(
                vector=cached_vector,
                model=str(self.cache_model),
                dimensions=len(cached_vector),
            )

        result = self.embedding.embed_image(image_path)
        if (
            self.cache is not None
            and self.cache_provider is not None
            and self.cache_model is not None
        ):
            try:
                self.cache.set(
                    image_path,
                    provider=self.cache_provider,
                    model=self.cache_model,
                    vector=result.vector,
                )
            except Exception:
                logger.warning(
                    "Failed to write vision embedding cache for %s",
                    image_path,
                    exc_info=True,
                )
        return result

    def _get_cached_vector(self, image_path: str) -> list[float] | None:
        if (
            self.cache is None
            or self.cache_provider is None
            or self.cache_model is None
            or self.cache_dimensions is None
        ):
            return None
        try:
            return self.cache.get(
                image_path,
                provider=self.cache_provider,
                model=self.cache_model,
                dimensions=self.cache_dimensions,
            )
        except Exception:
            logger.warning(
                "Failed to read vision embedding cache for %s; calling provider",
                image_path,
                exc_info=True,
            )
            return None

    @staticmethod
    def _build_associations(
        chunks: Sequence[Chunk],
        chunk_ids: Sequence[str],
    ) -> dict[str, dict[str, str]]:
        associations: dict[str, dict[str, str]] = {}
        for index, chunk in enumerate(chunks):
            vector_id = chunk_ids[index] if index < len(chunk_ids) else chunk.id
            referenced_ids = ImageEmbedder._referenced_image_ids(chunk)
            captions = {
                str(item.get("id")): str(item.get("caption") or "")
                for item in chunk.metadata.get("image_captions", [])
                if isinstance(item, dict) and item.get("id")
            }
            images = {
                str(item.get("id")): item
                for item in chunk.metadata.get("images", [])
                if isinstance(item, dict) and item.get("id")
            }
            for image_id in referenced_ids:
                image_metadata = images.get(image_id, {})
                associations.setdefault(
                    image_id,
                    {
                        "chunk_id": str(vector_id),
                        "caption": captions.get(image_id, ""),
                        **{
                            key: image_metadata[key]
                            for key in (
                                "video_source",
                                "timestamp_ms",
                                "start_ms",
                                "end_ms",
                                "shot_id",
                                "modality",
                            )
                            if key in image_metadata
                        },
                    },
                )
        return associations

    @staticmethod
    def _referenced_image_ids(chunk: Chunk) -> list[str]:
        raw_refs = chunk.metadata.get("image_ids") or chunk.metadata.get("image_refs") or []
        refs = [
            str(item.get("id") or item.get("image_id"))
            if isinstance(item, dict)
            else str(item)
            for item in raw_refs
        ]
        for image in chunk.metadata.get("images", []):
            if isinstance(image, dict) and image.get("id"):
                refs.append(str(image["id"]))
        for caption in chunk.metadata.get("image_captions", []):
            if isinstance(caption, dict) and caption.get("id"):
                refs.append(str(caption["id"]))
        return list(dict.fromkeys(ref for ref in refs if ref))
