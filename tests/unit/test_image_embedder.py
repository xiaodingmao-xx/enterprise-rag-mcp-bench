"""Offline contracts for indexing registered images into a vision collection."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.types import Chunk
from src.ingestion.embedding.vision_embedding_cache import (
    SQLiteVisionEmbeddingCache,
)
from src.ingestion.transform.image_embedder import ImageEmbedder
from src.libs.embedding.multimodal import VisionEmbeddingResult


class FakeImageStorage:
    def __init__(self, images: list[dict[str, Any]]) -> None:
        self.images = images

    def list_images(
        self,
        *,
        collection: str,
        doc_hash: str,
    ) -> list[dict[str, Any]]:
        return self.images


class FakeVisionEmbedding:
    model = "joint-test-model"

    def __init__(self) -> None:
        self.image_calls = 0

    def embed_image(self, image_path: str) -> VisionEmbeddingResult:
        self.image_calls += 1
        if image_path.endswith("broken.png"):
            raise RuntimeError("bad image")
        value = 1.0 if image_path.endswith("diagram.png") else 2.0
        return VisionEmbeddingResult([value, 0.0], self.model, 2)


class RecordingStore:
    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def upsert(self, records: list[dict[str, Any]], **_: Any) -> None:
        self.records.extend(records)


class RecordingTrace:
    def __init__(self) -> None:
        self.stages: dict[str, dict[str, Any]] = {}

    def record_stage(
        self,
        name: str,
        data: dict[str, Any],
        **_: Any,
    ) -> None:
        self.stages[name] = data


class FailingCache:
    def __init__(self, *, operation: str) -> None:
        self.operation = operation

    def get(self, *_: Any, **__: Any) -> None:
        if self.operation == "get":
            raise OSError("cache read failed")
        return None

    def set(self, *_: Any, **__: Any) -> None:
        if self.operation == "set":
            raise OSError("cache write failed")


def _settings(
    *,
    enabled: bool,
    cache_enabled: bool = True,
    cache_path: str = "./data/db/vision_embedding_cache.db",
) -> Any:
    return SimpleNamespace(
        vision_embedding=SimpleNamespace(
            enabled=enabled,
            provider="dashscope",
            model="joint-test-model",
            dimensions=2,
            cache_enabled=cache_enabled,
            cache_path=cache_path,
        ),
    )


def test_disabled_image_embedder_creates_no_provider_or_store() -> None:
    def forbidden(*_: Any, **__: Any) -> Any:
        raise AssertionError("disabled vision embedding must have zero setup cost")

    result = ImageEmbedder.from_settings(
        _settings(enabled=False),
        collection="manuals",
        image_storage=FakeImageStorage([]),
        provider_factory=forbidden,
        store_factory=forbidden,
    )

    assert result is None


def test_cache_initialization_failure_does_not_block_embedder(
    tmp_path: Path,
) -> None:
    result = ImageEmbedder.from_settings(
        _settings(enabled=True, cache_path=str(tmp_path)),
        collection="manuals",
        image_storage=FakeImageStorage([]),
        provider_factory=lambda _: FakeVisionEmbedding(),
        store_factory=lambda *_args, **_kwargs: RecordingStore(),
    )

    assert result is not None
    assert result.cache is None


def test_image_embedder_writes_acl_safe_metadata_to_vision_collection(
    tmp_path: Path,
) -> None:
    diagram = tmp_path / "diagram.png"
    diagram.write_bytes(b"diagram")
    store = RecordingStore()
    embedder = ImageEmbedder(
        collection="manuals",
        image_storage=FakeImageStorage(
            [
                {
                    "image_id": "img-1",
                    "file_path": str(diagram),
                    "page_num": 3,
                }
            ]
        ),
        embedding=FakeVisionEmbedding(),
        vector_store=store,
    )
    chunks = [
        Chunk(
            id="draft-1",
            text="[IMAGE: img-1]",
            metadata={
                "source_path": "manual.pdf",
                "chunk_index": 0,
                "image_ids": ["img-1"],
                "image_captions": [
                    {"id": "img-1", "caption": "A retrieval architecture diagram"}
                ],
            },
        )
    ]

    result = embedder.embed_registered_images(
        doc_hash="doc-hash",
        chunks=chunks,
        chunk_ids=["vector-chunk-1"],
        source_path="manual.pdf",
        tenant_id="tenant-a",
        acl_metadata={
            "document_id": "doc-a",
            "owner_id": "user-a",
            "acl_visibility": "private",
        },
    )

    assert result.indexed == 1
    assert result.failed == 0
    assert store.records == [
        {
            "id": "img-1",
            "vector": [1.0, 0.0],
            "metadata": {
                "image_id": "img-1",
                "source_path": "manual.pdf",
                "page_number": 3,
                "chunk_id": "vector-chunk-1",
                "tenant_id": "tenant-a",
                "document_id": "doc-a",
                "owner_id": "user-a",
                "acl_visibility": "private",
                "caption": "A retrieval architecture diagram",
                "modality": "image",
                "model": "joint-test-model",
                "text": "A retrieval architecture diagram",
            },
        }
    ]


def test_identical_image_bytes_reuse_cached_embedding(tmp_path: Path) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    first.write_bytes(b"identical")
    second.write_bytes(b"identical")
    provider = FakeVisionEmbedding()
    store = RecordingStore()
    embedder = ImageEmbedder(
        collection="manuals",
        image_storage=FakeImageStorage(
            [
                {"image_id": "img-1", "file_path": str(first), "page_num": 1},
                {"image_id": "img-2", "file_path": str(second), "page_num": 2},
            ]
        ),
        embedding=provider,
        vector_store=store,
        cache=SQLiteVisionEmbeddingCache(tmp_path / "vision.db"),
        cache_provider="dashscope",
        cache_model="joint-test-model",
        cache_dimensions=2,
    )

    result = embedder.embed_registered_images(
        doc_hash="doc-hash",
        chunks=[],
        chunk_ids=[],
        source_path="manual.pdf",
        tenant_id="tenant-a",
    )

    assert result.indexed == 2
    assert [record["vector"] for record in store.records] == [
        [2.0, 0.0],
        [2.0, 0.0],
    ]
    assert provider.image_calls == 1


@pytest.mark.parametrize("operation", ["get", "set"])
def test_cache_failure_falls_back_without_losing_image(
    tmp_path: Path,
    operation: str,
) -> None:
    image = tmp_path / "diagram.png"
    image.write_bytes(b"diagram")
    provider = FakeVisionEmbedding()
    store = RecordingStore()
    embedder = ImageEmbedder(
        collection="manuals",
        image_storage=FakeImageStorage(
            [{"image_id": "img-1", "file_path": str(image), "page_num": 1}]
        ),
        embedding=provider,
        vector_store=store,
        cache=FailingCache(operation=operation),
        cache_provider="dashscope",
        cache_model="joint-test-model",
        cache_dimensions=2,
    )

    result = embedder.embed_registered_images(
        doc_hash="doc-hash",
        chunks=[],
        chunk_ids=[],
        source_path="manual.pdf",
        tenant_id="tenant-a",
    )

    assert result.indexed == 1
    assert result.failed == 0
    assert store.records[0]["vector"] == [1.0, 0.0]


def test_single_image_failure_is_skipped_and_counted_in_trace(
    tmp_path: Path,
) -> None:
    good = tmp_path / "good.png"
    broken = tmp_path / "broken.png"
    good.write_bytes(b"good")
    broken.write_bytes(b"broken")
    trace = RecordingTrace()
    store = RecordingStore()
    embedder = ImageEmbedder(
        collection="manuals",
        image_storage=FakeImageStorage(
            [
                {"image_id": "good", "file_path": str(good), "page_num": 1},
                {"image_id": "broken", "file_path": str(broken), "page_num": 2},
            ]
        ),
        embedding=FakeVisionEmbedding(),
        vector_store=store,
    )

    result = embedder.embed_registered_images(
        doc_hash="doc-hash",
        chunks=[],
        chunk_ids=[],
        source_path="manual.pdf",
        tenant_id="tenant-a",
        trace=trace,
    )

    assert result.indexed == 1
    assert result.failed == 1
    assert [record["id"] for record in store.records] == ["good"]
    assert trace.stages["vision_embedding"] == {
        "enabled": True,
        "collection": "manuals__vision",
        "discovered": 2,
        "indexed": 1,
        "failed": 1,
    }


def test_video_frame_metadata_is_preserved_in_vision_index(tmp_path: Path) -> None:
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"frame")
    store = RecordingStore()
    embedder = ImageEmbedder(
        collection="videos",
        image_storage=FakeImageStorage(
            [{"image_id": "frame-1", "file_path": str(frame), "page_num": 0}]
        ),
        embedding=FakeVisionEmbedding(),
        vector_store=store,
    )
    chunks = [
        Chunk(
            id="chunk",
            text="[IMAGE: frame-1]",
            metadata={
                "source_path": "demo.mp4",
                "image_ids": ["frame-1"],
                "images": [
                    {
                        "id": "frame-1",
                        "video_source": "demo.mp4",
                        "timestamp_ms": 5000,
                        "start_ms": 5000,
                        "end_ms": 5000,
                        "shot_id": 1,
                        "modality": "video_frame",
                    }
                ],
            },
        )
    ]

    embedder.embed_registered_images(
        doc_hash="video-hash",
        chunks=chunks,
        chunk_ids=["vector-chunk"],
        source_path="demo.mp4",
        tenant_id="tenant-a",
    )

    metadata = store.records[0]["metadata"]
    assert metadata["video_source"] == "demo.mp4"
    assert metadata["timestamp_ms"] == 5000
    assert metadata["shot_id"] == 1
    assert metadata["modality"] == "video_frame"
