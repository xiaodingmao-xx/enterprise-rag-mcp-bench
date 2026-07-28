"""MCP image-search boundary tests with no network or model calls."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.types import RetrievalResult
from src.mcp_server.protocol_handler import ProtocolHandler, _register_default_tools
from src.mcp_server.tools.search_by_image import SearchByImageTool
from src.security.context import RequestContext


class FakeVisionRetriever:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results
        self.paths: list[str] = []

    def retrieve_by_image(self, image_path: str, **_: Any) -> list[RetrievalResult]:
        assert Path(image_path).is_file()
        self.paths.append(image_path)
        return self.results


class FakePrimaryStore:
    def get_by_ids(self, ids: list[str], **_: Any) -> list[dict[str, Any]]:
        assert ids == ["chunk-1"]
        return [
            {
                "id": "chunk-1",
                "text": "The associated architecture explanation.",
                "metadata": {
                    "tenant_id": "tenant-a",
                    "source_path": "manual.pdf",
                    "page_number": 3,
                },
            }
        ]


class FakeImageStorage:
    def __init__(self, image_path: Path) -> None:
        self.image_path = image_path

    def get_image_path(self, image_id: str) -> str | None:
        return str(self.image_path) if image_id == "img-1" else None


def _settings(upload_dir: Path) -> Any:
    return SimpleNamespace(
        ingestion=SimpleNamespace(task_queue={"upload_dir": str(upload_dir)}),
        vector_store=SimpleNamespace(collection_name="manuals"),
        vision_embedding=SimpleNamespace(enabled=True),
    )


def _context() -> RequestContext:
    return RequestContext(
        tenant_id="tenant-a",
        user_id="user-a",
        authenticated=True,
        auth_source="jwt",
    )


def _vision_result() -> RetrievalResult:
    return RetrievalResult(
        chunk_id="img-1",
        score=0.95,
        text="A retrieval architecture diagram",
        metadata={
            "image_id": "img-1",
            "chunk_id": "chunk-1",
            "tenant_id": "tenant-a",
            "source_path": "manual.pdf",
            "page_number": 3,
            "modality": "image",
        },
        retrieval_route="vision",
    )


def test_search_by_image_rejects_server_paths_outside_upload_root(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    secret = tmp_path / "settings.yaml"
    secret.write_text("api_key: secret", encoding="utf-8")
    tool = SearchByImageTool(
        settings=_settings(upload_dir),
        vision_retriever=FakeVisionRetriever([]),
        primary_store=FakePrimaryStore(),
        image_storage=FakeImageStorage(secret),
    )

    with pytest.raises(ValueError, match="upload"):
        asyncio.run(tool.execute(image=str(secret), context=_context()))


def test_search_by_image_returns_associated_text_and_image_content(
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    query_image = upload_dir / "query.png"
    query_image.write_bytes(b"query")
    matched_image = tmp_path / "matched.png"
    matched_image.write_bytes(b"\x89PNG\r\n\x1a\nmatched")
    tool = SearchByImageTool(
        settings=_settings(upload_dir),
        vision_retriever=FakeVisionRetriever([_vision_result()]),
        primary_store=FakePrimaryStore(),
        image_storage=FakeImageStorage(matched_image),
    )

    response = asyncio.run(
        tool.execute(
            image=str(query_image),
            top_k=3,
            collection="manuals",
            mode="multimodal",
            context=_context(),
        )
    )

    assert "associated architecture explanation" in response.content.lower()
    assert response.metadata["query_modality"] == "image"
    assert response.metadata["vision_result_count"] == 1
    assert len(response.image_contents) == 1


def test_base64_query_image_is_staged_then_removed(tmp_path: Path) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    matched_image = tmp_path / "matched.png"
    matched_image.write_bytes(b"\x89PNG\r\n\x1a\nmatched")
    retriever = FakeVisionRetriever([_vision_result()])
    tool = SearchByImageTool(
        settings=_settings(upload_dir),
        vision_retriever=retriever,
        primary_store=FakePrimaryStore(),
        image_storage=FakeImageStorage(matched_image),
    )
    encoded = base64.b64encode(b"\x89PNG\r\n\x1a\nquery").decode("ascii")

    asyncio.run(
        tool.execute(
            image=f"data:image/png;base64,{encoded}",
            mode="images",
            context=_context(),
        )
    )

    assert len(retriever.paths) == 1
    assert not Path(retriever.paths[0]).exists()


def test_default_registry_exposes_bounded_search_by_image_schema() -> None:
    handler = ProtocolHandler("test", "1.0", settings=SimpleNamespace())

    _register_default_tools(handler)

    schema = handler.tools["search_by_image"].input_schema
    assert schema["properties"]["top_k"]["minimum"] == 1
    assert schema["properties"]["top_k"]["maximum"] == 20
    assert schema["properties"]["mode"]["enum"] == ["images", "text", "multimodal"]
