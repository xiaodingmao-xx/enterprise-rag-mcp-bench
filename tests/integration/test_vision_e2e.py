"""Credentialed DashScope smoke tests; excluded from default offline runs."""

from __future__ import annotations

import asyncio
import math
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.query_engine.vision_retriever import VisionRetriever
from src.libs.embedding.multimodal.dashscope_vision_embedding import (
    DashScopeVisionEmbedding,
)
from src.mcp_server.tools.search_by_image import SearchByImageTool
from src.security.context import RequestContext

pytestmark = pytest.mark.llm


class _MemoryVectorStore:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def query(
        self,
        vector: list[float],
        top_k: int,
        **_: Any,
    ) -> list[dict[str, Any]]:
        def cosine(record: dict[str, Any]) -> float:
            candidate = record["vector"]
            numerator = sum(a * b for a, b in zip(vector, candidate))
            denominator = math.sqrt(
                sum(value * value for value in vector)
                * sum(value * value for value in candidate)
            )
            return numerator / denominator

        return [
            {
                "id": item["id"],
                "score": cosine(item),
                "metadata": item["metadata"],
                "text": item["metadata"].get("caption", ""),
            }
            for item in sorted(self.records, key=cosine, reverse=True)[:top_k]
        ]


class _FixtureImageStorage:
    def __init__(self, image_path: Path) -> None:
        self.image_path = image_path

    def get_image_path(self, image_id: str) -> str | None:
        return str(self.image_path) if image_id == "pipeline-image" else None


@pytest.mark.skipif(
    not os.environ.get("DASHSCOPE_API_KEY"),
    reason="DASHSCOPE_API_KEY is required for the credentialed smoke test",
)
def test_dashscope_search_by_image_returns_the_indexed_fixture(tmp_path: Path) -> None:
    fixture = Path("tests/fixtures/multimodal/multimodal_rag_pipeline.png").resolve()
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    query_image = upload_dir / fixture.name
    shutil.copyfile(fixture, query_image)
    settings = SimpleNamespace(
        vision_embedding=SimpleNamespace(
            enabled=True,
            model="multimodal-embedding-v1",
            timeout_seconds=30,
            max_retries=2,
            base_url=(
                "https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
                "multimodal-embedding/multimodal-embedding"
            ),
            api_key=None,
            max_image_bytes=3 * 1024 * 1024,
        ),
        ingestion=SimpleNamespace(task_queue={"upload_dir": str(upload_dir)}),
        vector_store=SimpleNamespace(collection_name="golden_eval"),
    )
    embedding = DashScopeVisionEmbedding(settings)
    indexed = embedding.embed_image(str(fixture))
    store = _MemoryVectorStore(
        [
            {
                "id": "pipeline-image",
                "vector": indexed.vector,
                "metadata": {
                    "image_id": "pipeline-image",
                    "tenant_id": "tenant-e2e",
                    "source_path": str(fixture),
                    "caption": "multimodal RAG pipeline",
                },
            }
        ]
    )
    retriever = VisionRetriever(
        collection="golden_eval",
        embedding=embedding,
        vector_store=store,
    )
    tool = SearchByImageTool(
        settings=settings,
        vision_retriever=retriever,
        image_storage=_FixtureImageStorage(fixture),
    )

    response = asyncio.run(
        tool.execute(
            image=str(query_image),
            mode="images",
            context=RequestContext(
                tenant_id="tenant-e2e",
                user_id="e2e-user",
                authenticated=True,
                auth_source="test",
            ),
        )
    )

    assert response.metadata["vision_result_count"] == 1
    assert response.image_contents
