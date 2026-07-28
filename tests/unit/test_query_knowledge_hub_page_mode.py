import asyncio
from types import SimpleNamespace

from src.core.types import RetrievalResult
from src.mcp_server.tools.query_knowledge_hub import (
    TOOL_INPUT_SCHEMA,
    QueryKnowledgeHubConfig,
    QueryKnowledgeHubTool,
)


class FakePageRetriever:
    def __init__(self):
        self.calls = []

    def retrieve(self, query, top_k, request_context):
        self.calls.append((query, top_k, request_context))
        return [
            RetrievalResult(
                chunk_id="doc:2",
                score=1.5,
                text="PDF page 2",
                metadata={
                    "source_path": "report.pdf",
                    "page_number": 2,
                    "modality": "page",
                    "tenant_id": request_context.tenant_id,
                    "images": [
                        {"id": "doc:2", "path": "page-2.png", "page": 2}
                    ],
                },
                retrieval_route="page",
            )
        ]


def _settings():
    return SimpleNamespace(
        embedding=SimpleNamespace(provider="fake", model="fake"),
        rerank=SimpleNamespace(enabled=False, provider="none", model="none", top_k=5),
        page_retrieval=SimpleNamespace(enabled=True),
        performance=SimpleNamespace(query_cache=SimpleNamespace(enabled=False)),
    )


def test_page_mode_is_declared_in_mcp_schema():
    assert "page" in TOOL_INPUT_SCHEMA["properties"]["mode"]["enum"]


def test_query_tool_routes_page_mode_to_page_retriever():
    page_retriever = FakePageRetriever()
    tool = QueryKnowledgeHubTool(
        settings=_settings(),
        config=QueryKnowledgeHubConfig(enable_rerank=False),
        page_retriever=page_retriever,
    )

    response = asyncio.run(
        tool.execute(
            "find architecture diagram",
            top_k=2,
            collection="docs",
            mode="page",
        )
    )

    assert len(page_retriever.calls) == 1
    assert response.metadata["mode"] == "page"
    assert response.metadata["result_count"] == 1
    assert response.citations[0].page == 2


def test_context_response_includes_timestamped_video_segments():
    tool = QueryKnowledgeHubTool(
        settings=_settings(),
        config=QueryKnowledgeHubConfig(enable_rerank=False),
    )
    result = RetrievalResult(
        chunk_id="video-hit",
        score=0.9,
        text="architecture diagram",
        metadata={
            "source_path": "demo.mp4",
            "video_source": "demo.mp4",
            "start_ms": 4000,
            "end_ms": 9000,
            "modality": "video_transcript",
        },
    )

    response = tool._build_contexts_response(
        results=[result],
        query="diagram",
        collection="videos",
        include_sources=True,
        include_citations=True,
        trace=None,
    )

    assert response.metadata["video_segments"] == [
        {
            "video_source": "demo.mp4",
            "start_ms": 3500,
            "end_ms": 9500,
            "evidence_ids": ["video-hit"],
            "representative_image": None,
        }
    ]
