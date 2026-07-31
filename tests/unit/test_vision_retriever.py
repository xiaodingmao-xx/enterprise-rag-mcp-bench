"""Vision retrieval and tri-route fusion behavior."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from src.core.query_engine.fusion import RRFFusion
from src.core.query_engine.hybrid_search import HybridSearch, HybridSearchConfig
from src.core.query_engine.vision_retriever import VisionRetriever
from src.core.types import RetrievalResult
from src.libs.embedding.multimodal import VisionEmbeddingResult
from src.security.context import RequestContext


class FakeJointEmbedding:
    def __init__(self) -> None:
        self.text_inputs: list[str] = []
        self.image_inputs: list[str] = []

    def embed_text(self, text: str) -> VisionEmbeddingResult:
        self.text_inputs.append(text)
        return VisionEmbeddingResult([1.0, 0.0], "joint", 2)

    def embed_image(self, image_path: str) -> VisionEmbeddingResult:
        self.image_inputs.append(image_path)
        return VisionEmbeddingResult([0.0, 1.0], "joint", 2)


class FakeVisionStore:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        self.queries: list[dict[str, Any]] = []

    def query(self, **kwargs: Any) -> list[dict[str, Any]]:
        self.queries.append(kwargs)
        return self.records


class StaticDense:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results

    def retrieve(self, **_: Any) -> list[RetrievalResult]:
        return self.results


class StaticSparse:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results

    def retrieve(self, **_: Any) -> list[RetrievalResult]:
        return self.results


class StaticVision:
    def __init__(
        self,
        results: list[RetrievalResult],
        *,
        error: Exception | None = None,
    ) -> None:
        self.results = results
        self.error = error

    def retrieve(self, **_: Any) -> list[RetrievalResult]:
        if self.error:
            raise self.error
        return self.results


def _settings(*, enabled: bool) -> Any:
    return SimpleNamespace(
        vision_embedding=SimpleNamespace(
            enabled=enabled,
            retrieval_top_k=12,
            retrieval_weight=0.5,
        )
    )


def _result(
    chunk_id: str,
    *,
    modality: str = "text",
    tenant_id: str = "tenant-a",
) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        score=0.9,
        text=chunk_id,
        metadata={
            "source_path": "manual.pdf",
            "tenant_id": tenant_id,
            "modality": modality,
        },
    )


def test_vision_retriever_text_and_image_queries_share_result_contract() -> None:
    embedding = FakeJointEmbedding()
    store = FakeVisionStore(
        [
            {
                "id": "img-1",
                "score": 0.92,
                "text": "architecture diagram",
                "metadata": {
                    "image_id": "img-1",
                    "source_path": "manual.pdf",
                    "tenant_id": "tenant-a",
                    "modality": "image",
                },
            }
        ]
    )
    retriever = VisionRetriever(
        collection="manuals",
        embedding=embedding,
        vector_store=store,
        default_top_k=12,
    )
    context = RequestContext.local_dev(tenant_id="tenant-a")

    text_results = retriever.retrieve(
        query_text="架构图",
        top_k=3,
        request_context=context,
    )
    image_results = retriever.retrieve_by_image(
        image_path="query.png",
        top_k=4,
        request_context=context,
    )

    assert embedding.text_inputs == ["架构图"]
    assert embedding.image_inputs == ["query.png"]
    assert store.queries[0]["vector"] == [1.0, 0.0]
    assert store.queries[0]["filters"] == {"tenant_id": "tenant-a"}
    assert store.queries[1]["vector"] == [0.0, 1.0]
    assert text_results[0].metadata["modality"] == "image"
    assert image_results[0].retrieval_route == "vision"


def test_vision_retriever_applies_acl_post_filter() -> None:
    store = FakeVisionStore(
        [
            {
                "id": "allowed",
                "score": 0.9,
                "text": "allowed",
                "metadata": {
                    "tenant_id": "tenant-a",
                    "owner_id": "user-a",
                    "acl_visibility": "private",
                },
            },
            {
                "id": "denied",
                "score": 0.8,
                "text": "denied",
                "metadata": {
                    "tenant_id": "tenant-a",
                    "owner_id": "user-b",
                    "acl_visibility": "private",
                },
            },
        ]
    )
    retriever = VisionRetriever(
        collection="manuals",
        embedding=FakeJointEmbedding(),
        vector_store=store,
    )
    context = RequestContext(
        tenant_id="tenant-a",
        user_id="user-a",
        roles=(),
        auth_source="jwt",
        authenticated=True,
    )

    results = retriever.retrieve("private diagram", request_context=context)

    assert [result.chunk_id for result in results] == ["allowed"]


def test_hybrid_search_fuses_dense_sparse_and_weighted_vision_routes() -> None:
    hybrid = HybridSearch(
        dense_retriever=StaticDense([_result("dense")]),
        sparse_retriever=StaticSparse([_result("sparse")]),
        vision_retriever=StaticVision([_result("image", modality="image")]),
        fusion=RRFFusion(k=60),
        config=HybridSearchConfig(
            dense_top_k=5,
            sparse_top_k=5,
            vision_top_k=5,
            fusion_top_k=5,
            enable_vision=True,
            vision_weight=2.0,
            parallel_retrieval=False,
        ),
    )

    details = hybrid.search("architecture", return_details=True)

    assert [item.chunk_id for item in details.results] == ["image", "dense", "sparse"]
    assert details.vision_results is not None
    assert details.vision_results[0].metadata["modality"] == "image"
    assert details.vision_error is None


def test_vision_failure_degrades_to_existing_hybrid_routes() -> None:
    hybrid = HybridSearch(
        dense_retriever=StaticDense([_result("dense")]),
        sparse_retriever=StaticSparse([_result("sparse")]),
        vision_retriever=StaticVision([], error=RuntimeError("vision unavailable")),
        fusion=RRFFusion(k=60),
        config=HybridSearchConfig(
            enable_vision=True,
            parallel_retrieval=False,
        ),
    )

    details = hybrid.search("architecture", return_details=True)

    assert {item.chunk_id for item in details.results} == {"dense", "sparse"}
    assert "vision unavailable" in str(details.vision_error)


def test_disabled_vision_retriever_has_zero_setup_cost() -> None:
    def forbidden(*_: Any, **__: Any) -> Any:
        raise AssertionError("disabled vision retrieval must not create dependencies")

    assert (
        VisionRetriever.from_settings(
            _settings(enabled=False),
            collection="manuals",
            provider_factory=forbidden,
            store_factory=forbidden,
        )
        is None
    )
