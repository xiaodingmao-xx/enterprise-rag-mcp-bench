from pathlib import Path
from types import SimpleNamespace

from src.core.query_engine.page_retriever import PageRetriever
from src.ingestion.transform.page_embedder import PageEmbedder
from src.libs.embedding.multimodal.base_page_embedding import PageEmbeddingResult


def _settings(enabled=True):
    return SimpleNamespace(
        page_retrieval=SimpleNamespace(
            enabled=enabled,
            dpi=150,
            max_pages=100,
            top_k=5,
            page_image_dir="./data/db/page_images",
            storage_path="./data/db/lancedb",
        ),
        vector_store=SimpleNamespace(collection_name="docs"),
    )


class FakeRenderer:
    def render(self, path, *, doc_hash):
        return [
            SimpleNamespace(
                page_number=1,
                path=Path("page-1.png"),
                width=100,
                height=200,
            ),
            SimpleNamespace(
                page_number=2,
                path=Path("page-2.png"),
                width=100,
                height=200,
            ),
        ]


class FakeEmbedding:
    model_name = "fake-colpali"

    def embed_images_batch(self, paths):
        assert paths == ["page-1.png", "page-2.png"]
        return [
            PageEmbeddingResult([[1.0, 0.0]], "fake-colpali", 2),
            PageEmbeddingResult([[0.0, 1.0]], "fake-colpali", 2),
        ]

    def embed_query(self, query):
        assert query == "find diagram"
        return PageEmbeddingResult([[1.0, 0.0]], "fake-colpali", 2)


class FakeStore:
    def __init__(self):
        self.pages = []
        self.query_args = None

    def upsert_page_vectors(self, pages):
        self.pages.extend(pages)

    def query_pages(self, vectors, top_k, filters):
        self.query_args = (vectors, top_k, filters)
        return [
            {
                "id": "hash:1",
                "score": 1.8,
                "doc_id": "hash",
                "page": 1,
                "metadata": {
                    "source_path": "source.pdf",
                    "page_number": 1,
                    "tenant_id": "tenant-a",
                    "images": [
                        {"id": "hash:1", "path": "page-1.png", "page": 1}
                    ],
                },
            }
        ]


def test_page_embedder_indexes_page_vectors_with_acl_metadata():
    store = FakeStore()
    embedder = PageEmbedder(
        collection="docs",
        renderer=FakeRenderer(),
        embedding=FakeEmbedding(),
        vector_store=store,
    )

    summary = embedder.embed_pdf(
        pdf_path="source.pdf",
        doc_hash="hash",
        source_path="source.pdf",
        tenant_id="tenant-a",
        acl_metadata={"acl_visibility": "private"},
    )

    assert summary.rendered == 2
    assert summary.indexed == 2
    assert store.pages[0]["vectors"] == [[1.0, 0.0]]
    assert store.pages[0]["metadata"]["tenant_id"] == "tenant-a"
    assert store.pages[0]["metadata"]["modality"] == "page"
    assert store.pages[0]["metadata"]["images"][0]["path"] == "page-1.png"


def test_page_retriever_returns_page_results_and_preserves_screenshot():
    store = FakeStore()
    retriever = PageRetriever(
        collection="docs",
        embedding=FakeEmbedding(),
        vector_store=store,
        default_top_k=5,
    )

    results = retriever.retrieve(
        "find diagram",
        top_k=2,
        filters={"tenant_id": "tenant-a"},
    )

    assert store.query_args == ([[1.0, 0.0]], 2, {"tenant_id": "tenant-a"})
    assert results[0].chunk_id == "hash:1"
    assert results[0].metadata["modality"] == "page"
    assert results[0].page_number == 1
    assert results[0].retrieval_route == "page"


def test_disabled_page_retrieval_does_not_initialize_dependencies():
    def fail(*args, **kwargs):
        raise AssertionError("factory must not be called while disabled")

    assert (
        PageEmbedder.from_settings(
            _settings(enabled=False),
            collection="docs",
            provider_factory=fail,
            store_factory=fail,
        )
        is None
    )
    assert (
        PageRetriever.from_settings(
            _settings(enabled=False),
            collection="docs",
            provider_factory=fail,
            store_factory=fail,
        )
        is None
    )
