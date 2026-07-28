from types import SimpleNamespace

import pytest

from src.libs.vector_store.lancedb_store import LanceDBStore


def _settings(path):
    return SimpleNamespace(
        vector_store=SimpleNamespace(
            provider="lancedb",
            collection_name="documents",
            persist_directory=str(path),
        ),
        page_retrieval=SimpleNamespace(storage_path=str(path)),
    )


def test_lancedb_store_satisfies_standard_vector_contract(tmp_path):
    store = LanceDBStore(_settings(tmp_path))
    store.upsert(
        [
            {
                "id": "a",
                "vector": [1.0, 0.0],
                "metadata": {"text": "alpha", "tenant_id": "tenant-a"},
            },
            {
                "id": "b",
                "vector": [0.0, 1.0],
                "metadata": {"text": "beta", "tenant_id": "tenant-b"},
            },
        ]
    )

    result = store.query([0.9, 0.1], top_k=1)
    assert result[0]["id"] == "a"
    assert store.get_by_ids(["b", "missing"]) == [
        {
            "id": "b",
            "text": "beta",
            "metadata": {"text": "beta", "tenant_id": "tenant-b"},
        },
        {},
    ]

    store.delete(["a"])
    assert store.get_by_ids(["a"]) == [{}]


def test_lancedb_page_vectors_use_late_interaction_maxsim(tmp_path):
    store = LanceDBStore(_settings(tmp_path), collection_name="page_vectors")
    store.upsert_page_vectors(
        [
            {
                "id": "doc-1:1",
                "doc_id": "doc-1",
                "page": 1,
                "vectors": [[1.0, 0.0], [0.0, 1.0]],
                "metadata": {
                    "source": "one.pdf",
                    "tenant_id": "tenant-a",
                    "image_path": "one-1.png",
                },
            },
            {
                "id": "doc-2:1",
                "doc_id": "doc-2",
                "page": 1,
                "vectors": [[0.8, 0.2], [0.8, 0.2]],
                "metadata": {
                    "source": "two.pdf",
                    "tenant_id": "tenant-a",
                    "image_path": "two-1.png",
                },
            },
        ]
    )

    results = store.query_pages(
        [[1.0, 0.0], [0.0, 1.0]],
        top_k=2,
        filters={"tenant_id": "tenant-a"},
    )

    assert [item["id"] for item in results] == ["doc-1:1", "doc-2:1"]
    assert results[0]["score"] == pytest.approx(2.0)
    assert results[0]["metadata"]["image_path"] == "one-1.png"


def test_lancedb_page_upsert_is_idempotent(tmp_path):
    store = LanceDBStore(_settings(tmp_path), collection_name="page_vectors")
    page = {
        "id": "doc-1:1",
        "doc_id": "doc-1",
        "page": 1,
        "vectors": [[1.0, 0.0], [0.0, 1.0]],
        "metadata": {"tenant_id": "tenant-a"},
    }
    store.upsert_page_vectors([page])
    store.upsert_page_vectors([page])

    assert store.count_page_patches() == 2
