from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.libs.model_routing import ProviderCallError


class _EmbeddingItem:
    def __init__(self, embedding: list[float]) -> None:
        self.embedding = embedding


class _RecordingEmbeddings:
    def __init__(self, vectors: list[list[float]]) -> None:
        self._vectors = vectors
        self.requests: list[dict[str, object]] = []

    def create(self, **request: object) -> SimpleNamespace:
        self.requests.append(request)
        batch = request["input"]
        assert isinstance(batch, list)
        return SimpleNamespace(
            data=[
                _EmbeddingItem(self._vectors[index % len(self._vectors)])
                for index in range(len(batch))
            ]
        )


class _RecordingClient:
    def __init__(self, vectors: list[list[float]]) -> None:
        self.embeddings = _RecordingEmbeddings(vectors)


def test_qwen_embedding_sends_dimension_and_text_type() -> None:
    from src.libs.embedding.bailian_text_embedding import BailianTextEmbedding

    client = _RecordingClient([[1.0, 0.0]])
    provider = BailianTextEmbedding(
        model="qwen3.7-text-embedding",
        api_key="test-key",
        dimensions=1024,
        client=client,
    )

    assert provider.embed(["query"], text_type="query") == [[1.0, 0.0]]
    assert client.embeddings.requests == [
        {
            "model": "qwen3.7-text-embedding",
            "input": ["query"],
            "dimensions": 1024,
            "encoding_format": "float",
            "extra_body": {"text_type": "query"},
        }
    ]


def test_qwen_embedding_splits_batches_at_twenty_items() -> None:
    from src.libs.embedding.bailian_text_embedding import BailianTextEmbedding

    client = _RecordingClient([[1.0]])
    provider = BailianTextEmbedding(
        model="qwen3.7-text-embedding",
        api_key="test-key",
        dimensions=256,
        client=client,
    )

    assert len(provider.embed([f"text-{index}" for index in range(21)])) == 21
    assert [len(request["input"]) for request in client.embeddings.requests] == [20, 1]


@pytest.mark.parametrize("dimensions", [0, 255, 257, 3072])
def test_qwen_embedding_rejects_unsupported_dimensions(dimensions: int) -> None:
    from src.libs.embedding.bailian_text_embedding import BailianTextEmbedding

    with pytest.raises(ValueError, match="dimensions"):
        BailianTextEmbedding(
            model="qwen3.7-text-embedding",
            api_key="test-key",
            dimensions=dimensions,
            client=_RecordingClient([[1.0]]),
        )


def test_qwen_embedding_preserves_structured_provider_error() -> None:
    from src.libs.embedding.bailian_text_embedding import BailianTextEmbedding

    class ProviderFailureError(Exception):
        status_code = 403
        response = SimpleNamespace(
            json=lambda: {"error": {"code": "AllocationQuota.FreeTierOnly"}}
        )

    class FailingEmbeddings:
        def create(self, **request: object) -> None:
            del request
            raise ProviderFailureError("request body and secret-key must remain hidden")

    provider = BailianTextEmbedding(
        model="qwen3.7-text-embedding",
        api_key="secret-key",
        dimensions=1024,
        client=SimpleNamespace(embeddings=FailingEmbeddings()),
    )

    with pytest.raises(ProviderCallError) as error:
        provider.embed(["private document"])

    assert error.value.status_code == 403
    assert error.value.error_code == "AllocationQuota.FreeTierOnly"
    assert "secret-key" not in str(error.value)
    assert "private document" not in str(error.value)
