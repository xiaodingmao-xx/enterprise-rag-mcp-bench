from types import SimpleNamespace

import numpy as np

from src.libs.embedding.multimodal.colpali_page_embedding import (
    ColPaliPageEmbedding,
)
from src.libs.embedding.multimodal.page_embedding_factory import PageEmbeddingFactory


class FakeBatch(dict):
    def to(self, device):
        self["device"] = device
        return self


class FakeProcessor:
    def process_images(self, images):
        assert len(images) == 2
        return FakeBatch(kind="images")

    def process_queries(self, queries):
        assert queries == ["find the chart"]
        return FakeBatch(kind="query")


class FakeOutput:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def float(self):
        return self

    def numpy(self):
        return np.asarray(self.values, dtype=np.float32)


class FakeModel:
    def __init__(self):
        self.calls = []

    def __call__(self, **batch):
        self.calls.append(batch)
        if batch["kind"] == "query":
            return FakeOutput([[[1.0, 0.0], [0.0, 1.0]]])
        return FakeOutput(
            [
                [[1.0, 0.0], [0.0, 1.0]],
                [[0.5, 0.5], [0.2, 0.8]],
            ]
        )


def _settings(enabled=True):
    return SimpleNamespace(
        page_retrieval=SimpleNamespace(
            enabled=enabled,
            provider="colpali",
            model="vidore/colqwen2.5-v0.2",
            device="cpu",
            batch_size=2,
        )
    )


def test_colpali_embeds_page_images_and_query_with_injected_runtime(tmp_path):
    from PIL import Image

    paths = []
    for index in range(2):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (10, 10), color=(index * 10, 0, 0)).save(path)
        paths.append(str(path))

    provider = ColPaliPageEmbedding(
        _settings(),
        model=FakeModel(),
        processor=FakeProcessor(),
    )
    pages = provider.embed_images_batch(paths)
    query = provider.embed_query("find the chart")

    assert len(pages) == 2
    assert pages[0].vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert query.vectors == [[1.0, 0.0], [0.0, 1.0]]
    assert pages[0].model == "vidore/colqwen2.5-v0.2"


def test_page_embedding_factory_returns_none_when_disabled():
    assert PageEmbeddingFactory.create(_settings(enabled=False)) is None


def test_colpali_available_reports_missing_optional_runtime(monkeypatch):
    monkeypatch.setattr(
        "src.libs.embedding.multimodal.colpali_page_embedding.importlib.util.find_spec",
        lambda name: None,
    )
    assert ColPaliPageEmbedding.available() is False
