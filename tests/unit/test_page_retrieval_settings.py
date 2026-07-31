from __future__ import annotations

from src.core.settings import Settings
from tests.unit.test_vision_embedding_settings import _base_settings


def test_page_retrieval_is_disabled_when_section_is_absent() -> None:
    settings = Settings.from_dict(_base_settings())

    assert settings.page_retrieval.enabled is False
    assert settings.page_retrieval.provider == "colpali"
    assert settings.page_retrieval.device == "cpu"


def test_page_retrieval_parses_storage_and_runtime_limits() -> None:
    data = _base_settings()
    data["page_retrieval"] = {
        "enabled": True,
        "provider": "colpali",
        "model": "vidore/colqwen2.5-v0.2",
        "device": "cuda:0",
        "dtype": "bfloat16",
        "dpi": 180,
        "batch_size": 2,
        "top_k": 7,
        "max_pages": 12,
        "storage_path": "./data/db/lancedb-test",
        "page_image_dir": "./data/db/page-images-test",
    }

    settings = Settings.from_dict(data)

    assert settings.page_retrieval.enabled is True
    assert settings.page_retrieval.model == "vidore/colqwen2.5-v0.2"
    assert settings.page_retrieval.device == "cuda:0"
    assert settings.page_retrieval.dtype == "bfloat16"
    assert settings.page_retrieval.dpi == 180
    assert settings.page_retrieval.batch_size == 2
    assert settings.page_retrieval.top_k == 7
    assert settings.page_retrieval.max_pages == 12
    assert settings.page_retrieval.storage_path.endswith("lancedb-test")
    assert settings.page_retrieval.page_image_dir.endswith("page-images-test")
