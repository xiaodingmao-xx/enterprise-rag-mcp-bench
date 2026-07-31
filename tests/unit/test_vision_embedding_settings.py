"""Settings contracts for joint text-image embeddings."""

from __future__ import annotations

from typing import Any

from src.core.settings import Settings


def _base_settings() -> dict[str, Any]:
    return {
        "llm": {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "temperature": 0.0,
            "max_tokens": 1024,
        },
        "embedding": {
            "provider": "openai",
            "model": "text-embedding-3-small",
            "dimensions": 1536,
        },
        "vector_store": {
            "provider": "chroma",
            "persist_directory": "./data/db/chroma",
            "collection_name": "knowledge_hub",
        },
        "retrieval": {
            "dense_top_k": 20,
            "sparse_top_k": 20,
            "fusion_top_k": 10,
            "rrf_k": 60,
        },
        "rerank": {
            "enabled": False,
            "provider": "none",
            "model": "none",
            "top_k": 5,
        },
        "evaluation": {
            "enabled": False,
            "provider": "custom",
            "metrics": ["hit_rate"],
        },
        "observability": {
            "log_level": "INFO",
            "trace_enabled": False,
            "trace_file": "./logs/traces.jsonl",
            "structured_logging": True,
        },
    }


def test_vision_embedding_is_disabled_when_section_is_absent() -> None:
    settings = Settings.from_dict(_base_settings())

    assert settings.vision_embedding.enabled is False
    assert settings.vision_embedding.provider == "none"


def test_vision_embedding_settings_parse_provider_limits_and_endpoint() -> None:
    data = _base_settings()
    data["vision_embedding"] = {
        "enabled": True,
        "provider": "dashscope",
        "model": "multimodal-embedding-v1",
        "dimensions": 1024,
        "batch_size": 8,
        "timeout_seconds": 12.5,
        "max_retries": 3,
        "retrieval_top_k": 14,
        "retrieval_weight": 0.75,
        "base_url": "https://dashscope.example/api/v1/multimodal",
    }

    settings = Settings.from_dict(data)

    assert settings.vision_embedding.enabled is True
    assert settings.vision_embedding.provider == "dashscope"
    assert settings.vision_embedding.model == "multimodal-embedding-v1"
    assert settings.vision_embedding.dimensions == 1024
    assert settings.vision_embedding.batch_size == 8
    assert settings.vision_embedding.timeout_seconds == 12.5
    assert settings.vision_embedding.max_retries == 3
    assert settings.vision_embedding.retrieval_top_k == 14
    assert settings.vision_embedding.retrieval_weight == 0.75
    assert settings.vision_embedding.base_url == (
        "https://dashscope.example/api/v1/multimodal"
    )
