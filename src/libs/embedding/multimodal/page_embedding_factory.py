"""Factory for late-interaction page embedding providers."""

from __future__ import annotations

from typing import Any

from src.libs.embedding.multimodal.base_page_embedding import BasePageEmbedding


class PageEmbeddingFactory:
    """Create page embedding providers only when page retrieval is enabled."""

    _PROVIDERS: dict[str, type[BasePageEmbedding]] = {}

    @classmethod
    def register_provider(
        cls,
        name: str,
        provider_class: type[BasePageEmbedding],
    ) -> None:
        if not issubclass(provider_class, BasePageEmbedding):
            raise ValueError(
                f"Provider class {provider_class.__name__} must inherit "
                "from BasePageEmbedding"
            )
        cls._PROVIDERS[name.lower()] = provider_class

    @classmethod
    def create(cls, settings: Any, **kwargs: Any) -> BasePageEmbedding | None:
        config = settings.page_retrieval
        if not config.enabled or config.provider == "none":
            return None
        provider_name = str(config.provider).lower()
        provider_class = cls._PROVIDERS.get(provider_name)
        if provider_class is None:
            available = ", ".join(sorted(cls._PROVIDERS)) or "none"
            raise ValueError(
                f"Unsupported page embedding provider: '{provider_name}'. "
                f"Available providers: {available}"
            )
        return provider_class(settings=settings, **kwargs)

    @classmethod
    def list_providers(cls) -> list[str]:
        return sorted(cls._PROVIDERS)


def _register_builtin_providers() -> None:
    from src.libs.embedding.multimodal.colpali_page_embedding import (
        ColPaliPageEmbedding,
    )

    PageEmbeddingFactory.register_provider("colpali", ColPaliPageEmbedding)


_register_builtin_providers()
