"""Factory and registry for joint text-image embedding providers."""

from __future__ import annotations

from typing import Any

from src.libs.embedding.multimodal.base_vision_embedding import BaseVisionEmbedding


class VisionEmbeddingFactory:
    """Create the configured joint embedding provider."""

    _PROVIDERS: dict[str, type[BaseVisionEmbedding]] = {}

    @classmethod
    def register_provider(
        cls,
        name: str,
        provider_class: type[BaseVisionEmbedding],
    ) -> None:
        if not issubclass(provider_class, BaseVisionEmbedding):
            raise ValueError(
                f"Provider class {provider_class.__name__} must inherit "
                "from BaseVisionEmbedding"
            )
        cls._PROVIDERS[name.lower()] = provider_class

    @classmethod
    def create(cls, settings: Any, **kwargs: Any) -> BaseVisionEmbedding | None:
        config = settings.vision_embedding
        if not config.enabled or config.provider == "none":
            return None
        provider_name = str(config.provider).lower()
        provider_class = cls._PROVIDERS.get(provider_name)
        if provider_class is None:
            available = ", ".join(sorted(cls._PROVIDERS)) or "none"
            raise ValueError(
                f"Unsupported vision embedding provider: '{provider_name}'. "
                f"Available providers: {available}"
            )
        try:
            return provider_class(settings=settings, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to instantiate vision embedding provider "
                f"'{provider_name}': {exc}"
            ) from exc

    @classmethod
    def list_providers(cls) -> list[str]:
        return sorted(cls._PROVIDERS)


def _register_builtin_providers() -> None:
    from src.libs.embedding.multimodal.dashscope_vision_embedding import (
        DashScopeVisionEmbedding,
    )

    VisionEmbeddingFactory.register_provider(
        "dashscope",
        DashScopeVisionEmbedding,
    )
    from src.libs.embedding.multimodal.local_vision_embedding import (
        LocalVisionEmbedding,
    )

    VisionEmbeddingFactory.register_provider("local", LocalVisionEmbedding)


_register_builtin_providers()
