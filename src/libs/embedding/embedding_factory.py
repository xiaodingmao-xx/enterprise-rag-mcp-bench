"""Factory for creating Embedding provider instances.

This module implements the Factory Pattern to instantiate the appropriate
Embedding provider based on configuration, enabling configuration-driven selection
of different backends without code changes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from src.libs.embedding.base_embedding import BaseEmbedding

if TYPE_CHECKING:
    from src.core.settings import Settings


class EmbeddingFactory:
    """Factory for creating Embedding provider instances.

    This factory reads the provider configuration from settings and instantiates
    the corresponding Embedding implementation. Supported providers: OpenAI, Azure,
    and more to be added in subsequent tasks.

    Design Principles Applied:
    - Factory Pattern: Centralizes object creation logic.
    - Config-Driven: Provider selection based on settings.yaml.
    - Fail-Fast: Raises clear errors for unknown providers.
    """

    # Registry of supported providers
    _PROVIDERS: dict[str, type[BaseEmbedding]] = {}

    @classmethod
    def register_provider(cls, name: str, provider_class: type[BaseEmbedding]) -> None:
        """Register a new Embedding provider implementation.

        This method allows provider implementations to register themselves
        with the factory, supporting extensibility.

        Args:
            name: The provider identifier (e.g., 'openai', 'azure', 'local').
            provider_class: The BaseEmbedding subclass implementing the provider.

        Raises:
            ValueError: If provider_class doesn't inherit from BaseEmbedding.
        """
        if not issubclass(provider_class, BaseEmbedding):
            raise ValueError(
                f"Provider class {provider_class.__name__} must inherit from BaseEmbedding"
            )
        cls._PROVIDERS[name.lower()] = provider_class

    @classmethod
    def create(cls, settings: Settings, **override_kwargs: Any) -> BaseEmbedding:
        """Create an Embedding instance based on configuration.

        Args:
            settings: The application settings containing Embedding configuration.
            **override_kwargs: Optional parameters to override config values.

        Returns:
            An instance of the configured Embedding provider.

        Raises:
            ValueError: If the configured provider is not supported.
            AttributeError: If required configuration fields are missing.

        Example:
            >>> settings = Settings.load('config/settings.yaml')
            >>> embedding = EmbeddingFactory.create(settings)
            >>> vectors = embedding.embed(["hello world", "test"])
        """
        free_tier = getattr(settings, "bailian_free_tier", None)
        if (
            free_tier is not None
            and getattr(free_tier, "enabled", False) is True
        ):
            text_embedding = getattr(free_tier, "text_embedding", None)
            configured_models = tuple(getattr(text_embedding, "models", ()))
            confirmed_models = tuple(
                model
                for model in configured_models
                if getattr(model, "confirmed_free_tier_only", False)
            )
            if confirmed_models:
                return cls._create_free_tier_embedding(
                    settings,
                    confirmed_models,
                    **override_kwargs,
                )
            from src.libs.embedding.free_tier_embedding import (
                FreeTierConfigurationError,
            )

            raise FreeTierConfigurationError(
                "Free-tier routing requires a confirmed text-embedding model; "
                "paid fallback is disabled"
            )

        # Extract provider name from settings
        try:
            provider_name = settings.embedding.provider.lower()
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.embedding.provider. "
                "Please ensure 'embedding.provider' is specified in settings.yaml"
            ) from e

        # Look up provider class in registry
        provider_class = cls._PROVIDERS.get(provider_name)

        if provider_class is None:
            available = ", ".join(sorted(cls._PROVIDERS.keys())) if cls._PROVIDERS else "none"
            raise ValueError(
                f"Unsupported Embedding provider: '{provider_name}'. "
                f"Available providers: {available}"
            )

        # Instantiate the provider
        # Provider classes should accept settings and optional kwargs
        try:
            return provider_class(settings=settings, **override_kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Failed to instantiate Embedding provider '{provider_name}': {e}"
            ) from e

    @staticmethod
    def _create_free_tier_embedding(
        settings: Settings,
        configured_models: tuple[Any, ...],
        **override_kwargs: Any,
    ) -> BaseEmbedding:
        from src.libs.embedding.bailian_text_embedding import BailianTextEmbedding
        from src.libs.embedding.free_tier_embedding import FreeTierEmbedding
        from src.libs.model_routing import (
            FreeTierCandidate,
            FreeTierCapability,
            FreeTierModelRouter,
            FreeTierStateStore,
        )

        candidates = tuple(
            FreeTierCandidate(
                model=model.model,
                expires_at=model.expires_at,
                confirmed_free_tier_only=model.confirmed_free_tier_only,
                dimensions=model.dimensions,
            )
            for model in configured_models
        )
        dimensions_by_model = {
            model.model: model.dimensions or settings.embedding.dimensions
            for model in configured_models
        }
        configured_dimensions = set(dimensions_by_model.values())
        if len(configured_dimensions) != 1:
            from src.libs.embedding.free_tier_embedding import (
                FreeTierConfigurationError,
            )

            raise FreeTierConfigurationError(
                "Confirmed free-tier embedding models must use the same dimensions"
            )
        dimension = dimensions_by_model[candidates[0].model]
        router = FreeTierModelRouter(
            candidates={FreeTierCapability.TEXT_EMBEDDING: candidates},
            state=FreeTierStateStore(settings.bailian_free_tier.exhausted_state_path),
            now=lambda: datetime.now(timezone.utc),
        )

        def provider_factory(model: str) -> BaseEmbedding:
            return BailianTextEmbedding(
                model=model,
                dimensions=dimensions_by_model[model],
                api_key=settings.bailian_free_tier.api_key,
                base_url=settings.bailian_free_tier.base_url,
                **override_kwargs,
            )

        return FreeTierEmbedding(
            router=router,
            provider_factory=provider_factory,
            dimensions=dimension,
        )

    @classmethod
    def list_providers(cls) -> list[str]:
        """List all registered provider names.

        Returns:
            Sorted list of available provider identifiers.
        """
        return sorted(cls._PROVIDERS.keys())


# Auto-register providers on module import
def _register_builtin_providers() -> None:
    """Register built-in Embedding providers with the factory."""
    try:
        from src.libs.embedding.openai_embedding import OpenAIEmbedding
        EmbeddingFactory.register_provider("openai", OpenAIEmbedding)
    except ImportError:
        pass  # OpenAI provider not available

    try:
        from src.libs.embedding.azure_embedding import AzureEmbedding
        EmbeddingFactory.register_provider("azure", AzureEmbedding)
    except ImportError:
        pass  # Azure provider not available

    try:
        from src.libs.embedding.ollama_embedding import OllamaEmbedding
        EmbeddingFactory.register_provider("ollama", OllamaEmbedding)
    except ImportError:
        pass  # Ollama provider not available


# Register providers when module is imported
_register_builtin_providers()
