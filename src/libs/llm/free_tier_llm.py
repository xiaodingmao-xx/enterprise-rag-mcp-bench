"""Strict free-tier-only text generation adapter for Alibaba Cloud Bailian."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from src.libs.llm.bailian_llm import BailianLLM
from src.libs.llm.base_llm import BaseLLM, ChatResponse, Message
from src.libs.model_routing import (
    FreeTierCandidate,
    FreeTierCapability,
    FreeTierModelRouter,
    FreeTierStateStore,
)

ProviderFactory = Callable[[str], BaseLLM]


def _settings_with_llm_model(settings: Any, model: str) -> Any:
    """Copy frozen application and LLM settings with one selected model."""
    return replace(settings, llm=replace(settings.llm, model=model))


class FreeTierLLM(BaseLLM):
    """Route chat requests across confirmed free-tier-only Bailian models."""

    def __init__(
        self,
        settings: Any,
        router: FreeTierModelRouter | None = None,
        provider_factory: ProviderFactory | None = None,
        **provider_kwargs: Any,
    ) -> None:
        self.settings = settings
        free_tier = getattr(settings, "bailian_free_tier", None)
        self.api_key = self._resolve_api_key(free_tier)
        self.router = router or self._build_router(free_tier)
        self.provider_factory = provider_factory or self._build_provider_factory(
            free_tier,
            provider_kwargs,
        )

    def chat(
        self,
        messages: list[Message],
        trace: Any = None,
        **kwargs: Any,
    ) -> ChatResponse:
        self.validate_messages(messages)
        if "model" in kwargs:
            raise ValueError(
                "Per-call model override is forbidden in strict free-tier routing"
            )
        return self.router.invoke(
            FreeTierCapability.TEXT_GENERATION,
            lambda model: self.provider_factory(model).chat(
                messages,
                trace,
                **kwargs,
            ),
            trace=trace,
        )

    def _build_provider_factory(
        self,
        free_tier: Any,
        provider_kwargs: dict[str, Any],
    ) -> ProviderFactory:
        def create_provider(model: str) -> BaseLLM:
            selected_settings = _settings_with_llm_model(self.settings, model)
            return BailianLLM(
                settings=selected_settings,
                api_key=self.api_key,
                base_url=getattr(free_tier, "base_url", None),
                **provider_kwargs,
            )

        return create_provider

    @staticmethod
    def _resolve_api_key(free_tier: Any) -> str:
        configured = getattr(free_tier, "api_key", None)
        api_key = (
            configured.strip()
            if isinstance(configured, str) and configured.strip()
            else os.environ.get("DASHSCOPE_API_KEY", "").strip()
        )
        if not api_key:
            raise ValueError(
                "Strict free-tier routing requires bailian_free_tier.api_key "
                "or DASHSCOPE_API_KEY"
            )
        return api_key

    @staticmethod
    def _build_router(free_tier: Any) -> FreeTierModelRouter:
        candidates = tuple(
            FreeTierCandidate(
                model=item.model,
                expires_at=item.expires_at,
                confirmed_free_tier_only=item.confirmed_free_tier_only,
                dimensions=item.dimensions,
            )
            for item in free_tier.text_generation.models
        )
        return FreeTierModelRouter(
            candidates={FreeTierCapability.TEXT_GENERATION: candidates},
            state=FreeTierStateStore(free_tier.exhausted_state_path),
            now=lambda: datetime.now(timezone.utc),
        )
