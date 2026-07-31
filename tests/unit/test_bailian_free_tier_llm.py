from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.core.settings import LLMSettings
from src.libs.llm.bailian_llm import BailianLLM
from src.libs.llm.base_llm import BaseLLM, ChatResponse, Message
from src.libs.llm.llm_factory import LLMFactory
from src.libs.model_routing import (
    FreeTierCandidate,
    FreeTierCapability,
    FreeTierModelRouter,
    ProviderCallError,
)


class _Response:
    def __init__(self, status_code: int, payload: dict[str, object]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = "response body must not be exposed"

    def json(self) -> dict[str, object]:
        return self._payload


class _State:
    def __init__(self) -> None:
        self.exhausted: set[tuple[str, str]] = set()

    def is_exhausted(self, capability: str, model: str) -> bool:
        return (capability, model) in self.exhausted

    def mark_exhausted(
        self,
        capability: str,
        model: str,
        reason_code: str,
        configured_expires_at: str,
    ) -> None:
        del reason_code, configured_expires_at
        self.exhausted.add((capability, model))


class _Provider(BaseLLM):
    def __init__(self, model: str, calls: list[str]) -> None:
        self.model = model
        self.calls = calls

    def chat(
        self,
        messages: list[Message],
        trace: object | None = None,
        **kwargs: object,
    ) -> ChatResponse:
        del messages, trace, kwargs
        self.calls.append(self.model)
        if self.model == "a":
            raise ProviderCallError(
                403,
                "AllocationQuota.FreeTierOnly",
                "free tier exhausted",
            )
        return ChatResponse(content="answer", model=self.model)


@dataclass(frozen=True)
class _Settings:
    llm: LLMSettings
    bailian_free_tier: object


def _llm_settings(model: str = "qwen") -> _Settings:
    return _Settings(
        llm=LLMSettings(
            provider="bailian",
            model=model,
            temperature=0.0,
            max_tokens=128,
            api_key="secret-key",
        ),
        bailian_free_tier=SimpleNamespace(
            api_key="bailian-free-key",
            base_url="https://example.invalid/v1",
        ),
    )


@pytest.mark.parametrize(
    "payload",
    [
        {"code": "AllocationQuota.FreeTierOnly", "message": "secret-key"},
        {
            "error": {
                "code": "AllocationQuota.FreeTierOnly",
                "message": "secret-key",
            }
        },
    ],
)
def test_bailian_preserves_structured_free_tier_error_without_secrets(
    payload: dict[str, object],
) -> None:
    llm = BailianLLM(_llm_settings())

    with patch("httpx.Client") as client:
        client.return_value.__enter__.return_value.post.return_value = _Response(
            403,
            payload,
        )
        with pytest.raises(ProviderCallError) as error:
            llm.chat([Message(role="user", content="hello")])

    assert error.value.status_code == 403
    assert error.value.error_code == "AllocationQuota.FreeTierOnly"
    assert "secret-key" not in str(error.value)
    assert "hello" not in str(error.value)


def test_free_tier_llm_switches_model_and_returns_actual_model() -> None:
    from src.libs.llm.free_tier_llm import FreeTierLLM

    calls: list[str] = []
    router = FreeTierModelRouter(
        candidates={
            FreeTierCapability.TEXT_GENERATION: (
                FreeTierCandidate(
                    model="a",
                    expires_at=datetime.fromisoformat("2026-08-20T23:59:59+08:00"),
                    confirmed_free_tier_only=True,
                ),
                FreeTierCandidate(
                    model="b",
                    expires_at=datetime.fromisoformat("2026-09-01T23:59:59+08:00"),
                    confirmed_free_tier_only=True,
                ),
            )
        },
        state=_State(),
        now=lambda: datetime.fromisoformat("2026-07-29T00:00:00+08:00"),
    )
    llm = FreeTierLLM(
        settings=_llm_settings(),
        router=router,
        provider_factory=lambda model: _Provider(model, calls),
    )

    response = llm.chat([Message(role="user", content="hello")])

    assert response.content == "answer"
    assert response.model == "b"
    assert calls == ["a", "b"]


def test_free_tier_provider_receives_copied_settings_with_selected_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.libs.llm import free_tier_llm as module

    captured: list[object] = []

    class RecordingBailian(_Provider):
        def __init__(self, settings: object, **kwargs: object) -> None:
            del kwargs
            captured.append(settings)
            super().__init__(settings.llm.model, [])

    monkeypatch.setattr(module, "BailianLLM", RecordingBailian)
    router = FreeTierModelRouter(
        candidates={
            FreeTierCapability.TEXT_GENERATION: (
                FreeTierCandidate(
                    model="selected",
                    expires_at=datetime.fromisoformat("2026-08-20T23:59:59+08:00"),
                    confirmed_free_tier_only=True,
                ),
            )
        },
        state=_State(),
        now=lambda: datetime.fromisoformat("2026-07-29T00:00:00+08:00"),
    )
    original = _llm_settings(model="original")
    llm = module.FreeTierLLM(settings=original, router=router)

    response = llm.chat([Message(role="user", content="hello")])

    assert response.model == "selected"
    assert captured[0].llm.model == "selected"
    assert original.llm.model == "original"


def test_llm_factory_uses_free_tier_adapter_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.libs.llm.free_tier_llm import FreeTierLLM

    settings = SimpleNamespace(
        llm=SimpleNamespace(provider="fake"),
        bailian_free_tier=SimpleNamespace(enabled=True),
    )
    sentinel = object()
    monkeypatch.setattr(
        FreeTierLLM,
        "__init__",
        lambda self, settings, **kwargs: setattr(self, "sentinel", sentinel),
    )

    result = LLMFactory.create(settings)

    assert isinstance(result, FreeTierLLM)
    assert result.sentinel is sentinel


def test_llm_factory_keeps_registry_path_when_free_tier_disabled() -> None:
    class FakeProvider(BaseLLM):
        def __init__(self, settings: object, **kwargs: object) -> None:
            del kwargs
            self.settings = settings

        def chat(
            self,
            messages: list[Message],
            trace: object | None = None,
            **kwargs: object,
        ) -> ChatResponse:
            del messages, trace, kwargs
            return ChatResponse(content="ok", model="fake")

    settings = SimpleNamespace(
        llm=SimpleNamespace(provider="task3-disabled-fake"),
        bailian_free_tier=SimpleNamespace(enabled=False),
    )
    LLMFactory.register_provider("task3-disabled-fake", FakeProvider)

    result = LLMFactory.create(settings)

    assert isinstance(result, FakeProvider)
    assert result.settings is settings


def test_free_tier_llm_rejects_per_call_model_override() -> None:
    from src.libs.llm.free_tier_llm import FreeTierLLM

    calls: list[str] = []
    router = FreeTierModelRouter(
        candidates={
            FreeTierCapability.TEXT_GENERATION: (
                FreeTierCandidate(
                    model="confirmed-free",
                    expires_at=datetime.fromisoformat("2026-08-20T23:59:59+08:00"),
                    confirmed_free_tier_only=True,
                ),
            )
        },
        state=_State(),
        now=lambda: datetime.fromisoformat("2026-07-29T00:00:00+08:00"),
    )
    llm = FreeTierLLM(
        settings=_llm_settings(),
        router=router,
        provider_factory=lambda model: _Provider(model, calls),
    )

    with pytest.raises(ValueError, match="model override"):
        llm.chat(
            [Message(role="user", content="hello")],
            model="unconfirmed-paid-model",
        )
    assert calls == []


def test_free_tier_llm_never_reuses_regular_provider_key(monkeypatch) -> None:
    from src.libs.llm.free_tier_llm import FreeTierLLM

    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    settings = _llm_settings()
    settings = _Settings(
        llm=settings.llm,
        bailian_free_tier=SimpleNamespace(
            api_key=None,
            base_url="https://example.invalid/v1",
        ),
    )

    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        FreeTierLLM(
            settings=settings,
            router=FreeTierModelRouter(
                candidates={FreeTierCapability.TEXT_GENERATION: ()},
                state=_State(),
                now=lambda: datetime.fromisoformat("2026-07-29T00:00:00+08:00"),
            ),
        )


def test_bailian_extra_body_cannot_override_routed_model_or_messages() -> None:
    settings = _llm_settings(model="confirmed-free")
    settings = _Settings(
        llm=replace(
            settings.llm,
            extra_body={
                "model": "unconfirmed-paid-model",
                "messages": [{"role": "user", "content": "replaced"}],
                "enable_thinking": False,
            },
        ),
        bailian_free_tier=settings.bailian_free_tier,
    )
    llm = BailianLLM(settings, api_key="bailian-key")

    with patch("httpx.Client") as client:
        response = _Response(
            200,
            {
                "model": "confirmed-free",
                "choices": [{"message": {"content": "ok"}}],
            },
        )
        client.return_value.__enter__.return_value.post.return_value = response
        llm.chat([Message(role="user", content="original")])
        payload = client.return_value.__enter__.return_value.post.call_args.kwargs[
            "json"
        ]

    assert payload["model"] == "confirmed-free"
    assert payload["messages"] == [{"role": "user", "content": "original"}]
    assert payload["enable_thinking"] is False
