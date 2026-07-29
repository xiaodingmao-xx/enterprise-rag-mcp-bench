from __future__ import annotations

from datetime import datetime
from typing import NoReturn

import pytest

from src.libs.model_routing import (
    FreeTierCandidate,
    FreeTierCapability,
    FreeTierExhaustedError,
    FreeTierModelRouter,
    ProviderCallError,
)

TEXT_GENERATION = FreeTierCapability.TEXT_GENERATION


class RecordingState:
    def __init__(self, exhausted: set[tuple[str, str]] | None = None) -> None:
        self.exhausted = exhausted or set()
        self.marked: list[tuple[str, str, str, str]] = []

    def is_exhausted(self, capability: str, model: str) -> bool:
        return (capability, model) in self.exhausted

    def mark_exhausted(
        self,
        capability: str,
        model: str,
        reason_code: str,
        configured_expires_at: str,
    ) -> None:
        self.exhausted.add((capability, model))
        self.marked.append((capability, model, reason_code, configured_expires_at))


def candidate(
    model: str,
    expires_at: str = "2026-08-20T23:59:59+08:00",
    *,
    confirmed: bool = True,
) -> FreeTierCandidate:
    return FreeTierCandidate(
        model=model,
        expires_at=datetime.fromisoformat(expires_at),
        confirmed_free_tier_only=confirmed,
    )


def router_with(
    *candidates: FreeTierCandidate,
    now: str = "2026-07-29T00:00:00+08:00",
    state: RecordingState | None = None,
) -> FreeTierModelRouter:
    return FreeTierModelRouter(
        candidates={TEXT_GENERATION: candidates},
        state=state or RecordingState(),
        now=lambda: datetime.fromisoformat(now),
    )


def raise_error(status_code: int, error_code: str) -> NoReturn:
    raise ProviderCallError(status_code, error_code, "safe provider failure")


def test_router_uses_earliest_confirmed_unexpired_model() -> None:
    router = router_with(
        candidate("later", "2026-09-01T00:00:00+08:00"),
        candidate("ignored", "2026-08-01T00:00:00+08:00", confirmed=False),
        candidate("expired", "2026-07-28T23:59:59+08:00"),
        candidate("earlier", "2026-08-20T00:00:00+08:00"),
    )

    assert router.invoke(TEXT_GENERATION, lambda model: model) == "earlier"


def test_router_switches_only_on_exact_free_tier_error() -> None:
    state = RecordingState()
    calls: list[str] = []

    def operation(model: str) -> str:
        calls.append(model)
        if model == "a":
            raise ProviderCallError(403, "AllocationQuota.FreeTierOnly", "free exhausted")
        return "ok"

    assert router_with(candidate("a"), candidate("b"), state=state).invoke(
        TEXT_GENERATION, operation
    ) == "ok"
    assert calls == ["a", "b"]
    assert state.marked == [
        (
            "text_generation",
            "a",
            "AllocationQuota.FreeTierOnly",
            "2026-08-20T23:59:59+08:00",
        )
    ]


def test_router_does_not_switch_on_other_403() -> None:
    state = RecordingState()

    with pytest.raises(ProviderCallError) as error:
        router_with(candidate("a"), candidate("b"), state=state).invoke(
            TEXT_GENERATION,
            lambda model: raise_error(403, "Model.AccessDenied"),
        )

    assert error.value.error_code == "Model.AccessDenied"
    assert state.marked == []


def test_router_does_not_switch_or_exhaust_model_on_429() -> None:
    state = RecordingState()
    calls: list[str] = []

    def operation(model: str) -> NoReturn:
        calls.append(model)
        raise ProviderCallError(429, "Throttling", "retry later")

    with pytest.raises(ProviderCallError):
        router_with(candidate("a"), candidate("b"), state=state).invoke(
            TEXT_GENERATION, operation
        )

    assert calls == ["a"]
    assert state.marked == []


def test_router_skips_persisted_exhausted_model() -> None:
    state = RecordingState({("text_generation", "a")})

    assert router_with(candidate("a"), candidate("b"), state=state).invoke(
        TEXT_GENERATION, lambda model: model
    ) == "b"


def test_router_raises_safe_exhausted_error_when_no_candidate_is_eligible() -> None:
    router = router_with(candidate("unconfirmed", confirmed=False))

    with pytest.raises(FreeTierExhaustedError) as error:
        router.invoke(TEXT_GENERATION, lambda model: model)

    assert error.value.capability is TEXT_GENERATION
    assert error.value.attempted_models == ()
    assert "unconfirmed" not in str(error.value)


def test_router_records_safe_selection_and_switch_metadata() -> None:
    class Trace:
        def __init__(self) -> None:
            self.stages = []

        def record_stage(self, name, metadata):
            self.stages.append((name, metadata))

    class Result:
        usage = {"prompt_tokens": 2, "completion_tokens": 3, "secret": "ignored"}

    trace = Trace()

    def operation(model):
        if model == "a":
            raise ProviderCallError(
                403, "AllocationQuota.FreeTierOnly", "free tier exhausted"
            )
        return Result()

    router_with(candidate("a"), candidate("b")).invoke(
        TEXT_GENERATION, operation, trace=trace
    )

    assert trace.stages == [
        (
            "bailian_free_tier_route",
            {
                "capability": "text_generation",
                "selected_model": "b",
                "attempted_models": ["a", "b"],
                "switch_count": 1,
                "switch_reason": "AllocationQuota.FreeTierOnly",
                "usage": {"prompt_tokens": 2, "completion_tokens": 3},
            },
        )
    ]
