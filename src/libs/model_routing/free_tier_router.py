from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Protocol, TypeVar

from .free_tier_errors import FreeTierExhaustedError, ProviderCallError

T = TypeVar("T")


class FreeTierCapability(str, Enum):
    TEXT_GENERATION = "text_generation"
    OCR = "ocr"
    TEXT_EMBEDDING = "text_embedding"


@dataclass(frozen=True)
class FreeTierCandidate:
    model: str
    expires_at: datetime
    confirmed_free_tier_only: bool
    dimensions: int | None = None


class ExhaustionState(Protocol):
    def is_exhausted(self, capability: str, model: str) -> bool: ...

    def mark_exhausted(
        self,
        capability: str,
        model: str,
        reason_code: str,
        configured_expires_at: str,
    ) -> None: ...


class FreeTierModelRouter:
    def __init__(
        self,
        candidates: Mapping[FreeTierCapability, Sequence[FreeTierCandidate]],
        state: ExhaustionState,
        now: Callable[[], datetime],
    ) -> None:
        self.candidates = candidates
        self.state = state
        self.now = now

    def invoke(
        self,
        capability: FreeTierCapability,
        operation: Callable[[str], T],
        trace: Any = None,
    ) -> T:
        candidates = self._eligible_candidates(capability)
        attempted: list[str] = []
        switch_reason: str | None = None
        for candidate in candidates:
            attempted.append(candidate.model)
            try:
                result = operation(candidate.model)
                self._record_trace(
                    trace,
                    capability=capability,
                    selected_model=candidate.model,
                    attempted=attempted,
                    switch_reason=switch_reason,
                    result=result,
                )
                return result
            except ProviderCallError as error:
                if (
                    error.status_code != 403
                    or error.error_code != "AllocationQuota.FreeTierOnly"
                ):
                    raise
                self.state.mark_exhausted(
                    capability=capability.value,
                    model=candidate.model,
                    reason_code=error.error_code,
                    configured_expires_at=candidate.expires_at.isoformat(),
                )
                switch_reason = error.error_code
        raise FreeTierExhaustedError(capability, attempted)

    @staticmethod
    def _record_trace(
        trace: Any,
        *,
        capability: FreeTierCapability,
        selected_model: str,
        attempted: list[str],
        switch_reason: str | None,
        result: Any,
    ) -> None:
        record_stage = getattr(trace, "record_stage", None)
        if not callable(record_stage):
            return
        raw_usage = getattr(result, "usage", None)
        usage = {
            key: value
            for key, value in (raw_usage.items() if isinstance(raw_usage, Mapping) else ())
            if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
            and isinstance(value, (int, float))
        }
        record_stage(
            "bailian_free_tier_route",
            {
                "capability": capability.value,
                "selected_model": selected_model,
                "attempted_models": list(attempted),
                "switch_count": max(0, len(attempted) - 1),
                "switch_reason": switch_reason,
                "usage": usage,
            },
        )

    def _eligible_candidates(
        self, capability: FreeTierCapability
    ) -> list[FreeTierCandidate]:
        now = self.now()
        candidates = (
            candidate
            for candidate in self.candidates.get(capability, ())
            if candidate.confirmed_free_tier_only
            and candidate.expires_at > now
            and not self.state.is_exhausted(capability.value, candidate.model)
        )
        return sorted(candidates, key=lambda candidate: candidate.expires_at)
