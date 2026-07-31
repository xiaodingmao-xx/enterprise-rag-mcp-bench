from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .free_tier_router import FreeTierCapability


class ProviderCallError(Exception):
    """A provider failure containing only fields safe for routing and reporting."""

    def __init__(self, status_code: int, error_code: str, safe_message: str) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.safe_message = safe_message
        super().__init__(safe_message)


class FreeTierExhaustedError(RuntimeError):
    """Raised when strict routing has no eligible free-tier model remaining."""

    def __init__(
        self,
        capability: FreeTierCapability,
        attempted_models: list[str] | tuple[str, ...],
    ) -> None:
        self.capability = capability
        self.attempted_models = tuple(attempted_models)
        super().__init__(
            f"No eligible confirmed free-tier model remains for {capability.value}"
        )
