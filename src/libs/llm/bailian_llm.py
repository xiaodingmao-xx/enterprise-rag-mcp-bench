"""Alibaba Cloud Bailian / Model Studio LLM implementation.

This provider uses Alibaba Cloud Model Studio's OpenAI-compatible
chat completions endpoint and reuses the existing OpenAI-compatible
request implementation.
"""

from __future__ import annotations

import os
from typing import Any

from src.libs.llm.base_llm import ChatResponse, Message
from src.libs.llm.openai_llm import OpenAILLM, OpenAILLMError
from src.libs.model_routing import ProviderCallError


class BailianLLMError(OpenAILLMError):
    """Raised when Alibaba Cloud Bailian API call fails."""


def _optional_str(value: Any) -> str | None:
    """Return stripped string values, treating blank strings as missing."""
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return None


class BailianLLM(OpenAILLM):
    """Alibaba Cloud Bailian LLM provider implementation.

    Bailian / Model Studio exposes an OpenAI-compatible chat completions API.
    This provider makes that compatibility explicit in configuration while
    preserving the existing BaseLLM interface.
    """

    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    def __init__(
        self,
        settings: Any,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize the Bailian LLM provider.

        Args:
            settings: Application settings containing LLM configuration.
            api_key: Optional API key override. Falls back to settings.llm.api_key
                or the DASHSCOPE_API_KEY environment variable.
            base_url: Optional base URL override. Falls back to settings.llm.base_url
                or the global DashScope compatible-mode endpoint.
            **kwargs: Additional configuration overrides.

        Raises:
            ValueError: If API key is not provided and not found in environment.
        """
        resolved_api_key = (
            _optional_str(api_key)
            or _optional_str(getattr(settings.llm, "api_key", None))
            or _optional_str(os.environ.get("DASHSCOPE_API_KEY"))
        )
        if not resolved_api_key:
            raise ValueError(
                "Alibaba Cloud Bailian API key not provided. Set in settings.yaml "
                "(llm.api_key), DASHSCOPE_API_KEY environment variable, or pass "
                "api_key parameter."
            )

        resolved_base_url = (
            _optional_str(base_url)
            or _optional_str(getattr(settings.llm, "base_url", None))
            or self.DEFAULT_BASE_URL
        )

        super().__init__(
            settings=settings,
            api_key=resolved_api_key,
            base_url=resolved_base_url,
            **kwargs,
        )
        self.api_version = None
        self._use_azure_auth = False

    def chat(
        self,
        messages: list[Message],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """Generate a chat completion using Alibaba Cloud Bailian."""
        try:
            return super().chat(messages=messages, trace=trace, **kwargs)
        except OpenAILLMError as e:
            if isinstance(e.__cause__, ProviderCallError):
                raise e.__cause__
            if isinstance(e, BailianLLMError):
                raise
            message = str(e).replace("[OpenAI]", "[Bailian]")
            raise BailianLLMError(message) from e

    def _call_api(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        """Call Bailian and preserve provider error codes for strict routing."""
        import httpx

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        extra_body = self._extra_config.get("extra_body")
        if isinstance(extra_body, dict):
            payload.update(
                {
                    key: value
                    for key, value in extra_body.items()
                    if key not in {"model", "messages"}
                }
            )

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(url, json=payload, headers=headers)
                if response.status_code == 200:
                    return response.json()

                error_code = self._extract_error_code(response)
                if error_code:
                    raise ProviderCallError(
                        status_code=response.status_code,
                        error_code=error_code,
                        safe_message=(
                            "Bailian provider request failed "
                            f"(HTTP {response.status_code}, code {error_code})"
                        ),
                    )

                raise BailianLLMError(
                    "[Bailian] API error "
                    f"(HTTP {response.status_code})"
                )
        except httpx.TimeoutException as e:
            raise BailianLLMError(
                "[Bailian] Request timed out after 60 seconds"
            ) from e
        except httpx.RequestError as e:
            raise BailianLLMError(
                f"[Bailian] Connection failed: {type(e).__name__}"
            ) from e

    @staticmethod
    def _extract_error_code(response: Any) -> str | None:
        """Return a structured provider code without exposing response content."""
        try:
            payload = response.json()
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        error_code = payload.get("code")
        if isinstance(error_code, str) and error_code.strip():
            return error_code.strip()
        nested_error = payload.get("error")
        if isinstance(nested_error, dict):
            error_code = nested_error.get("code")
            if isinstance(error_code, str) and error_code.strip():
                return error_code.strip()
        return None
