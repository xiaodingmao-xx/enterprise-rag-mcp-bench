"""Strict free-tier-only OCR through Bailian's OpenAI-compatible endpoint."""

from __future__ import annotations

import base64
import mimetypes
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.libs.model_routing import (
    FreeTierCapability,
    FreeTierModelRouter,
    ProviderCallError,
)

DEFAULT_OCR_PROMPT = (
    "Please output only the text content from the image without any "
    "additional descriptions or formatting"
)

OCRTransport = Callable[
    [str, Mapping[str, str], Mapping[str, Any]], Mapping[str, Any]
]


@dataclass(frozen=True)
class OCRResult:
    text: str
    model: str
    usage: Mapping[str, Any] = field(default_factory=dict)


class BailianOCR:
    """Route OCR only across explicitly confirmed free-tier candidates."""

    def __init__(
        self,
        *,
        router: FreeTierModelRouter,
        base_url: str,
        api_key: str,
        transport: OCRTransport | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.router = router
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.transport = transport or self._http_transport
        self.timeout_seconds = timeout_seconds

    def recognize(
        self,
        image_path: str | Path,
        prompt: str | None = None,
        trace: Any = None,
    ) -> OCRResult:
        path = Path(image_path)
        image_bytes = path.read_bytes()
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return self.recognize_bytes(
            image_bytes,
            mime_type=mime_type,
            prompt=prompt,
            trace=trace,
        )

    def recognize_bytes(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        prompt: str | None = None,
        trace: Any = None,
    ) -> OCRResult:
        encoded = base64.b64encode(image_bytes).decode("ascii")
        data_url = f"data:{mime_type};base64,{encoded}"

        def operation(model: str) -> OCRResult:
            payload = {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_url}},
                            {"type": "text", "text": prompt or DEFAULT_OCR_PROMPT},
                        ],
                    }
                ],
            }
            response = self.transport(
                f"{self.base_url}/chat/completions",
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                payload,
            )
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ProviderCallError(502, "Provider.InvalidResponse", "Invalid OCR response")
            message = choices[0].get("message", {})
            return OCRResult(
                text=str(message.get("content", "")),
                model=str(response.get("model") or model),
                usage=response.get("usage", {}),
            )

        return self.router.invoke(FreeTierCapability.OCR, operation, trace=trace)

    def _http_transport(
        self,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        import httpx

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(url, headers=dict(headers), json=dict(payload))
        except httpx.TimeoutException as exc:
            raise ProviderCallError(408, "Provider.Timeout", "OCR request timed out") from exc
        except httpx.RequestError as exc:
            raise ProviderCallError(
                503, "Provider.TransportError", "OCR provider is unavailable"
            ) from exc

        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.is_error:
            nested = body.get("error", {}) if isinstance(body, dict) else {}
            code = (
                body.get("code")
                if isinstance(body, dict)
                else None
            ) or (nested.get("code") if isinstance(nested, dict) else None)
            raise ProviderCallError(
                response.status_code,
                str(code or "Provider.HTTPError"),
                "OCR provider request failed",
            )
        if not isinstance(body, dict):
            raise ProviderCallError(502, "Provider.InvalidResponse", "Invalid OCR response")
        return body
