from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.libs.model_routing import (
    FreeTierCandidate,
    FreeTierCapability,
    FreeTierModelRouter,
    ProviderCallError,
)
from src.libs.parser.bailian_ocr import BailianOCR, OCRResult
from src.libs.parser.ocr_parser import OCRParser


class _MemoryState:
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


def _router(*models: str) -> FreeTierModelRouter:
    candidates = [
        FreeTierCandidate(
            model=model,
            expires_at=datetime(2027, 1, 1, tzinfo=timezone.utc),
            confirmed_free_tier_only=True,
        )
        for model in models
    ]
    return FreeTierModelRouter(
        {FreeTierCapability.OCR: candidates},
        state=_MemoryState(),
        now=lambda: datetime(2026, 7, 29, tzinfo=timezone.utc),
    )


def test_ocr_sends_local_image_as_data_url(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nimage")
    recorded: dict = {}

    def transport(url, headers, payload):
        recorded.update({"url": url, "headers": headers, "payload": payload})
        return {
            "model": "qwen3.5-ocr",
            "choices": [{"message": {"content": "invoice"}}],
            "usage": {"total_tokens": 12},
        }

    result = BailianOCR(
        router=_router("qwen3.5-ocr"),
        base_url="https://example.test/v1",
        api_key="secret-key",
        transport=transport,
    ).recognize(image)

    content = recorded["payload"]["messages"][0]["content"]
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert recorded["url"] == "https://example.test/v1/chat/completions"
    assert result.text == "invoice"
    assert result.model == "qwen3.5-ocr"


def test_ocr_switches_after_exact_free_tier_403(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nimage")
    calls: list[str] = []

    def transport(url, headers, payload):
        del url, headers
        model = payload["model"]
        calls.append(model)
        if model == "qwen3.5-ocr-a":
            raise ProviderCallError(
                403, "AllocationQuota.FreeTierOnly", "free tier exhausted"
            )
        return {
            "model": model,
            "choices": [{"message": {"content": "ok"}}],
            "usage": {},
        }

    result = BailianOCR(
        router=_router("qwen3.5-ocr-a", "qwen3.5-ocr"),
        base_url="https://example.test/v1",
        api_key="secret-key",
        transport=transport,
    ).recognize(image)

    assert result.model == "qwen3.5-ocr"
    assert calls == ["qwen3.5-ocr-a", "qwen3.5-ocr"]


def test_ocr_does_not_switch_after_other_403(tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nimage")

    def transport(url, headers, payload):
        del url, headers, payload
        raise ProviderCallError(403, "Model.AccessDenied", "access denied")

    ocr = BailianOCR(
        router=_router("qwen3.5-ocr-a", "qwen3.5-ocr"),
        base_url="https://example.test/v1",
        api_key="secret-key",
        transport=transport,
    )
    with pytest.raises(ProviderCallError, match="access denied"):
        ocr.recognize(image)


def test_ocr_parser_uses_explicit_bailian_backend():
    class FakePixmap:
        def tobytes(self, format_name):
            assert format_name == "png"
            return b"png-bytes"

    class FakePage:
        def get_pixmap(self, matrix, alpha):
            del matrix
            assert alpha is False
            return FakePixmap()

    class FakeBailian:
        def recognize_bytes(self, image_bytes, *, mime_type):
            assert image_bytes == b"png-bytes"
            assert mime_type == "image/png"
            return OCRResult(text="routed text", model="qwen3.5-ocr")

    parser = OCRParser(backend="bailian_free_tier", bailian_ocr=FakeBailian())
    blocks, confidence, warnings = parser.parse_page(
        FakePage(), page_number=1, document_id="doc"
    )

    assert [block.text for block in blocks] == ["routed text"]
    assert confidence == 1.0
    assert warnings == []
