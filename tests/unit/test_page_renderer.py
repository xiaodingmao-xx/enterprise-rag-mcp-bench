from __future__ import annotations

from pathlib import Path

import fitz
import pytest
from PIL import Image

from src.ingestion.transform.page_renderer import PageRenderer


def _write_pdf(path: Path, page_count: int = 2) -> None:
    document = fitz.open()
    for index in range(page_count):
        page = document.new_page(width=200, height=100)
        page.insert_text((20, 50), f"Page {index + 1}")
    document.save(path)
    document.close()


def test_page_renderer_writes_numbered_pngs_at_requested_dpi(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    _write_pdf(pdf_path)
    renderer = PageRenderer(output_root=tmp_path / "pages", dpi=150, max_pages=5)

    pages = renderer.render(pdf_path, doc_hash="abc123")

    assert [page.page_number for page in pages] == [1, 2]
    assert [page.path.name for page in pages] == ["0001.png", "0002.png"]
    with Image.open(pages[0].path) as rendered:
        assert rendered.width == pytest.approx(417, abs=1)
        assert rendered.height == pytest.approx(208, abs=1)


def test_page_renderer_enforces_max_pages_before_rendering(tmp_path: Path) -> None:
    pdf_path = tmp_path / "too-long.pdf"
    _write_pdf(pdf_path, page_count=3)
    renderer = PageRenderer(output_root=tmp_path / "pages", max_pages=2)

    with pytest.raises(ValueError, match="3 pages.*max_pages=2"):
        renderer.render(pdf_path, doc_hash="too-long")
