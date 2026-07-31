"""Render PDF pages to stable PNG files for visual page retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RenderedPage:
    page_number: int
    path: Path
    width: int
    height: int


class PageRenderer:
    """Render every page before ColPali indexing, with an explicit size guard."""

    def __init__(
        self,
        *,
        output_root: str | Path,
        dpi: int = 150,
        max_pages: int = 1000,
    ) -> None:
        if dpi < 72:
            raise ValueError("dpi must be at least 72")
        if max_pages <= 0:
            raise ValueError("max_pages must be positive")
        self.output_root = Path(output_root)
        self.dpi = dpi
        self.max_pages = max_pages

    def render(self, pdf_path: str | Path, *, doc_hash: str) -> list[RenderedPage]:
        source = Path(pdf_path)
        if source.suffix.lower() != ".pdf" or not source.is_file():
            raise ValueError(f"PDF path does not exist or is not a PDF: {source}")
        if not doc_hash.strip():
            raise ValueError("doc_hash must be non-empty")
        try:
            import fitz
        except ImportError as exc:
            raise ImportError("PyMuPDF is required for page rendering") from exc

        destination = self.output_root / doc_hash
        destination.mkdir(parents=True, exist_ok=True)
        scale = self.dpi / 72.0
        rendered: list[RenderedPage] = []
        with fitz.open(source) as document:
            if document.page_count > self.max_pages:
                raise ValueError(
                    f"PDF has {document.page_count} pages, exceeding "
                    f"max_pages={self.max_pages}"
                )
            for index, page in enumerate(document):
                pixmap = page.get_pixmap(
                    matrix=fitz.Matrix(scale, scale),
                    alpha=False,
                )
                output_path = destination / f"{index + 1:04d}.png"
                pixmap.save(output_path)
                rendered.append(
                    RenderedPage(
                        page_number=index + 1,
                        path=output_path,
                        width=pixmap.width,
                        height=pixmap.height,
                    )
                )
        return rendered
