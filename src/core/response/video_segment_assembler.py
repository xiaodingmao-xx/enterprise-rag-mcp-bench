"""Merge timestamped frame and transcript retrieval hits into video segments."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.types import RetrievalResult


@dataclass(frozen=True)
class VideoSegment:
    video_source: str
    start_ms: int
    end_ms: int
    evidence: list[RetrievalResult]
    representative_image: dict | None = None


class VideoSegmentAssembler:
    """Group evidence from the same video when timestamp windows are close."""

    def __init__(self, *, max_gap_ms: int = 3000, padding_ms: int = 500) -> None:
        self.max_gap_ms = max_gap_ms
        self.padding_ms = padding_ms

    def assemble(self, results: list[RetrievalResult]) -> list[VideoSegment]:
        grouped: dict[str, list[RetrievalResult]] = {}
        for result in results:
            source = str(result.metadata.get("video_source") or "")
            if source:
                grouped.setdefault(source, []).append(result)
        output = []
        for source, hits in grouped.items():
            hits.sort(key=self._start)
            current = []
            current_end = -1
            for hit in hits:
                start, end = self._window(hit)
                if current and start - current_end > self.max_gap_ms:
                    output.append(self._make_segment(source, current))
                    current = []
                current.append(hit)
                current_end = max(current_end, end)
            if current:
                output.append(self._make_segment(source, current))
        output.sort(key=lambda item: (item.video_source, item.start_ms))
        return output

    def _make_segment(
        self,
        source: str,
        evidence: list[RetrievalResult],
    ) -> VideoSegment:
        windows = [self._window(item) for item in evidence]
        images = [
            image
            for item in evidence
            for image in (item.metadata.get("images") or [])
            if isinstance(image, dict)
        ]
        return VideoSegment(
            video_source=source,
            start_ms=max(0, min(start for start, _ in windows) - self.padding_ms),
            end_ms=max(end for _, end in windows) + self.padding_ms,
            evidence=list(evidence),
            representative_image=images[0] if images else None,
        )

    @staticmethod
    def _start(result: RetrievalResult) -> int:
        return VideoSegmentAssembler._window(result)[0]

    @staticmethod
    def _window(result: RetrievalResult) -> tuple[int, int]:
        metadata = result.metadata
        start = int(metadata.get("start_ms", metadata.get("timestamp_ms", 0)) or 0)
        end = int(metadata.get("end_ms", start) or start)
        return start, max(start, end)
