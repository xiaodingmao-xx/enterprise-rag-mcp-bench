"""Attach ASR time windows to chunks produced from video transcripts."""

from __future__ import annotations

from collections.abc import Sequence

from src.core.types import Chunk, Document


def annotate_video_chunks(document: Document, chunks: Sequence[Chunk]) -> None:
    """Mutate video chunks with the time range of transcript text they contain."""
    if document.metadata.get("doc_type") != "video":
        return
    segments = [
        item
        for item in document.metadata.get("transcript_segments", [])
        if isinstance(item, dict) and str(item.get("text") or "").strip()
    ]
    video_source = str(
        document.metadata.get("video_source")
        or document.metadata.get("source_path")
        or ""
    )
    for chunk in chunks:
        matches = [
            item
            for item in segments
            if str(item["text"]).strip() in chunk.text
        ]
        if not matches:
            continue
        chunk.metadata.update(
            {
                "video_source": video_source,
                "start_ms": min(int(item.get("start_ms", 0)) for item in matches),
                "end_ms": max(int(item.get("end_ms", 0)) for item in matches),
                "modality": "video_transcript",
            }
        )
