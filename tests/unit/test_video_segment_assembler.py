from src.core.response.video_segment_assembler import VideoSegmentAssembler
from src.core.types import RetrievalResult


def _result(chunk_id, start, end, modality):
    return RetrievalResult(
        chunk_id=chunk_id,
        score=0.9,
        text=chunk_id,
        metadata={
            "video_source": "demo.mp4",
            "start_ms": start,
            "end_ms": end,
            "timestamp_ms": start,
            "modality": modality,
            "images": (
                [{"id": chunk_id, "path": f"{chunk_id}.png"}]
                if modality == "video_frame"
                else []
            ),
        },
    )


def test_video_segment_assembler_merges_nearby_frame_and_transcript_hits():
    assembler = VideoSegmentAssembler(max_gap_ms=2500, padding_ms=500)
    segments = assembler.assemble(
        [
            _result("speech", 4000, 7000, "video_transcript"),
            _result("frame", 6000, 6000, "video_frame"),
            _result("later", 15000, 17000, "video_transcript"),
        ]
    )

    assert len(segments) == 2
    assert segments[0].start_ms == 3500
    assert segments[0].end_ms == 7500
    assert [item.chunk_id for item in segments[0].evidence] == ["speech", "frame"]
    assert segments[0].representative_image["id"] == "frame"
