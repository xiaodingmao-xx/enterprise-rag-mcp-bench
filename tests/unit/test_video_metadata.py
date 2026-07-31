from src.core.types import Chunk, Document
from src.ingestion.transform.video_metadata import annotate_video_chunks


def test_video_transcript_chunks_receive_precise_time_window():
    document = Document(
        id="video-1",
        text="[0.000s-4.000s] intro\n[4.000s-9.000s] architecture diagram",
        metadata={
            "source_path": "demo.mp4",
            "video_source": "demo.mp4",
            "doc_type": "video",
            "transcript_segments": [
                {"start_ms": 0, "end_ms": 4000, "text": "intro"},
                {
                    "start_ms": 4000,
                    "end_ms": 9000,
                    "text": "architecture diagram",
                },
            ],
        },
    )
    chunks = [
        Chunk(
            id="c1",
            text="[4.000s-9.000s] architecture diagram",
            metadata={"source_path": "demo.mp4"},
        )
    ]

    annotate_video_chunks(document, chunks)

    assert chunks[0].metadata["start_ms"] == 4000
    assert chunks[0].metadata["end_ms"] == 9000
    assert chunks[0].metadata["modality"] == "video_transcript"
    assert chunks[0].metadata["video_source"] == "demo.mp4"
