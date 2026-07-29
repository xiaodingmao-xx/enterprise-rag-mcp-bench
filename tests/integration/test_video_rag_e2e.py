from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.response.video_segment_assembler import VideoSegmentAssembler
from src.core.types import Chunk, RetrievalResult
from src.ingestion.transform.image_embedder import ImageEmbedder
from src.ingestion.transform.video_metadata import annotate_video_chunks
from src.libs.embedding.multimodal.base_vision_embedding import VisionEmbeddingResult
from src.libs.loader.video_loader import TranscriptSegment, VideoLoader


class _Transcriber:
    def transcribe(self, path):
        del path
        return [TranscriptSegment(1000, 3200, "architecture diagram")]


class _ImageStorage:
    def __init__(self, images):
        self.images = images

    def list_images(self, *, collection, doc_hash):
        del collection, doc_hash
        return self.images


class _VisionEmbedding:
    provider_name = "fake"
    model = "fake-vision"
    dimensions = 2

    def embed_image(self, image_path):
        assert Path(image_path).exists()
        return VisionEmbeddingResult(
            vector=[1.0, 0.0],
            model=self.model,
            dimensions=self.dimensions,
        )


class _VectorStore:
    def __init__(self):
        self.records = []

    def upsert(self, records, trace=None):
        del trace
        self.records.extend(records)


def _settings(output_dir):
    return SimpleNamespace(
        video_ingestion=SimpleNamespace(
            enabled=True,
            frame_interval_seconds=2.0,
            asr_model="tiny",
            device="cpu",
            compute_type="int8",
            max_duration_minutes=1.0,
            output_dir=str(output_dir),
        )
    )


@pytest.mark.integration
def test_video_loader_indexes_frame_and_returns_timestamped_segment(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required for the video integration smoke")

    video = tmp_path / "architecture-demo.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=4",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
        capture_output=True,
    )
    loader = VideoLoader(
        settings=_settings(tmp_path / "frames"),
        output_dir=tmp_path / "frames",
        scene_detector=lambda path: [],
        transcriber=_Transcriber(),
        ffmpeg_path=ffmpeg,
    )

    document = loader.load(video)
    transcript_chunk = Chunk(
        id="speech",
        text="[1.000s-3.200s] architecture diagram",
        metadata={"source_path": str(video)},
    )
    frame = document.metadata["images"][0]
    frame_chunk = Chunk(
        id="frame",
        text=f"[IMAGE: {frame['id']}]",
        metadata={
            "source_path": str(video),
            "images": [frame],
            "image_ids": [frame["id"]],
        },
    )
    annotate_video_chunks(document, [transcript_chunk])

    vector_store = _VectorStore()
    summary = ImageEmbedder(
        collection="video-smoke",
        image_storage=_ImageStorage(
            [{"image_id": frame["id"], "file_path": frame["path"], "page_num": 0}]
        ),
        embedding=_VisionEmbedding(),
        vector_store=vector_store,
    ).embed_registered_images(
        doc_hash="video-hash",
        chunks=[frame_chunk],
        chunk_ids=["frame"],
        source_path=str(video),
        tenant_id="test-tenant",
    )

    transcript_hit = RetrievalResult(
        chunk_id="speech",
        score=0.95,
        text=transcript_chunk.text,
        metadata=transcript_chunk.metadata,
    )
    frame_record = vector_store.records[0]
    frame_hit = RetrievalResult(
        chunk_id=frame_record["id"],
        score=0.9,
        text=frame_record["metadata"]["text"],
        metadata={
            **frame_record["metadata"],
            "images": [frame],
        },
    )
    segments = VideoSegmentAssembler(max_gap_ms=3000, padding_ms=0).assemble(
        [transcript_hit, frame_hit]
    )

    assert summary.indexed == 1
    assert len(segments) == 1
    assert Path(segments[0].video_source) == video
    assert segments[0].start_ms == 0
    assert segments[0].end_ms == 3200
    assert segments[0].representative_image["id"] == frame["id"]
