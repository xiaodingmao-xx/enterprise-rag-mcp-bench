from pathlib import Path
from types import SimpleNamespace

import pytest

from src.libs.loader.loader_factory import LoaderFactory
from src.libs.loader.video_loader import TranscriptSegment, VideoLoader


class FakeRunner:
    def __init__(self):
        self.calls = []

    def __call__(self, command):
        self.calls.append(command)
        output = Path(command[-1])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"png")


class FakeTranscriber:
    def transcribe(self, path):
        return [
            TranscriptSegment(0, 4200, "intro"),
            TranscriptSegment(4200, 9100, "architecture diagram"),
        ]


def _settings(enabled=True):
    return SimpleNamespace(
        video_ingestion=SimpleNamespace(
            enabled=enabled,
            frame_interval_seconds=5.0,
            asr_model="tiny",
            device="cpu",
            compute_type="int8",
            max_duration_minutes=1.0,
            output_dir="./unused",
        )
    )


def test_video_loader_extracts_interval_frames_and_timestamped_transcript(tmp_path):
    video = tmp_path / "demo.mp4"
    video.write_bytes(b"video")
    runner = FakeRunner()
    loader = VideoLoader(
        settings=_settings(),
        output_dir=tmp_path / "frames",
        command_runner=runner,
        duration_probe=lambda path: 12_000,
        scene_detector=lambda path: [],
        transcriber=FakeTranscriber(),
        ffmpeg_path="ffmpeg",
    )

    document = loader.load(video)

    assert [item["timestamp_ms"] for item in document.metadata["images"]] == [
        0,
        5000,
        10000,
    ]
    assert document.metadata["transcript_segments"][1]["start_ms"] == 4200
    assert "architecture diagram" in document.text
    assert len(runner.calls) == 3


def test_video_loader_prefers_one_midpoint_per_detected_scene(tmp_path):
    video = tmp_path / "demo.webm"
    video.write_bytes(b"video")
    loader = VideoLoader(
        settings=_settings(),
        output_dir=tmp_path / "frames",
        command_runner=FakeRunner(),
        duration_probe=lambda path: 20_000,
        scene_detector=lambda path: [(0, 4000), (4000, 10000)],
        transcriber=FakeTranscriber(),
        ffmpeg_path="ffmpeg",
    )

    document = loader.load(video)

    assert [item["timestamp_ms"] for item in document.metadata["images"]] == [
        2000,
        7000,
    ]


def test_video_loader_has_clear_dependency_and_duration_guards(tmp_path):
    video = tmp_path / "demo.mov"
    video.write_bytes(b"video")
    with pytest.raises(RuntimeError, match="ffmpeg"):
        VideoLoader(
            settings=_settings(),
            output_dir=tmp_path,
            ffmpeg_path=None,
        )

    loader = VideoLoader(
        settings=_settings(),
        output_dir=tmp_path / "frames",
        command_runner=FakeRunner(),
        duration_probe=lambda path: 61_000,
        scene_detector=lambda path: [],
        transcriber=FakeTranscriber(),
        ffmpeg_path="ffmpeg",
    )
    with pytest.raises(ValueError, match="max_duration_minutes"):
        loader.load(video)


def test_loader_factory_exposes_video_only_when_feature_is_enabled(monkeypatch):
    monkeypatch.setattr(
        "src.libs.loader.video_loader.shutil.which",
        lambda name: name,
    )

    assert ".mp4" not in LoaderFactory.get_supported_extensions(_settings(False))
    assert ".mp4" in LoaderFactory.get_supported_extensions(_settings(True))
    assert isinstance(
        LoaderFactory.get_loader("movie.mp4", settings=_settings(True)),
        VideoLoader,
    )
