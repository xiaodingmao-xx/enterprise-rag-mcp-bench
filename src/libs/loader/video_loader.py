"""Video loader with ffmpeg keyframes and faster-whisper ASR."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader


@dataclass(frozen=True)
class TranscriptSegment:
    start_ms: int
    end_ms: int
    text: str


class FasterWhisperTranscriber:
    """Lazy CPU/GPU ASR adapter."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(
                "faster-whisper is required when video_ingestion is enabled"
            ) from exc
        self.model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
        )

    @staticmethod
    def available() -> bool:
        return shutil.which("ffmpeg") is not None and (
            __import__("importlib").util.find_spec("faster_whisper") is not None
        )

    def transcribe(self, path: str | Path) -> list[TranscriptSegment]:
        segments, _ = self.model.transcribe(str(path), vad_filter=True)
        return [
            TranscriptSegment(
                start_ms=round(segment.start * 1000),
                end_ms=round(segment.end * 1000),
                text=str(segment.text).strip(),
            )
            for segment in segments
            if str(segment.text).strip()
        ]


class VideoLoader(BaseLoader):
    """Convert a video into timestamped text and representative frame metadata."""

    SUPPORTED_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm"}

    def __init__(
        self,
        *,
        settings: Any,
        output_dir: str | Path | None = None,
        command_runner: Callable[[list[str]], Any] | None = None,
        duration_probe: Callable[[Path], int] | None = None,
        scene_detector: Callable[[Path], list[tuple[int, int]]] | None = None,
        transcriber: Any = None,
        ffmpeg_path: str | None = "auto",
    ) -> None:
        config = settings.video_ingestion
        if not config.enabled:
            raise ValueError("Video ingestion is disabled in settings")
        resolved_ffmpeg = (
            shutil.which("ffmpeg") if ffmpeg_path == "auto" else ffmpeg_path
        )
        if not resolved_ffmpeg:
            raise RuntimeError(
                "ffmpeg was not found; install it before ingesting video files"
            )
        self.ffmpeg_path = resolved_ffmpeg
        self.ffprobe_path = shutil.which("ffprobe") or "ffprobe"
        self.output_dir = Path(output_dir or config.output_dir)
        self.frame_interval_ms = round(float(config.frame_interval_seconds) * 1000)
        self.max_duration_ms = round(float(config.max_duration_minutes) * 60_000)
        self._command_runner = command_runner or self._run_command
        self._duration_probe = duration_probe or self._probe_duration
        self._scene_detector = scene_detector or self._detect_scenes
        self._transcriber = transcriber
        self._asr_config = config

    def load(self, file_path: str | Path) -> Document:
        path = self._validate_file(file_path)
        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported video extension: {path.suffix}")
        duration_ms = int(self._duration_probe(path))
        if duration_ms > self.max_duration_ms:
            raise ValueError(
                f"Video exceeds max_duration_minutes="
                f"{self.max_duration_ms / 60_000:g}"
            )
        doc_hash = self._compute_file_hash(path)[:16]
        destination = self.output_dir / doc_hash
        destination.mkdir(parents=True, exist_ok=True)
        scenes = self._scene_detector(path)
        timestamps = (
            [round((start + end) / 2) for start, end in scenes]
            if scenes
            else list(range(0, max(duration_ms, 1), self.frame_interval_ms))
        )
        images = [
            self._extract_frame(path, destination, doc_hash, index, timestamp)
            for index, timestamp in enumerate(timestamps)
        ]
        transcriber = self._transcriber or FasterWhisperTranscriber(
            self._asr_config.asr_model,
            device=self._asr_config.device,
            compute_type=self._asr_config.compute_type,
        )
        segments = transcriber.transcribe(path)
        text_lines = [
            f"[{item.start_ms / 1000:.3f}s-{item.end_ms / 1000:.3f}s] {item.text}"
            for item in segments
        ]
        text_lines.extend(f"[IMAGE: {item['id']}]" for item in images)
        return Document(
            id=f"video_{doc_hash}",
            text="\n".join(text_lines),
            metadata={
                "source_path": str(path),
                "video_source": str(path),
                "doc_type": "video",
                "duration_ms": duration_ms,
                "images": images,
                "transcript_segments": [
                    {
                        **asdict(item),
                        "video_source": str(path),
                        "modality": "video_transcript",
                    }
                    for item in segments
                ],
            },
        )

    def _extract_frame(
        self,
        video: Path,
        destination: Path,
        doc_hash: str,
        index: int,
        timestamp_ms: int,
    ) -> dict[str, Any]:
        frame_id = f"{doc_hash}_frame_{index:04d}"
        output = destination / f"{frame_id}.png"
        self._command_runner(
            [
                self.ffmpeg_path,
                "-y",
                "-ss",
                f"{timestamp_ms / 1000:.3f}",
                "-i",
                str(video),
                "-frames:v",
                "1",
                str(output),
            ]
        )
        return {
            "id": frame_id,
            "path": str(output),
            "page": 0,
            "video_source": str(video),
            "timestamp_ms": timestamp_ms,
            "start_ms": timestamp_ms,
            "end_ms": timestamp_ms,
            "shot_id": index,
            "modality": "video_frame",
        }

    def _probe_duration(self, path: Path) -> int:
        result = subprocess.run(
            [
                self.ffprobe_path,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        seconds = float(json.loads(result.stdout)["format"]["duration"])
        return round(seconds * 1000)

    @staticmethod
    def _detect_scenes(path: Path) -> list[tuple[int, int]]:
        try:
            from scenedetect import ContentDetector, SceneManager, open_video
        except ImportError:
            return []
        video = open_video(str(path))
        manager = SceneManager()
        manager.add_detector(ContentDetector())
        manager.detect_scenes(video)
        return [
            (round(start.get_seconds() * 1000), round(end.get_seconds() * 1000))
            for start, end in manager.get_scene_list()
        ]

    @staticmethod
    def _run_command(command: list[str]) -> None:
        subprocess.run(command, check=True, capture_output=True)
