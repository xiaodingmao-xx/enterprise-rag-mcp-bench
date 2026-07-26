"""P0-5 regression: the ingestion API must not read arbitrary server files.

``POST /v1/ingestion/jobs`` accepts a ``file_path``. Before this boundary
existed the service only checked that the path was a file, so any
authenticated tenant could submit ``config/settings.yaml`` or ``.env``, have
it chunked and embedded, and then read the credentials back out through an
ordinary retrieval query.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.api.errors import APIError
from src.core.ingestion_service import IngestionService
from src.security.context import RequestContext


class _RecordingQueue:
    """Minimal queue stand-in that records what it was asked to ingest."""

    def __init__(self, upload_dir: Path) -> None:
        self.upload_dir = upload_dir
        self.submitted: list[Path] = []

    def submit_file(self, path, **kwargs):
        self.submitted.append(Path(path))
        return "job-1"

    def get_job(self, job_id):  # pragma: no cover - not exercised here
        return None

    def list_jobs(self, **kwargs):  # pragma: no cover - not exercised here
        return []


@pytest.fixture
def upload_dir(tmp_path: Path) -> Path:
    d = tmp_path / "uploads"
    d.mkdir()
    return d


@pytest.fixture
def queue(upload_dir: Path) -> _RecordingQueue:
    return _RecordingQueue(upload_dir)


@pytest.fixture
def service(queue: _RecordingQueue) -> IngestionService:
    return IngestionService(SimpleNamespace(), queue=queue)


@pytest.fixture
def context() -> RequestContext:
    return RequestContext(tenant_id="tenant-a", user_id="alice", authenticated=True)


def _create(service: IngestionService, payload: dict, context: RequestContext):
    return asyncio.run(service.create_job(payload, context))


class TestPathOutsideUploadRootIsRejected:
    def test_secret_file_elsewhere_on_disk_is_refused(
        self, service: IngestionService, queue: _RecordingQueue, context: RequestContext, tmp_path: Path
    ) -> None:
        secret = tmp_path / "settings.yaml"
        secret.write_text("api_key: sk-do-not-index", encoding="utf-8")

        with pytest.raises(APIError) as excinfo:
            _create(service, {"file_path": str(secret)}, context)

        assert excinfo.value.error_code == "VALIDATION_ERROR"
        assert queue.submitted == []

    def test_traversal_out_of_the_root_is_refused(
        self, service: IngestionService, queue: _RecordingQueue, context: RequestContext, tmp_path: Path
    ) -> None:
        secret = tmp_path / "escaped.txt"
        secret.write_text("secret", encoding="utf-8")
        traversal = queue.upload_dir / ".." / "escaped.txt"

        with pytest.raises(APIError) as excinfo:
            _create(service, {"file_path": str(traversal)}, context)

        assert excinfo.value.error_code == "VALIDATION_ERROR"
        assert queue.submitted == []

    def test_rejection_does_not_reveal_whether_the_path_exists(
        self, service: IngestionService, context: RequestContext, tmp_path: Path
    ) -> None:
        """A real file and an imaginary one outside the root look identical."""
        real = tmp_path / "real.txt"
        real.write_text("x", encoding="utf-8")
        missing = tmp_path / "no-such-file.txt"

        errors = []
        for candidate in (real, missing):
            with pytest.raises(APIError) as excinfo:
                _create(service, {"file_path": str(candidate)}, context)
            errors.append((excinfo.value.error_code, str(excinfo.value)))

        assert errors[0] == errors[1]


class TestPathInsideUploadRootIsAccepted:
    def test_staged_file_is_submitted(
        self, service: IngestionService, queue: _RecordingQueue, context: RequestContext
    ) -> None:
        staged = queue.upload_dir / "report.txt"
        staged.write_text("hello", encoding="utf-8")

        _create(service, {"file_path": str(staged)}, context)

        assert queue.submitted == [staged.resolve()]

    def test_nested_subdirectory_is_allowed(
        self, service: IngestionService, queue: _RecordingQueue, context: RequestContext
    ) -> None:
        nested = queue.upload_dir / "2026" / "q3"
        nested.mkdir(parents=True)
        staged = nested / "report.txt"
        staged.write_text("hello", encoding="utf-8")

        _create(service, {"file_path": str(staged)}, context)

        assert queue.submitted == [staged.resolve()]

    def test_missing_file_inside_the_root_reports_not_found(
        self, service: IngestionService, queue: _RecordingQueue, context: RequestContext
    ) -> None:
        absent = queue.upload_dir / "never-written.txt"

        with pytest.raises(APIError) as excinfo:
            _create(service, {"file_path": str(absent)}, context)

        assert excinfo.value.error_code == "INGESTION_FAILED"
        assert queue.submitted == []

    def test_inline_content_still_lands_in_the_upload_dir(
        self, service: IngestionService, queue: _RecordingQueue, context: RequestContext
    ) -> None:
        """The content branch was always safe; it must stay that way."""
        _create(service, {"content": "hello", "filename": "note.txt"}, context)

        assert len(queue.submitted) == 1
        assert queue.submitted[0].is_relative_to(queue.upload_dir.resolve())
