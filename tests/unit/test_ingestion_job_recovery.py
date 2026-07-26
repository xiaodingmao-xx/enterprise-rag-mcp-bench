"""Jobs orphaned by a killed process must not stay 'running' forever.

Work is dispatched to an in-process ThreadPoolExecutor, so its futures die
with the process while the SQLite rows keep claiming to be in progress. The
dashboard then shows a job that will never finish and never reports an error.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.ingestion.task_queue import IngestionJobStore, IngestionTaskQueue


def _aged(store: IngestionJobStore, job_id: str, *, minutes: int) -> None:
    """Backdate a job's updated_at to simulate a worker that stopped."""
    stamp = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
    store.update_job(job_id, updated_at=stamp)


@pytest.fixture
def store(tmp_path: Path) -> IngestionJobStore:
    return IngestionJobStore(str(tmp_path / "jobs.db"))


class TestReclaimStaleJobs:
    def test_a_stalled_running_job_is_failed(self, store: IngestionJobStore) -> None:
        job_id = store.create_job(file_path="doc.txt", collection="default")
        store.mark_running(job_id, "trace-1")
        _aged(store, job_id, minutes=60)

        assert store.reclaim_stale_jobs(stale_after_seconds=1800) == [job_id]

        job = store.get_job(job_id)
        assert job["status"] == "failed"
        assert "Interrupted" in job["error"]
        assert job["finished_at"]

    def test_a_job_reporting_progress_is_left_alone(self, store: IngestionJobStore) -> None:
        """Another live process may share this database."""
        job_id = store.create_job(file_path="doc.txt", collection="default")
        store.mark_running(job_id, "trace-1")
        _aged(store, job_id, minutes=60)
        store.update_progress(job_id, "embedding", 4, 7)

        assert store.reclaim_stale_jobs(stale_after_seconds=1800) == []
        assert store.get_job(job_id)["status"] == "running"

    def test_a_stalled_queued_job_is_also_reclaimed(self, store: IngestionJobStore) -> None:
        """A process can die between create_job and the executor picking it up."""
        job_id = store.create_job(file_path="doc.txt", collection="default")
        _aged(store, job_id, minutes=60)

        assert store.reclaim_stale_jobs(stale_after_seconds=1800) == [job_id]
        assert store.get_job(job_id)["status"] == "failed"

    def test_finished_jobs_are_never_touched(self, store: IngestionJobStore) -> None:
        done = store.create_job(file_path="ok.txt", collection="default")
        store.mark_running(done, "trace-1")
        store.mark_finished(done, status="succeeded")
        _aged(store, done, minutes=60)

        failed = store.create_job(file_path="bad.txt", collection="default")
        store.mark_failed(failed, "original error")
        _aged(store, failed, minutes=60)

        assert store.reclaim_stale_jobs(stale_after_seconds=1800) == []
        assert store.get_job(done)["status"] == "succeeded"
        assert store.get_job(failed)["error"] == "original error"

    def test_recent_jobs_are_within_the_window(self, store: IngestionJobStore) -> None:
        job_id = store.create_job(file_path="doc.txt", collection="default")
        store.mark_running(job_id, "trace-1")

        assert store.reclaim_stale_jobs(stale_after_seconds=1800) == []
        assert store.get_job(job_id)["status"] == "running"

    def test_reclaiming_twice_is_a_no_op(self, store: IngestionJobStore) -> None:
        job_id = store.create_job(file_path="doc.txt", collection="default")
        store.mark_running(job_id, "trace-1")
        _aged(store, job_id, minutes=60)

        assert store.reclaim_stale_jobs(stale_after_seconds=1800) == [job_id]
        assert store.reclaim_stale_jobs(stale_after_seconds=1800) == []


class TestQueueReclaimsOnStartup:
    def _settings(self, tmp_path: Path, **overrides):
        config = {
            "enabled": True,
            "max_workers": 1,
            "job_db_path": str(tmp_path / "jobs.db"),
            "upload_dir": str(tmp_path / "uploads"),
            **overrides,
        }
        return SimpleNamespace(ingestion=SimpleNamespace(concurrent_upload=config))

    def test_a_new_process_closes_out_the_previous_one(self, tmp_path: Path) -> None:
        settings = self._settings(tmp_path)
        first = IngestionTaskQueue(settings=settings, runner=lambda *a, **k: None)
        job_id = first.store.create_job(file_path="doc.txt", collection="default")
        first.store.mark_running(job_id, "trace-1")
        _aged(first.store, job_id, minutes=60)
        first.shutdown(wait=False)

        # A fresh queue over the same database stands in for a restart.
        second = IngestionTaskQueue(settings=settings, runner=lambda *a, **k: None)
        try:
            assert second.reclaimed_on_start == [job_id]
            assert second.store.get_job(job_id)["status"] == "failed"
        finally:
            second.shutdown(wait=False)

    def test_startup_does_not_disturb_fresh_jobs(self, tmp_path: Path) -> None:
        settings = self._settings(tmp_path)
        first = IngestionTaskQueue(settings=settings, runner=lambda *a, **k: None)
        job_id = first.store.create_job(file_path="doc.txt", collection="default")
        first.store.mark_running(job_id, "trace-1")
        first.shutdown(wait=False)

        second = IngestionTaskQueue(settings=settings, runner=lambda *a, **k: None)
        try:
            assert second.reclaimed_on_start == []
            assert second.store.get_job(job_id)["status"] == "running"
        finally:
            second.shutdown(wait=False)

    def test_a_store_without_reclamation_does_not_break_startup(self, tmp_path: Path) -> None:
        class _BareStore:
            def __init__(self) -> None:
                self.jobs: dict = {}

        queue = IngestionTaskQueue(
            settings=self._settings(tmp_path),
            store=_BareStore(),
            runner=lambda *a, **k: None,
        )
        try:
            assert queue.reclaimed_on_start == []
        finally:
            queue.shutdown(wait=False)
