"""Background ingestion task queue for concurrent document uploads."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from contextlib import closing
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.core.settings import Settings, load_settings, resolve_path
from src.core.trace import TraceCollector, TraceContext
from src.ingestion.pipeline import IngestionPipeline, PipelineResult
from src.security.context import RequestContext

JobRunner = Callable[
    [str, str, bool, TraceContext, Callable[[str, int, int], None]],
    PipelineResult,
]


logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _context_to_json(context: Optional[RequestContext]) -> Optional[str]:
    """Serialize the identity a worker needs to reproduce the caller's context."""
    if context is None:
        return None
    return json.dumps(
        {
            "tenant_id": context.tenant_id,
            "user_id": context.user_id,
            "roles": list(context.roles),
            "department": context.department,
            "auth_source": context.auth_source,
            "auth_mode": context.auth_mode,
            "authenticated": context.authenticated,
        },
        ensure_ascii=False,
    )


def _context_from_json(payload: Optional[str]) -> Optional[RequestContext]:
    if not payload:
        return None
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return RequestContext(
        tenant_id=data.get("tenant_id"),
        user_id=data.get("user_id"),
        roles=tuple(data.get("roles") or ()),
        department=data.get("department"),
        auth_source=str(data.get("auth_source") or "unknown"),
        authenticated=bool(data.get("authenticated", False)),
        auth_mode=str(data.get("auth_mode") or "unknown"),
    )


class IngestionJobStore:
    """SQLite-backed job state store for background ingestion."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = resolve_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    def create_job(
        self,
        *,
        file_path: str,
        collection: str,
        force: bool = False,
        original_name: Optional[str] = None,
        request_context: Optional[RequestContext] = None,
    ) -> str:
        """Create a queued job, recording who submitted it.

        The owning tenant is persisted rather than inferred at read time, so a
        job can be authorized against its real owner even after a restart.
        """
        job_id = uuid.uuid4().hex
        now = _utc_now()
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO ingestion_jobs (
                    job_id, file_path, original_name, collection, force,
                    status, progress_stage, progress_current, progress_total,
                    trace_id, error, result_json, created_at, started_at,
                    finished_at, updated_at, tenant_id, user_id, context_json
                )
                VALUES (?, ?, ?, ?, ?, 'queued', NULL, 0, 0, NULL, NULL, NULL,
                        ?, NULL, NULL, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    str(file_path),
                    original_name,
                    collection,
                    1 if force else 0,
                    now,
                    now,
                    getattr(request_context, "tenant_id", None),
                    getattr(request_context, "user_id", None),
                    _context_to_json(request_context),
                ),
            )
            conn.commit()
        return job_id

    def mark_running(self, job_id: str, trace_id: str) -> None:
        now = _utc_now()
        self.update_job(
            job_id,
            status="running",
            trace_id=trace_id,
            started_at=now,
            updated_at=now,
        )

    def update_progress(
        self,
        job_id: str,
        stage: str,
        current: int,
        total: int,
    ) -> None:
        self.update_job(
            job_id,
            progress_stage=stage,
            progress_current=int(current),
            progress_total=int(total),
            updated_at=_utc_now(),
        )

    def mark_finished(
        self,
        job_id: str,
        *,
        status: str,
        result: Optional[PipelineResult] = None,
        error: Optional[str] = None,
    ) -> None:
        now = _utc_now()
        result_json = json.dumps(result.to_dict(), ensure_ascii=False) if result else None
        self.update_job(
            job_id,
            status=status,
            error=error,
            result_json=result_json,
            finished_at=now,
            updated_at=now,
        )

    def mark_failed(self, job_id: str, error: str) -> None:
        self.mark_finished(job_id, status="failed", error=error)

    def reclaim_stale_jobs(self, *, stale_after_seconds: int = 1800) -> List[str]:
        """Fail jobs that no live worker can still be running.

        Work is dispatched to an in-process ThreadPoolExecutor, so a killed
        process takes its futures with it while the rows stay 'running'
        forever -- the UI shows a job that will never finish and never errors.

        Liveness is judged by ``updated_at``: the pipeline reports progress at
        each of its seven stages, so an executing job keeps its row fresh. A
        row untouched for ``stale_after_seconds`` is presumed orphaned. The
        window is deliberately generous because another *live* process may
        share this database -- a job still making progress must never be
        reclaimed out from under it.

        Returns the reclaimed job_ids.
        """
        cutoff = (
            datetime.now(timezone.utc) - timedelta(seconds=max(int(stale_after_seconds), 1))
        ).isoformat()
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT job_id FROM ingestion_jobs
                WHERE status IN ('queued', 'running') AND updated_at < ?
                """,
                (cutoff,),
            ).fetchall()
            job_ids = [str(row["job_id"]) for row in rows]
            if job_ids:
                now = _utc_now()
                conn.executemany(
                    """
                    UPDATE ingestion_jobs
                    SET status = 'failed', error = ?, finished_at = ?, updated_at = ?
                    WHERE job_id = ?
                    """,
                    [
                        (
                            "Interrupted: no worker reported progress before the process ended.",
                            now,
                            now,
                            job_id,
                        )
                        for job_id in job_ids
                    ],
                )
                conn.commit()
        return job_ids

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        assignments = ", ".join(f"{key} = ?" for key in fields)
        values = list(fields.values()) + [job_id]
        with closing(self._connect()) as conn:
            conn.execute(
                f"UPDATE ingestion_jobs SET {assignments} WHERE job_id = ?",
                values,
            )
            conn.commit()

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def list_jobs(
        self,
        *,
        collection: Optional[str] = None,
        limit: int = 50,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM ingestion_jobs"
        clauses: List[str] = []
        params: List[Any] = []
        if collection:
            clauses.append("collection = ?")
            params.append(collection)
        if tenant_id is not None:
            clauses.append("tenant_id IS ?")
            params.append(tenant_id)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))
        with closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def _ensure_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingestion_jobs (
                    job_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    original_name TEXT,
                    collection TEXT NOT NULL,
                    force INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    progress_stage TEXT,
                    progress_current INTEGER NOT NULL DEFAULT 0,
                    progress_total INTEGER NOT NULL DEFAULT 0,
                    trace_id TEXT,
                    error TEXT,
                    result_json TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    updated_at TEXT NOT NULL,
                    tenant_id TEXT,
                    user_id TEXT,
                    context_json TEXT
                )
                """
            )
            # Databases created before ownership tracking keep their rows; the
            # added columns stay NULL, which reads as "owner unknown".
            existing = {row["name"] for row in conn.execute("PRAGMA table_info(ingestion_jobs)")}
            for column in ("tenant_id", "user_id", "context_json"):
                if column not in existing:
                    conn.execute(f"ALTER TABLE ingestion_jobs ADD COLUMN {column} TEXT")
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_status
                ON ingestion_jobs(status)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_collection
                ON ingestion_jobs(collection)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_tenant
                ON ingestion_jobs(tenant_id)
                """
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        data["force"] = bool(data.get("force"))
        result_json = data.get("result_json")
        if result_json:
            try:
                data["result"] = json.loads(result_json)
            except json.JSONDecodeError:
                data["result"] = None
        else:
            data["result"] = None
        return data


class IngestionTaskQueue:
    """Thread-pool backed ingestion queue."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        store: Optional[IngestionJobStore] = None,
        max_workers: Optional[int] = None,
        runner: Optional[JobRunner] = None,
        trace_collector: Optional[Any] = None,
    ) -> None:
        self.settings = settings or load_settings()
        config = self._config
        configured_workers = int(config.get("max_workers", 2) or 2)
        enabled = bool(config.get("enabled", True))
        requested_workers = int(max_workers or configured_workers)
        self.max_workers = max(1, requested_workers if enabled else 1)
        self.store = store or IngestionJobStore(
            config.get("job_db_path", "./data/db/ingestion_jobs.db")
        )
        self._runner = runner
        self._trace_collector = trace_collector or TraceCollector()
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="ingestion-worker",
        )
        self._futures: Dict[str, Future[Any]] = {}
        self._futures_lock = threading.Lock()
        self.reclaimed_on_start = self._reclaim_stale_jobs()

    def _reclaim_stale_jobs(self) -> List[str]:
        """Close out jobs orphaned by an earlier process, at startup."""
        timeout = int(self._config.get("stale_job_timeout_seconds", 1800) or 1800)
        try:
            reclaimed = self.store.reclaim_stale_jobs(stale_after_seconds=timeout)
        except (sqlite3.Error, AttributeError):
            # A custom store need not implement reclamation, and a startup
            # sweep must never stop the queue from coming up.
            logger.warning("Could not reclaim stale ingestion jobs", exc_info=True)
            return []
        if reclaimed:
            logger.warning(
                "Marked %d interrupted ingestion job(s) as failed: %s",
                len(reclaimed),
                ", ".join(reclaimed[:10]),
            )
        return reclaimed

    @property
    def _config(self) -> Dict[str, Any]:
        ingestion = getattr(self.settings, "ingestion", None)
        config = getattr(ingestion, "concurrent_upload", {}) if ingestion else {}
        return config if isinstance(config, dict) else {}

    @property
    def upload_dir(self) -> Path:
        return resolve_path(self._config.get("upload_dir", "./data/uploads/ingestion"))

    def submit_file(
        self,
        file_path: str | Path,
        *,
        collection: str = "default",
        force: bool = False,
        original_name: Optional[str] = None,
        request_context: Optional[RequestContext] = None,
    ) -> str:
        """Queue a file for ingestion on behalf of ``request_context``.

        The context is carried into the worker so that ACL metadata is written
        with the submitting tenant. Without it the pipeline falls back to the
        configured local-dev identity and every document lands in one tenant.
        """
        job_id = self.store.create_job(
            file_path=str(file_path),
            collection=collection,
            force=force,
            original_name=original_name,
            request_context=request_context,
        )
        future = self._executor.submit(
            self._run_job,
            job_id,
            str(file_path),
            collection,
            force,
            original_name,
            request_context,
        )
        with self._futures_lock:
            self._futures[job_id] = future
        return job_id

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self.store.get_job(job_id)

    def list_jobs(
        self,
        *,
        collection: Optional[str] = None,
        limit: int = 50,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        return self.store.list_jobs(
            collection=collection,
            limit=limit,
            tenant_id=tenant_id,
        )

    def wait(self, job_id: str, timeout: Optional[float] = None) -> Optional[Any]:
        with self._futures_lock:
            future = self._futures.get(job_id)
        if future is None:
            return None
        return future.result(timeout=timeout)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)

    def _run_job(
        self,
        job_id: str,
        file_path: str,
        collection: str,
        force: bool,
        original_name: Optional[str],
        request_context: Optional[RequestContext] = None,
    ) -> None:
        trace = TraceContext(trace_type="ingestion")
        trace.metadata["job_id"] = job_id
        trace.metadata["source_path"] = original_name or file_path
        trace.metadata["stored_path"] = file_path
        trace.metadata["collection"] = collection
        trace.metadata["source"] = "concurrent_upload_queue"
        if request_context is not None:
            trace.metadata["tenant_id"] = request_context.tenant_id
        self.store.mark_running(job_id, trace.trace_id)

        def on_progress(stage: str, current: int, total: int) -> None:
            self.store.update_progress(job_id, stage, current, total)

        try:
            if self._runner is None:
                result = self._run_pipeline(
                    file_path,
                    collection,
                    force,
                    trace,
                    on_progress,
                    request_context=request_context,
                )
            else:
                # Injected runners keep the original five-argument contract.
                result = self._runner(file_path, collection, force, trace, on_progress)
            self._trace_collector.collect(trace)
            if result.success:
                skipped = result.stages.get("integrity", {}).get("skipped", False)
                self.store.mark_finished(
                    job_id,
                    status="skipped" if skipped else "succeeded",
                    result=result,
                )
            else:
                self.store.mark_finished(
                    job_id,
                    status="failed",
                    result=result,
                    error=result.error,
                )
        except Exception as exc:
            self._trace_collector.collect(trace)
            self.store.mark_failed(job_id, str(exc))

    def _run_pipeline(
        self,
        file_path: str,
        collection: str,
        force: bool,
        trace: TraceContext,
        on_progress: Callable[[str, int, int], None],
        *,
        request_context: Optional[RequestContext] = None,
    ) -> PipelineResult:
        pipeline = IngestionPipeline(
            self.settings,
            collection=collection,
            force=force,
            request_context=request_context,
        )
        try:
            return pipeline.run(file_path, trace=trace, on_progress=on_progress)
        finally:
            close = getattr(pipeline, "close", None)
            if callable(close):
                close()


_default_queue: Optional[IngestionTaskQueue] = None
_default_queue_lock = threading.Lock()


def get_default_ingestion_queue(
    settings: Optional[Settings] = None,
) -> IngestionTaskQueue:
    """Return a process-local default ingestion queue."""
    global _default_queue
    with _default_queue_lock:
        if _default_queue is None:
            _default_queue = IngestionTaskQueue(settings=settings)
        return _default_queue


# The durable backend is exported from the historical queue module so callers
# can migrate incrementally without changing their import path.
from src.ingestion.task_queue_backend import SQLiteTaskQueueBackend  # noqa: E402

TaskQueueBackend = SQLiteTaskQueueBackend


def get_task_queue_backend(settings: Optional[Settings] = None) -> SQLiteTaskQueueBackend:
    """Build the configured local durable queue backend."""
    settings = settings or load_settings()
    ingestion = getattr(settings, "ingestion", None)
    config = getattr(ingestion, "task_queue", {}) if ingestion is not None else {}
    if not isinstance(config, dict):
        config = {}
    backend = str(config.get("backend", "sqlite")).lower()
    if backend != "sqlite":
        raise ValueError(f"Unsupported task queue backend: {backend}; SQLite is the current default")
    return SQLiteTaskQueueBackend(config.get("db_path", "./data/db/ingestion_tasks.db"), config)
