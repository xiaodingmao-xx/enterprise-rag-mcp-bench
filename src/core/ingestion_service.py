"""Core ingestion-job facade backed by the existing local task queue."""

from __future__ import annotations

import asyncio
import functools
import re
import uuid
from pathlib import Path
from typing import Any

from src.api.errors import APIError
from src.core.settings import Settings, resolve_path
from src.security.context import RequestContext


def resolve_uploaded_file(file_path: str, upload_dir: str | Path) -> Path:
    """Resolve one existing file contained by the configured upload root."""
    root = Path(upload_dir).resolve()
    try:
        path = Path(file_path).resolve()
    except OSError as exc:
        raise APIError("VALIDATION_ERROR", "The upload path is not valid") from exc
    if not path.is_relative_to(root):
        raise APIError(
            "VALIDATION_ERROR",
            "file_path must point inside the configured ingestion directory",
        )
    if not path.is_file():
        raise APIError("INGESTION_FAILED", "The uploaded file was not found")
    return path


class IngestionService:
    def __init__(self, settings: Settings | Any = None, *, queue: Any = None) -> None:
        self.settings = settings
        self.queue = queue
        self._jobs: dict[str, dict[str, Any]] = {}

    def _get_queue(self) -> Any:
        if self.queue is None:
            from src.ingestion.task_queue import get_default_ingestion_queue

            self.queue = get_default_ingestion_queue(self.settings)
        return self.queue

    async def create_job(self, payload: dict[str, Any], context: RequestContext) -> dict[str, Any]:
        content = payload.get("content")
        file_path = payload.get("file_path")
        if not content and not file_path:
            raise APIError("VALIDATION_ERROR", "Either content or file_path is required")
        collection = str(payload.get("collection_id") or "default")
        job_id = uuid.uuid4().hex
        record = {
            "job_id": job_id,
            "tenant_id": str(context.tenant_id or "local"),
            "collection": collection,
            "status": "queued",
            "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        }
        self._jobs[job_id] = record

        try:
            queue = self._get_queue()
            if content:
                safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(payload.get("filename") or "document.txt"))
                upload_dir = Path(getattr(queue, "upload_dir", resolve_path("./data/uploads/ingestion")))
                upload_dir.mkdir(parents=True, exist_ok=True)
                path = upload_dir / f"{job_id}_{safe_name}"
                path.write_text(str(content), encoding="utf-8")
            else:
                path = self._resolve_ingestable_path(str(file_path), queue)
            queue_job_id = await asyncio.to_thread(
                functools.partial(
                    queue.submit_file,
                    path,
                    collection=collection,
                    force=bool(payload.get("force", False)),
                    original_name=str(payload.get("filename") or path.name),
                    request_context=context,
                )
            )
            if queue_job_id != job_id:
                self._jobs[queue_job_id] = {**record, "job_id": queue_job_id}
                self._jobs.pop(job_id, None)
                job_id = queue_job_id
        except APIError:
            self._jobs[job_id]["status"] = "failed"
            raise
        except Exception as exc:
            self._jobs[job_id]["status"] = "failed"
            raise APIError("INGESTION_FAILED", "Unable to create ingestion job") from exc
        return dict(self._jobs[job_id])

    @staticmethod
    def _resolve_ingestable_path(file_path: str, queue: Any) -> Path:
        """Resolve ``file_path`` to a real file inside the upload directory.

        Without this check the endpoint is a server-side file read: any
        authenticated tenant could submit ``config/settings.yaml`` or ``.env``
        and then retrieve the credentials back out through an ordinary query.
        The upload directory is the same root the inline-content branch writes
        into, so a caller wanting to ingest a server-side file stages it there.

        Resolution happens before the containment test so that ``..`` segments
        and symlinks cannot escape the root.
        """
        root = Path(
            getattr(queue, "upload_dir", None) or resolve_path("./data/uploads/ingestion")
        )
        return resolve_uploaded_file(file_path, root)

    async def get_job(self, job_id: str, context: RequestContext) -> dict[str, Any]:
        record = self._jobs.get(job_id)
        if self.queue is not None:
            raw = await asyncio.to_thread(self.queue.get_job, job_id)
            if raw is not None:
                # Never restamp the caller's tenant onto a persisted job: that
                # would make the ownership check below unconditionally pass.
                record = {**(record or {}), **raw}
        if record is None:
            raise APIError("INGESTION_JOB_NOT_FOUND", "Ingestion job not found")
        if not self._owns_job(record, context):
            # Report as missing rather than as a tenant mismatch so the endpoint
            # cannot be used to probe which job IDs exist.
            raise APIError("INGESTION_JOB_NOT_FOUND", "Ingestion job not found")
        return dict(record)

    async def list_jobs(self, context: RequestContext, *, limit: int = 50) -> list[dict[str, Any]]:
        records: dict[str, dict[str, Any]] = {
            str(job_id): dict(item) for job_id, item in self._jobs.items()
        }
        if self.queue is not None:
            persisted = await asyncio.to_thread(
                functools.partial(
                    self.queue.list_jobs,
                    limit=max(int(limit), 1),
                    tenant_id=context.tenant_id,
                )
            )
            for raw in persisted or []:
                job_id = str(raw.get("job_id"))
                records[job_id] = {**records.get(job_id, {}), **raw}
        return [item for item in records.values() if self._owns_job(item, context)][:limit]

    @staticmethod
    def _owns_job(record: dict[str, Any], context: RequestContext) -> bool:
        """Whether ``context`` may see this job.

        Jobs written before ownership was persisted have no tenant recorded.
        They stay invisible to tenant-scoped callers rather than being granted
        to whoever asks first.
        """
        owner = record.get("tenant_id")
        if owner is None:
            return False
        return str(owner) == str(context.tenant_id)
