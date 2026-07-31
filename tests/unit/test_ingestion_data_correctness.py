"""Regression tests for ingestion data-correctness defects (audit batch 2).

Each test pins one behaviour that was silently wrong: tenant identity being
dropped on the way into the worker, one tenant reading another's job, deleted
documents that could never be re-ingested, resets that missed the live index,
duplicate postings on re-ingest, and collection-blind duplicate detection.

All offline: no embeddings, no LLM, no network.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from src.ingestion.storage.sqlite_document_version_store import SQLiteDocumentVersionStore
from src.ingestion.task_queue import IngestionJobStore, IngestionTaskQueue
from src.libs.loader.file_integrity import SQLiteIntegrityChecker
from src.security.context import RequestContext


# ── P0-3: tenant identity must survive the queue hop ────────────────────

class TestQueueCarriesTenantIdentity:
    def test_create_job_persists_submitting_tenant(self, tmp_path: Path) -> None:
        store = IngestionJobStore(tmp_path / "jobs.db")
        context = RequestContext(tenant_id="team-a", user_id="alice", authenticated=True)

        job_id = store.create_job(
            file_path="doc.txt", collection="default", request_context=context
        )

        record = store.get_job(job_id)
        assert record is not None
        assert record["tenant_id"] == "team-a"
        assert record["user_id"] == "alice"

    def test_job_without_context_records_no_owner(self, tmp_path: Path) -> None:
        store = IngestionJobStore(tmp_path / "jobs.db")

        job_id = store.create_job(file_path="doc.txt", collection="default")

        record = store.get_job(job_id)
        assert record is not None
        assert record["tenant_id"] is None

    def test_list_jobs_filters_by_tenant(self, tmp_path: Path) -> None:
        store = IngestionJobStore(tmp_path / "jobs.db")
        store.create_job(
            file_path="a.txt",
            collection="default",
            request_context=RequestContext(tenant_id="team-a"),
        )
        store.create_job(
            file_path="b.txt",
            collection="default",
            request_context=RequestContext(tenant_id="team-b"),
        )

        team_a = store.list_jobs(tenant_id="team-a")

        assert [row["file_path"] for row in team_a] == ["a.txt"]

    def test_pipeline_receives_the_submitting_context(self, tmp_path: Path) -> None:
        """The worker must build the pipeline with the caller's identity.

        Without this the pipeline falls back to the local-dev tenant and every
        document, whoever uploaded it, is stamped with the same tenant.
        """
        seen: dict[str, Any] = {}

        class RecordingQueue(IngestionTaskQueue):
            def _run_pipeline(  # type: ignore[override]
                self, file_path, collection, force, trace, on_progress, *, request_context=None
            ):
                seen["request_context"] = request_context
                from src.ingestion.pipeline import PipelineResult

                return PipelineResult(success=True, file_path=file_path)

        source = tmp_path / "doc.txt"
        source.write_text("hello", encoding="utf-8")
        queue = RecordingQueue(
            settings=_MinimalSettings(tmp_path),
            store=IngestionJobStore(tmp_path / "jobs.db"),
            max_workers=1,
        )
        context = RequestContext(tenant_id="team-a", user_id="alice", authenticated=True)

        try:
            job_id = queue.submit_file(source, collection="docs", request_context=context)
            queue.wait(job_id, timeout=30)
        finally:
            queue.shutdown()

        assert seen["request_context"] is not None
        assert seen["request_context"].tenant_id == "team-a"
        assert seen["request_context"].user_id == "alice"


class _MinimalSettings:
    """Just enough settings surface for IngestionTaskQueue construction."""

    def __init__(self, tmp_path: Path) -> None:
        self.ingestion = type(
            "Ingestion",
            (),
            {
                "concurrent_upload": {
                    "enabled": True,
                    "max_workers": 1,
                    "job_db_path": str(tmp_path / "jobs.db"),
                    "upload_dir": str(tmp_path / "uploads"),
                }
            },
        )()


# ── P1-1: a tenant must not read another tenant's job ───────────────────

class TestIngestionJobIsolation:
    @staticmethod
    def _service(tmp_path: Path):
        from src.core.ingestion_service import IngestionService

        class QueueStub:
            def __init__(self, store: IngestionJobStore) -> None:
                self.store = store

            def get_job(self, job_id: str):
                return self.store.get_job(job_id)

            def list_jobs(self, **kwargs: Any):
                return self.store.list_jobs(**kwargs)

        store = IngestionJobStore(tmp_path / "jobs.db")
        return IngestionService(queue=QueueStub(store)), store

    def test_other_tenants_job_is_reported_missing(self, tmp_path: Path) -> None:
        from src.api.errors import APIError

        service, store = self._service(tmp_path)
        job_id = store.create_job(
            file_path="secret.pdf",
            collection="private",
            request_context=RequestContext(tenant_id="team-a"),
        )

        with pytest.raises(APIError) as excinfo:
            asyncio.run(service.get_job(job_id, RequestContext(tenant_id="team-b")))

        # NOT_FOUND rather than TENANT_MISMATCH: a mismatch code would confirm
        # that the job id exists.
        assert excinfo.value.error_code == "INGESTION_JOB_NOT_FOUND"

    def test_owner_can_still_read_its_own_job(self, tmp_path: Path) -> None:
        service, store = self._service(tmp_path)
        job_id = store.create_job(
            file_path="mine.pdf",
            collection="docs",
            request_context=RequestContext(tenant_id="team-a"),
        )

        record = asyncio.run(service.get_job(job_id, RequestContext(tenant_id="team-a")))

        assert record["job_id"] == job_id
        assert record["file_path"] == "mine.pdf"

    def test_unowned_legacy_job_is_not_granted_to_any_tenant(self, tmp_path: Path) -> None:
        from src.api.errors import APIError

        service, store = self._service(tmp_path)
        job_id = store.create_job(file_path="legacy.pdf", collection="docs")

        with pytest.raises(APIError):
            asyncio.run(service.get_job(job_id, RequestContext(tenant_id="team-a")))

    def test_list_jobs_excludes_other_tenants(self, tmp_path: Path) -> None:
        service, store = self._service(tmp_path)
        store.create_job(
            file_path="a.pdf",
            collection="docs",
            request_context=RequestContext(tenant_id="team-a"),
        )
        store.create_job(
            file_path="b.pdf",
            collection="docs",
            request_context=RequestContext(tenant_id="team-b"),
        )

        jobs = asyncio.run(service.list_jobs(RequestContext(tenant_id="team-a")))

        assert [job["file_path"] for job in jobs] == ["a.pdf"]


# ── P0-4: deleting a document must retire its versions ──────────────────

class TestDeleteRetiresVersions:
    @staticmethod
    def _store_with_active_version(tmp_path: Path, content_hash: str = "hash-1"):
        store = SQLiteDocumentVersionStore(db_path=tmp_path / "versions.db")
        record = store.get_or_create_record(
            tenant_id="team-a",
            source_id="default",
            external_document_id="/docs/report.pdf",
            document_id="doc-1",
        )
        version = store.create_version(
            document_id=record.document_id,
            content_hash=content_hash,
            metadata_hash="meta-1",
            parser_version="p1",
            chunker_version="c1",
            embedding_model="e1",
        )
        store.mark_version_active(version.version_id)
        store.activate_version(record.document_id, version.version_id)
        return store, record, version

    def test_delete_by_content_hash_marks_versions_deleted(self, tmp_path: Path) -> None:
        store, record, version = self._store_with_active_version(tmp_path)

        affected = store.delete_versions_by_content_hash("hash-1")

        assert affected == [record.document_id]
        statuses = {v.version_id: v.status for v in store.list_versions(record.document_id)}
        assert statuses[version.version_id] == "deleted"

    def test_document_record_is_retired_when_no_version_remains(self, tmp_path: Path) -> None:
        store, record, _ = self._store_with_active_version(tmp_path)

        store.delete_versions_by_content_hash("hash-1")

        refreshed = store.get_record(record.document_id)
        assert refreshed is not None
        assert refreshed.current_version_id is None
        assert refreshed.status == "deleted"

    def test_reingest_after_delete_is_not_skipped(self, tmp_path: Path) -> None:
        """The whole point: the fingerprint must no longer look 'active'."""
        store, record, _ = self._store_with_active_version(tmp_path)
        fingerprint = dict(
            document_id=record.document_id,
            content_hash="hash-1",
            metadata_hash="meta-1",
            parser_version="p1",
            chunker_version="c1",
            embedding_model="e1",
        )
        assert store.find_existing_version(**fingerprint).status == "active"

        store.delete_versions_by_content_hash("hash-1")

        found = store.find_existing_version(**fingerprint)
        # The pipeline only short-circuits on status == "active"; anything else
        # (including a deleted row it will reset) lets ingestion proceed.
        assert found is None or found.status != "active"

    def test_unknown_hash_is_a_no_op(self, tmp_path: Path) -> None:
        store, _, _ = self._store_with_active_version(tmp_path)

        assert store.delete_versions_by_content_hash("does-not-exist") == []

    def test_document_manager_retires_versions_on_delete(self, tmp_path: Path) -> None:
        from src.ingestion.document_manager import DocumentManager

        store, record, _ = self._store_with_active_version(tmp_path, content_hash="abc123")

        class Stub:
            def delete_by_metadata(self, *a: Any, **k: Any) -> int:
                return 0

            def remove_document(self, *a: Any, **k: Any) -> int:
                return 0

            def list_images(self, *a: Any, **k: Any) -> list:
                return []

            def remove_record(self, *a: Any, **k: Any) -> bool:
                return True

        stub = Stub()
        manager = DocumentManager(stub, stub, stub, stub, version_store=store)

        result = manager.delete_document("/docs/report.pdf", "default", source_hash="abc123")

        assert result.success
        statuses = [v.status for v in store.list_versions(record.document_id)]
        assert statuses == ["deleted"]


# ── P1-18: duplicate detection must be per collection ───────────────────

class TestCollectionScopedDuplicateDetection:
    def test_same_file_can_be_ingested_into_a_second_collection(self, tmp_path: Path) -> None:
        checker = SQLiteIntegrityChecker(db_path=str(tmp_path / "history.db"))
        checker.mark_success("hash-1", "/docs/report.pdf", "contracts")

        assert checker.should_skip("hash-1", "contracts") is True
        assert checker.should_skip("hash-1", "invoices") is False

    def test_records_for_both_collections_coexist(self, tmp_path: Path) -> None:
        checker = SQLiteIntegrityChecker(db_path=str(tmp_path / "history.db"))
        checker.mark_success("hash-1", "/docs/report.pdf", "contracts")
        checker.mark_success("hash-1", "/docs/report.pdf", "invoices")

        assert checker.should_skip("hash-1", "contracts") is True
        assert checker.should_skip("hash-1", "invoices") is True

    def test_remove_record_can_target_one_collection(self, tmp_path: Path) -> None:
        checker = SQLiteIntegrityChecker(db_path=str(tmp_path / "history.db"))
        checker.mark_success("hash-1", "/docs/report.pdf", "contracts")
        checker.mark_success("hash-1", "/docs/report.pdf", "invoices")

        assert checker.remove_record("hash-1", "contracts") is True

        assert checker.should_skip("hash-1", "contracts") is False
        assert checker.should_skip("hash-1", "invoices") is True

    def test_legacy_database_is_migrated_in_place(self, tmp_path: Path) -> None:
        """A pre-existing DB keyed on file_hash alone must survive the upgrade."""
        import sqlite3

        db_path = tmp_path / "history.db"
        conn = sqlite3.connect(db_path)
        conn.execute(
            """
            CREATE TABLE ingestion_history (
                file_hash TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                status TEXT NOT NULL,
                collection TEXT,
                error_msg TEXT,
                processed_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO ingestion_history VALUES ('old-hash', '/a.pdf', 'success', 'legacy', NULL, 'now', 'now')"
        )
        conn.commit()
        conn.close()

        checker = SQLiteIntegrityChecker(db_path=str(db_path))

        assert checker.should_skip("old-hash", "legacy") is True
        assert checker.should_skip("old-hash", "other") is False
        # And the new key now accepts a second collection for the same hash.
        checker.mark_success("old-hash", "/a.pdf", "other")
        assert checker.should_skip("old-hash", "other") is True


# ── P1-17: re-ingest must not duplicate sparse postings ─────────────────

class TestSparsePostingsDedupeOnReingest:
    @staticmethod
    def _stats(chunk_ids: list[str]) -> list[dict[str, Any]]:
        return [
            {"chunk_id": cid, "term_frequencies": {"alpha": 2, "beta": 1}, "doc_length": 3}
            for cid in chunk_ids
        ]

    @staticmethod
    def _postings(indexer: Any, term: str = "alpha") -> list:
        return indexer._index[term]["postings"]

    def test_reingest_of_changed_content_drops_the_old_version(self, tmp_path: Path) -> None:
        """The real scenario: a file is edited and ingested again.

        Its content hash changes, so the new chunk IDs share no prefix with the
        old ones. Passing the new hash as doc_id cannot remove the old postings
        -- the previous hash has to be removed explicitly, which is what the
        pipeline now does via ``get_hash_by_path``.
        """
        from src.ingestion.storage.bm25_indexer import BM25Indexer

        old_hash, new_hash = "a" * 64, "b" * 64
        indexer = BM25Indexer(index_dir=str(tmp_path / "bm25"))

        indexer.add_documents(
            self._stats([f"{old_hash}::c0000"]), collection="default", doc_id=old_hash
        )
        # What the pipeline does now: retire the previous version first.
        indexer.remove_document(old_hash, "default")
        indexer.add_documents(
            self._stats([f"{new_hash}::c0000"]), collection="default", doc_id=new_hash
        )

        chunk_ids = {p["chunk_id"] for p in self._postings(indexer)}
        assert chunk_ids == {f"{new_hash}::c0000"}, "stale version must not survive"

    def test_without_removal_the_old_version_lingers(self, tmp_path: Path) -> None:
        """Pins why the extra removal is needed, not just the doc_id fix."""
        from src.ingestion.storage.bm25_indexer import BM25Indexer

        old_hash, new_hash = "a" * 64, "b" * 64
        indexer = BM25Indexer(index_dir=str(tmp_path / "bm25"))

        indexer.add_documents(
            self._stats([f"{old_hash}::c0000"]), collection="default", doc_id=old_hash
        )
        indexer.add_documents(
            self._stats([f"{new_hash}::c0000"]), collection="default", doc_id=new_hash
        )

        chunk_ids = {p["chunk_id"] for p in self._postings(indexer)}
        assert chunk_ids == {f"{old_hash}::c0000", f"{new_hash}::c0000"}

    def test_forced_reingest_of_identical_content_replaces_postings(self, tmp_path: Path) -> None:
        from src.ingestion.storage.bm25_indexer import BM25Indexer

        content_hash = "c" * 64
        indexer = BM25Indexer(index_dir=str(tmp_path / "bm25"))
        stats = self._stats([f"{content_hash}::c0000", f"{content_hash}::c0001"])

        indexer.add_documents(stats, collection="default", doc_id=content_hash)
        indexer.add_documents(stats, collection="default", doc_id=content_hash)

        assert len(self._postings(indexer)) == 2, "re-ingest must replace, not append"

    def test_integrity_checker_reports_previous_hash_for_path(self, tmp_path: Path) -> None:
        """The lookup the pipeline relies on to find the prior version."""
        checker = SQLiteIntegrityChecker(db_path=str(tmp_path / "history.db"))
        checker.mark_success("old-hash", "/docs/report.pdf", "docs")

        assert checker.get_hash_by_path("/docs/report.pdf", "docs") == "old-hash"
        assert checker.get_hash_by_path("/docs/absent.pdf", "docs") is None
