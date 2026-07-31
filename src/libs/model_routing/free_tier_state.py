from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_STATE_VERSION = 1
_REQUIRED_RECORD_FIELDS = {
    "capability",
    "model",
    "exhausted_at",
    "reason_code",
    "configured_expires_at",
}


class FreeTierStateStore:
    """Persist exhausted free-tier models without providing bulk reset."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._warned_corrupt = False
        self._records = self._load()

    def is_exhausted(self, capability: str, model: str) -> bool:
        with self._locked():
            self._records = self._load()
        return any(
            record["capability"] == capability and record["model"] == model
            for record in self._records
        )

    def mark_exhausted(
        self,
        capability: str,
        model: str,
        reason_code: str,
        configured_expires_at: str,
    ) -> None:
        record = {
            "capability": capability,
            "model": model,
            "exhausted_at": datetime.now(timezone.utc).isoformat(),
            "reason_code": reason_code,
            "configured_expires_at": configured_expires_at,
        }
        with self._locked():
            self._records = self._load()
            self._records = [
                existing
                for existing in self._records
                if not (
                    existing["capability"] == capability
                    and existing["model"] == model
                )
            ]
            self._records.append(record)
            self._write()

    def clear_model(self, capability: str, model: str) -> bool:
        with self._locked():
            self._records = self._load()
            retained = [
                record
                for record in self._records
                if not (
                    record["capability"] == capability
                    and record["model"] == model
                )
            ]
            if len(retained) == len(self._records):
                return False
            self._records = retained
            self._write()
            return True

    def _load(self) -> list[dict[str, str]]:
        if not self.path.exists():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            return self._validate_payload(payload)
        except (OSError, TypeError, ValueError):
            if not self._warned_corrupt:
                logger.warning(
                    "Unable to read free-tier state at %s; starting with empty state",
                    self.path,
                )
                self._warned_corrupt = True
            return []

    @staticmethod
    def _validate_payload(payload: Any) -> list[dict[str, str]]:
        if not isinstance(payload, dict) or payload.get("version") != _STATE_VERSION:
            raise ValueError("Unsupported free-tier state format")
        records = payload.get("exhausted")
        if not isinstance(records, list):
            raise ValueError("Invalid free-tier state records")
        validated: list[dict[str, str]] = []
        for record in records:
            if (
                not isinstance(record, dict)
                or not _REQUIRED_RECORD_FIELDS.issubset(record)
                or any(
                    not isinstance(record[field], str)
                    for field in _REQUIRED_RECORD_FIELDS
                )
            ):
                raise ValueError("Invalid free-tier state record")
            validated.append({field: record[field] for field in _REQUIRED_RECORD_FIELDS})
        return validated

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(
            f"{self.path.suffix}.{uuid.uuid4().hex}.tmp"
        )
        payload = {"version": _STATE_VERSION, "exhausted": self._records}
        with temporary_path.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.replace(self.path)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(f"{self.path.suffix}.lock")
        deadline = time.monotonic() + 5.0
        descriptor: int | None = None
        while descriptor is None:
            try:
                descriptor = os.open(
                    lock_path,
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                )
            except FileExistsError:
                try:
                    if time.time() - lock_path.stat().st_mtime > 30.0:
                        lock_path.unlink()
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out locking free-tier state: {self.path}"
                    )
                time.sleep(0.01)
        try:
            yield
        finally:
            os.close(descriptor)
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
