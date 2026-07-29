"""Persistent content-addressed cache for vision embeddings."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from src.core.settings import resolve_path


class SQLiteVisionEmbeddingCache:
    """Reuse image vectors by file content and embedding namespace."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = resolve_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def get(
        self,
        image_path: str | Path,
        provider: str,
        model: str,
        dimensions: int,
    ) -> list[float] | None:
        """Return the cached vector for matching bytes and model space."""
        content_hash, _ = self._file_identity(image_path)
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT vector_json
                FROM vision_embedding_cache
                WHERE content_hash = ?
                  AND provider = ?
                  AND model = ?
                  AND dimensions = ?
                """,
                (content_hash, provider, model, dimensions),
            ).fetchone()
        if row is None:
            return None
        return self._decode_vector(row[0], dimensions)

    def set(
        self,
        image_path: str | Path,
        provider: str,
        model: str,
        vector: list[float],
    ) -> None:
        """Store a vector under the image bytes and model namespace."""
        normalized = [float(value) for value in vector]
        if not normalized:
            raise ValueError("Vision embedding vector must not be empty")
        content_hash, byte_size = self._file_identity(image_path)
        dimensions = len(normalized)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO vision_embedding_cache (
                    content_hash,
                    provider,
                    model,
                    dimensions,
                    byte_size,
                    vector_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(content_hash, provider, model, dimensions)
                DO UPDATE SET
                    byte_size = excluded.byte_size,
                    vector_json = excluded.vector_json,
                    created_at = CURRENT_TIMESTAMP
                """,
                (
                    content_hash,
                    provider,
                    model,
                    dimensions,
                    byte_size,
                    json.dumps(normalized),
                ),
            )

    def _init_db(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS vision_embedding_cache (
                    content_hash TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    byte_size INTEGER NOT NULL,
                    vector_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (content_hash, provider, model, dimensions)
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    @staticmethod
    def _file_identity(image_path: str | Path) -> tuple[str, int]:
        path = Path(image_path)
        digest = hashlib.sha256()
        byte_size = 0
        with path.open("rb") as image_file:
            for block in iter(lambda: image_file.read(1024 * 1024), b""):
                digest.update(block)
                byte_size += len(block)
        return digest.hexdigest(), byte_size

    @staticmethod
    def _decode_vector(raw: str, dimensions: int) -> list[float] | None:
        try:
            data = json.loads(raw)
            vector = [float(value) for value in data]
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
        if len(vector) != dimensions:
            return None
        return vector
