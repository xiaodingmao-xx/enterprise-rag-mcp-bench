"""LanceDB vector storage, including ColPali-style page patch vectors."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import numpy as np

from src.core.settings import resolve_path
from src.libs.vector_store.base_vector_store import BaseVectorStore

if TYPE_CHECKING:
    from src.core.settings import Settings


def _quoted(value: str) -> str:
    """Return a SQL string literal accepted by LanceDB's filter language."""
    return "'" + value.replace("'", "''") + "'"


class LanceDBStore(BaseVectorStore):
    """Persistent LanceDB backend with standard and late-interaction APIs."""

    def __init__(self, settings: Settings, **kwargs: Any) -> None:
        try:
            import lancedb
        except ImportError as exc:
            raise ImportError(
                "lancedb is required for LanceDBStore; install project dependencies"
            ) from exc

        vector_config = settings.vector_store
        page_config = getattr(settings, "page_retrieval", None)
        default_path = getattr(
            page_config,
            "storage_path",
            getattr(vector_config, "persist_directory", "./data/db/lancedb"),
        )
        self.persist_directory = resolve_path(kwargs.get("persist_directory", default_path))
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = kwargs.get(
            "collection_name",
            getattr(vector_config, "collection_name", "knowledge_hub"),
        )
        self._db = lancedb.connect(str(self.persist_directory))
        self._table = None
        self._page_table = None

    def _open_table(self):
        if self._table is None and self.collection_name in self._table_names():
            self._table = self._db.open_table(self.collection_name)
        return self._table

    def _open_page_table(self):
        name = f"{self.collection_name}__pages"
        if self._page_table is None and name in self._table_names():
            self._page_table = self._db.open_table(name)
        return self._page_table

    def _table_names(self) -> list[str]:
        response = self._db.list_tables()
        return list(getattr(response, "tables", response))

    def upsert(
        self,
        records: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> None:
        self.validate_records(records)
        rows = []
        for record in records:
            metadata = dict(record.get("metadata", {}))
            rows.append(
                {
                    "id": str(record["id"]),
                    "vector": [float(value) for value in record["vector"]],
                    "text": str(record.get("text", metadata.get("text", ""))),
                    "metadata_json": json.dumps(metadata, ensure_ascii=False),
                }
            )
        table = self._open_table()
        if table is None:
            self._table = self._db.create_table(self.collection_name, data=rows)
            return
        self.delete([row["id"] for row in rows])
        table.add(rows)

    def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        self.validate_query_vector(vector, top_k)
        table = self._open_table()
        if table is None:
            return []
        # Metadata is JSON to preserve arbitrary values; filter after ANN search.
        fetch_limit = max(top_k, top_k * 10 if filters else top_k)
        rows = table.search(vector).limit(fetch_limit).to_list()
        output = []
        for row in rows:
            metadata = json.loads(row.get("metadata_json") or "{}")
            if filters and not self._matches(metadata, filters):
                continue
            distance = float(row.get("_distance", 0.0))
            output.append(
                {
                    "id": row["id"],
                    "score": 1.0 / (1.0 + max(0.0, distance)),
                    "metadata": metadata,
                    "vector": row.get("vector"),
                    "text": row.get("text", ""),
                }
            )
            if len(output) >= top_k:
                break
        return output

    def delete(
        self,
        ids: list[str],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> None:
        if not ids:
            raise ValueError("IDs list cannot be empty")
        table = self._open_table()
        if table is None:
            return
        values = ", ".join(_quoted(str(record_id)) for record_id in ids)
        table.delete(f"id IN ({values})")

    def clear(
        self,
        collection_name: str | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> None:
        name = collection_name or self.collection_name
        if name in self._table_names():
            self._db.drop_table(name)
        if name == self.collection_name:
            self._table = None

    def get_by_ids(
        self,
        ids: list[str],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        if not ids:
            raise ValueError("IDs list cannot be empty")
        table = self._open_table()
        if table is None:
            return [{} for _ in ids]
        values = ", ".join(_quoted(str(record_id)) for record_id in ids)
        rows = table.search().where(f"id IN ({values})").to_list()
        by_id = {row["id"]: row for row in rows}
        return [
            (
                {
                    "id": record_id,
                    "text": by_id[record_id].get("text", ""),
                    "metadata": json.loads(by_id[record_id].get("metadata_json") or "{}"),
                }
                if record_id in by_id
                else {}
            )
            for record_id in ids
        ]

    def upsert_page_vectors(self, pages: list[dict[str, Any]]) -> None:
        if not pages:
            raise ValueError("Pages list cannot be empty")
        rows = []
        page_ids = []
        for page in pages:
            page_id = str(page["id"])
            page_ids.append(page_id)
            metadata = dict(page.get("metadata", {}))
            for patch_index, vector in enumerate(page["vectors"]):
                rows.append(
                    {
                        "id": f"{page_id}:{patch_index}",
                        "page_id": page_id,
                        "doc_id": str(page["doc_id"]),
                        "page": int(page["page"]),
                        "patch_index": patch_index,
                        "vector": [float(value) for value in vector],
                        "metadata_json": json.dumps(metadata, ensure_ascii=False),
                    }
                )
        table = self._open_page_table()
        if table is None:
            name = f"{self.collection_name}__pages"
            self._page_table = self._db.create_table(name, data=rows)
            return
        values = ", ".join(_quoted(page_id) for page_id in page_ids)
        table.delete(f"page_id IN ({values})")
        table.add(rows)

    def query_pages(
        self,
        query_vectors: list[list[float]],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if not query_vectors:
            raise ValueError("Query vectors cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        table = self._open_page_table()
        if table is None:
            return []
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in table.search().to_list():
            metadata = json.loads(row.get("metadata_json") or "{}")
            if not filters or self._matches(metadata, filters):
                row["_metadata"] = metadata
                grouped[row["page_id"]].append(row)

        query = self._normalized(np.asarray(query_vectors, dtype=np.float32))
        output = []
        for page_id, patches in grouped.items():
            patches.sort(key=lambda item: item["patch_index"])
            page_matrix = self._normalized(
                np.asarray([item["vector"] for item in patches], dtype=np.float32)
            )
            score = float((query @ page_matrix.T).max(axis=1).sum())
            first = patches[0]
            output.append(
                {
                    "id": page_id,
                    "score": score,
                    "metadata": first["_metadata"],
                    "doc_id": first["doc_id"],
                    "page": int(first["page"]),
                }
            )
        output.sort(key=lambda item: (-item["score"], item["id"]))
        return output[:top_k]

    def count_page_patches(self) -> int:
        table = self._open_page_table()
        return 0 if table is None else table.count_rows()

    @staticmethod
    def _matches(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
        return all(metadata.get(key) == value for key, value in filters.items())

    @staticmethod
    def _normalized(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)
