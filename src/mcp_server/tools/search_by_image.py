"""MCP tool for querying the joint vision index with an image."""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import tempfile
from pathlib import Path
from typing import Any

from mcp import types

from src.api.errors import APIError
from src.core.ingestion_service import resolve_uploaded_file
from src.core.response.multimodal_assembler import MultimodalAssembler
from src.core.response.response_builder import MCPToolResponse, ResponseBuilder
from src.core.settings import load_settings, resolve_path
from src.core.types import RetrievalResult
from src.security.acl_filter import ACLFilter
from src.security.context import RequestContext, resolve_request_context

logger = logging.getLogger(__name__)

TOOL_NAME = "search_by_image"
TOOL_DESCRIPTION = (
    "Search a collection using an image from the restricted upload directory "
    "or a Base64-encoded JPG, PNG, or BMP."
)
TOOL_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "image": {"type": "string"},
        "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
        "collection": {"type": "string"},
        "mode": {
            "type": "string",
            "enum": ["images", "text", "multimodal"],
            "default": "multimodal",
        },
    },
    "required": ["image"],
}


class SearchByImageTool:
    """Cross-modal image search with an upload-directory security boundary."""

    def __init__(
        self,
        settings: Any = None,
        *,
        vision_retriever: Any = None,
        primary_store: Any = None,
        image_storage: Any = None,
    ) -> None:
        self._settings = settings
        self._vision_retriever = vision_retriever
        self._primary_store = primary_store
        self._image_storage = image_storage

    @property
    def settings(self) -> Any:
        if self._settings is None:
            self._settings = load_settings()
        return self._settings

    async def execute(
        self,
        image: str,
        top_k: int = 5,
        collection: str | None = None,
        mode: str = "multimodal",
        context: RequestContext | None = None,
        authorization: str | None = None,
    ) -> MCPToolResponse:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
            raise ValueError("top_k must be an integer between 1 and 20")
        if mode not in {"images", "text", "multimodal"}:
            raise ValueError("mode must be one of: images, text, multimodal")
        trusted_context = resolve_request_context(
            self.settings,
            context=context,
            authorization=authorization,
        )
        target_collection = collection or str(
            getattr(self.settings.vector_store, "collection_name", "default")
        )
        query_path, temporary = self._prepare_query_image(image)
        try:
            retriever = self._get_vision_retriever(target_collection)
            vision_results = await asyncio.to_thread(
                retriever.retrieve_by_image,
                str(query_path),
                top_k=top_k,
                request_context=trusted_context,
            )
            text_results = (
                await asyncio.to_thread(
                    self._hydrate_text_results,
                    vision_results,
                    target_collection,
                    trusted_context,
                )
                if mode in {"text", "multimodal"}
                else []
            )
            image_results = vision_results if mode in {"images", "multimodal"} else []
            self._attach_image_references(image_results)
            response = self._response_builder().build(
                [*text_results, *image_results],
                query="[image query]",
                collection=target_collection,
                include_images=mode in {"images", "multimodal"},
            )
            response.metadata.update(
                {
                    "query_modality": "image",
                    "mode": mode,
                    "vision_result_count": len(vision_results),
                    "text_result_count": len(text_results),
                }
            )
            return response
        finally:
            if temporary:
                try:
                    query_path.unlink(missing_ok=True)
                except OSError:
                    logger.warning(
                        "Could not remove staged image query %s",
                        query_path,
                        exc_info=True,
                    )

    def _prepare_query_image(self, image: str) -> tuple[Path, bool]:
        if not isinstance(image, str) or not image.strip():
            raise ValueError("image must be a non-empty path or Base64 string")
        upload_dir = self._upload_dir()
        candidate = Path(image)
        if not image.startswith("data:") and (
            candidate.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
            or candidate.exists()
        ):
            try:
                return resolve_uploaded_file(image, upload_dir), False
            except APIError as exc:
                raise ValueError(
                    "image path must point inside the configured upload directory"
                ) from exc

        mime_type, encoded = self._split_base64(image)
        suffixes = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/bmp": ".bmp",
        }
        suffix = suffixes.get(mime_type)
        if suffix is None:
            raise ValueError("Base64 image must be JPG, PNG, or BMP")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("image is not valid Base64") from exc
        max_bytes = int(
            getattr(self.settings.vision_embedding, "max_image_bytes", 3 * 1024 * 1024)
        )
        if not raw or len(raw) > max_bytes:
            raise ValueError(f"Base64 image must contain 1 to {max_bytes} bytes")
        upload_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=suffix,
            prefix="image_query_",
            dir=upload_dir,
            delete=False,
        ) as handle:
            handle.write(raw)
            return Path(handle.name), True

    @staticmethod
    def _split_base64(image: str) -> tuple[str, str]:
        if image.startswith("data:"):
            header, separator, encoded = image.partition(",")
            if not separator or ";base64" not in header:
                raise ValueError("image data URI must use Base64 encoding")
            return header[5:].split(";", 1)[0].lower(), encoded
        try:
            raw = base64.b64decode(image, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("image must be an upload path or valid Base64") from exc
        if raw.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png", image
        if raw.startswith(b"\xff\xd8\xff"):
            return "image/jpeg", image
        if raw.startswith(b"BM"):
            return "image/bmp", image
        raise ValueError("Raw Base64 image must be JPG, PNG, or BMP")

    def _upload_dir(self) -> Path:
        ingestion = getattr(self.settings, "ingestion", None)
        queue_config = getattr(ingestion, "task_queue", {}) if ingestion else {}
        if not isinstance(queue_config, dict):
            queue_config = {}
        return Path(
            queue_config.get("upload_dir") or resolve_path("./data/uploads/ingestion")
        ).resolve()

    def _get_vision_retriever(self, collection: str) -> Any:
        if self._vision_retriever is not None:
            return self._vision_retriever
        from src.core.query_engine.vision_retriever import VisionRetriever

        retriever = VisionRetriever.from_settings(
            self.settings,
            collection=collection,
        )
        if retriever is None:
            raise ValueError("vision embedding is disabled")
        return retriever

    def _get_primary_store(self, collection: str) -> Any:
        if self._primary_store is not None:
            return self._primary_store
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        return VectorStoreFactory.create(
            self.settings,
            collection_name=collection,
        )

    def _get_image_storage(self) -> Any:
        if self._image_storage is None:
            from src.ingestion.storage.image_storage import ImageStorage

            self._image_storage = ImageStorage(
                db_path=str(resolve_path("data/db/image_index.db")),
                images_root=str(resolve_path("data/images")),
            )
        return self._image_storage

    def _hydrate_text_results(
        self,
        vision_results: list[RetrievalResult],
        collection: str,
        context: RequestContext,
    ) -> list[RetrievalResult]:
        chunk_ids = list(
            dict.fromkeys(
                str(result.metadata.get("chunk_id") or "")
                for result in vision_results
                if result.metadata.get("chunk_id")
            )
        )
        if not chunk_ids:
            return []
        records = self._get_primary_store(collection).get_by_ids(chunk_ids)
        records = ACLFilter().filter_records(records, context).results
        return [
            RetrievalResult(
                chunk_id=str(record.get("id") or ""),
                score=max(
                    (
                        result.score
                        for result in vision_results
                        if result.metadata.get("chunk_id") == record.get("id")
                    ),
                    default=0.0,
                ),
                text=str(record.get("text") or ""),
                metadata=dict(record.get("metadata") or {}),
                retrieval_route="vision_associated_text",
            )
            for record in records
            if record.get("id")
        ]

    @staticmethod
    def _attach_image_references(results: list[RetrievalResult]) -> None:
        for result in results:
            image_id = str(result.metadata.get("image_id") or result.chunk_id)
            result.metadata["images"] = [
                {
                    "id": image_id,
                    "page": result.metadata.get("page_number"),
                }
            ]

    def _response_builder(self) -> ResponseBuilder:
        return ResponseBuilder(
            multimodal_assembler=MultimodalAssembler(
                image_storage=self._get_image_storage(),
            )
        )


_tool_instance: SearchByImageTool | None = None


def get_tool_instance(settings: Any = None) -> SearchByImageTool:
    global _tool_instance
    if _tool_instance is None:
        _tool_instance = SearchByImageTool(settings=settings)
    return _tool_instance


async def search_by_image_handler(
    image: str,
    top_k: int = 5,
    collection: str | None = None,
    mode: str = "multimodal",
    context: RequestContext | None = None,
    authorization: str | None = None,
) -> types.CallToolResult:
    try:
        response = await get_tool_instance().execute(
            image=image,
            top_k=top_k,
            collection=collection,
            mode=mode,
            context=context,
            authorization=authorization,
        )
        return types.CallToolResult(
            content=response.to_mcp_content(),
            isError=False,
        )
    except ValueError as exc:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"参数错误: {exc}")],
            isError=True,
        )
    except Exception:
        logger.exception("search_by_image handler failed")
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="内部错误: 图像检索失败")],
            isError=True,
        )


def register_tool(protocol_handler: Any) -> None:
    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=search_by_image_handler,
    )
