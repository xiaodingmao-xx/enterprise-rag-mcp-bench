"""ColQwen2.5/ColPali page embeddings with lazy optional dependencies."""

from __future__ import annotations

import contextlib
import importlib.util
from typing import Any

from PIL import Image

from src.libs.embedding.multimodal.base_page_embedding import (
    BasePageEmbedding,
    PageEmbeddingResult,
)


class ColPaliPageEmbedding(BasePageEmbedding):
    """Late-interaction embeddings powered by ``colpali-engine``."""

    def __init__(
        self,
        settings: Any,
        *,
        model: Any = None,
        processor: Any = None,
    ) -> None:
        config = settings.page_retrieval
        self.model_name = str(config.model)
        self.device = str(config.device)
        self.dtype = str(getattr(config, "dtype", "auto")).lower()
        self.batch_size = int(config.batch_size)
        self._torch = None
        if model is None or processor is None:
            model, processor = self._load_runtime()
        self.model = model
        self.processor = processor

    @classmethod
    def available(cls) -> bool:
        return all(
            importlib.util.find_spec(module) is not None
            for module in ("colpali_engine", "torch", "transformers")
        )

    def _load_runtime(self) -> tuple[Any, Any]:
        if not self.available():
            raise ImportError(
                "ColPali page retrieval requires the 'page-retrieval' optional "
                "dependencies (colpali-engine, torch, transformers)"
            )
        import torch
        from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

        self._torch = torch
        dtype_by_name = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if self.dtype == "auto":
            dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        else:
            try:
                dtype = dtype_by_name[self.dtype]
            except KeyError as exc:
                raise ValueError(
                    "page_retrieval.dtype must be auto, float32, float16, or bfloat16"
                ) from exc
        model = ColQwen2_5.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        model = model.to(self.device).eval()
        processor = ColQwen2_5_Processor.from_pretrained(self.model_name)
        return model, processor

    def embed_images_batch(
        self,
        image_paths: list[str],
    ) -> list[PageEmbeddingResult]:
        if not image_paths:
            return []
        results = []
        for start in range(0, len(image_paths), self.batch_size):
            batch_paths = image_paths[start : start + self.batch_size]
            images = []
            for path in batch_paths:
                with Image.open(path) as image:
                    images.append(image.convert("RGB").copy())
            inputs = self.processor.process_images(images).to(self.device)
            vectors = self._run_model(inputs)
            results.extend(self._to_results(vectors))
        return results

    def embed_query(self, query: str) -> PageEmbeddingResult:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        inputs = self.processor.process_queries([query]).to(self.device)
        vectors = self._run_model(inputs)
        return self._to_results(vectors)[0]

    def _run_model(self, inputs: Any) -> Any:
        no_grad = (
            self._torch.no_grad()
            if self._torch is not None
            else contextlib.nullcontext()
        )
        with no_grad:
            output = self.model(**inputs)
        return output.detach().cpu().float().numpy()

    def _to_results(self, batch_vectors: Any) -> list[PageEmbeddingResult]:
        output = []
        for vectors in batch_vectors:
            values = vectors.tolist()
            dimensions = len(values[0]) if values else 0
            output.append(
                PageEmbeddingResult(
                    vectors=values,
                    model=self.model_name,
                    dimensions=dimensions,
                )
            )
        return output
