#!/usr/bin/env python
"""Run a deliberately small ViDoRe page-retrieval smoke evaluation."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.settings import load_settings  # noqa: E402
from src.libs.embedding.multimodal import PageEmbeddingFactory  # noqa: E402
from src.libs.vector_store.lancedb_store import LanceDBStore  # noqa: E402
from src.observability.evaluation.ir_metrics import evaluate_ranking_at_k  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="vidore/docvqa_test_subsampled")
    parser.add_argument("--split", default="test")
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model")
    parser.add_argument("--device")
    parser.add_argument("--dtype")
    parser.add_argument(
        "--cache-dir",
        default="data/benchmarks/vidore_smoke/model_cache",
        help="Explicit Hugging Face model cache directory.",
    )
    parser.add_argument("--minimum-free-gb", type=float, default=15)
    parser.add_argument("--allow-large-run", action="store_true")
    parser.add_argument(
        "--output-dir",
        default="data/benchmarks/vidore_smoke/results",
    )
    return parser.parse_args()


def validate_limit(limit: int, *, allow_large_run: bool = False) -> int:
    if limit <= 0:
        raise ValueError("--limit must be positive")
    if limit > 3 and not allow_large_run:
        raise ValueError(
            "--limit is capped at 3 for smoke evaluation; pass "
            "--allow-large-run explicitly for a larger run"
        )
    return limit


def validate_provenance(provider: str, model: str) -> tuple[str, str]:
    """Return normalized provenance or refuse to emit unattributed metrics."""
    normalized_provider = str(provider or "").strip()
    normalized_model = str(model or "").strip()
    if not normalized_provider:
        raise ValueError("provider provenance is required")
    if not normalized_model:
        raise ValueError("model provenance is required")
    return normalized_provider, normalized_model


def resource_preflight(
    cache_dir: Path,
    *,
    minimum_free_gb: float = 15,
    device: str | None = None,
) -> dict[str, Any]:
    """Report whether a ViDoRe model run is safe to start."""
    resolved_cache = cache_dir.resolve()
    probe = resolved_cache
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_disk_gb = round(usage.free / (1 << 30), 2)
    dependencies = {
        name: importlib.util.find_spec(name) is not None
        for name in ("datasets", "torch", "transformers", "colpali_engine", "lancedb")
    }
    try:
        import psutil

        available_ram_gb = round(psutil.virtual_memory().available / (1 << 30), 2)
    except ImportError:
        available_ram_gb = None

    selected_device = str(device or "auto").strip() or "auto"
    if selected_device == "auto" and dependencies["torch"]:
        import torch

        selected_device = "cuda" if torch.cuda.is_available() else "cpu"
    report = {
        "cache_dir": str(resolved_cache),
        "free_disk_gb": free_disk_gb,
        "minimum_free_disk_gb": float(minimum_free_gb),
        "available_ram_gb": available_ram_gb,
        "device": selected_device,
        "dependencies": dependencies,
    }
    report["ready"] = free_disk_gb >= minimum_free_gb and all(
        dependencies.values()
    )
    return report


def build_report(
    *,
    provider: str,
    model: str,
    dataset: str,
    split: str,
    rows: list[dict[str, Any]],
    elapsed_seconds: float,
    preflight: dict[str, Any],
) -> dict[str, Any]:
    """Build the stable, attributable ViDoRe result contract."""
    provider, model = validate_provenance(provider, model)
    if not rows:
        raise ValueError("at least one evaluated query is required")
    per_query = []
    for row in rows:
        expected_id = str(row["id"])
        retrieved = [str(item) for item in row["retrieved"]]
        try:
            rank = retrieved.index(expected_id) + 1
        except ValueError:
            rank = None
        per_query.append({**row, "retrieved": retrieved, "rank": rank})
    sample_count = len(per_query)
    return {
        "provider": provider,
        "model": model,
        "dataset": dataset,
        "split": split,
        "sample_count": sample_count,
        "recall_at_5": sum(row["recall_at_5"] for row in per_query)
        / sample_count,
        "ndcg_at_5": sum(row["ndcg_at_5"] for row in per_query) / sample_count,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "preflight": preflight,
        "per_query": per_query,
    }


def _first(row: dict[str, Any], names: tuple[str, ...]) -> Any:
    for name in names:
        if row.get(name) is not None:
            return row[name]
    return None


def sample_from_row(row: dict[str, Any], index: int) -> tuple[str, str, Any]:
    query = _first(row, ("query", "question", "text"))
    image = _first(row, ("image", "page_image", "document_image"))
    sample_id = _first(
        row,
        ("id", "questionId", "question_id", "docId", "document_id"),
    )
    if not str(query or "").strip() or image is None:
        raise ValueError(
            "ViDoRe row must expose a query/question and image/page_image column"
        )
    return str(sample_id if sample_id is not None else index), str(query), image


def _load_samples(
    dataset_name: str,
    split: str,
    limit: int,
    cache_dir: Path,
) -> list[tuple[str, str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset(
        dataset_name,
        split=split,
        streaming=True,
        cache_dir=str(cache_dir),
    )
    samples = []
    for index, row in enumerate(dataset):
        samples.append(sample_from_row(row, index))
        if len(samples) >= limit:
            break
    if len(samples) < limit:
        raise RuntimeError(f"Dataset yielded only {len(samples)} usable rows")
    return samples


def run(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    limit = validate_limit(args.limit, allow_large_run=args.allow_large_run)
    settings = load_settings(args.config)
    page_config = replace(
        settings.page_retrieval,
        enabled=True,
        model=args.model or settings.page_retrieval.model,
        device=args.device or settings.page_retrieval.device,
        dtype=args.dtype or settings.page_retrieval.dtype,
    )
    settings = replace(settings, page_retrieval=page_config)
    provider_name, model_name = validate_provenance(
        page_config.provider,
        page_config.model,
    )
    cache_dir = PROJECT_ROOT / args.cache_dir
    preflight = resource_preflight(
        cache_dir,
        minimum_free_gb=args.minimum_free_gb,
        device=page_config.device,
    )
    if not preflight["ready"]:
        raise RuntimeError(
            "resource preflight blocked the run:\n"
            + json.dumps(preflight, ensure_ascii=False, indent=2)
        )
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")

    root = PROJECT_ROOT / "data" / "benchmarks" / "vidore_smoke"
    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    samples = _load_samples(args.dataset, args.split, limit, root / "hf_cache")

    image_paths = []
    for sample_id, _, image in samples:
        path = image_dir / f"{sample_id}.png"
        image.convert("RGB").save(path)
        image_paths.append(str(path))

    provider = PageEmbeddingFactory.create(settings)
    if provider is None:
        raise RuntimeError("Page embedding provider is disabled")
    store = LanceDBStore(
        settings,
        collection_name="vidore_smoke",
        persist_directory=root / "lancedb",
    )
    page_vectors = provider.embed_images_batch(image_paths)
    store.upsert_page_vectors(
        [
            {
                "id": sample_id,
                "doc_id": sample_id,
                "page": 1,
                "vectors": embedding.vectors,
                "metadata": {"source_path": path, "tenant_id": "benchmark"},
            }
            for (sample_id, _, _), path, embedding in zip(
                samples, image_paths, page_vectors
            )
        ]
    )

    rows = []
    started = time.perf_counter()
    for sample_id, query, _ in samples:
        query_embedding = provider.embed_query(query)
        retrieved = store.query_pages(
            query_embedding.vectors,
            top_k=min(args.top_k, limit),
            filters={"tenant_id": "benchmark"},
        )
        ids = [item["id"] for item in retrieved]
        metrics = evaluate_ranking_at_k(ids, [sample_id], args.top_k)
        rows.append(
            {
                "id": sample_id,
                "query": query,
                "retrieved": ids,
                "recall_at_5": metrics.get(
                    "recall@5", metrics.get(f"recall@{args.top_k}")
                ),
                "ndcg_at_5": metrics.get(
                    "ndcg@5", metrics.get(f"ndcg@{args.top_k}")
                ),
            }
        )
    report = build_report(
        provider=provider_name,
        model=model_name,
        dataset=args.dataset,
        split=args.split,
        rows=rows,
        elapsed_seconds=time.perf_counter() - started,
        preflight=preflight,
    )
    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / (
        datetime.now().strftime("%Y%m%d_%H%M%S") + "_vidore_smoke.json"
    )
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report, output


def main() -> int:
    try:
        report, output = run(parse_args())
    except Exception as exc:
        print(f"[FAIL] ViDoRe smoke evaluation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[OK] Results saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
