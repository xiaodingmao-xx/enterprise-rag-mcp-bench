#!/usr/bin/env python
"""Seed the tiny image-anchored Phase 1 ablation corpus."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.settings import load_settings  # noqa: E402
from src.libs.embedding.embedding_factory import EmbeddingFactory  # noqa: E402
from src.libs.embedding.multimodal import VisionEmbeddingFactory  # noqa: E402
from src.libs.vector_store.vector_store_factory import VectorStoreFactory  # noqa: E402

FIXTURES = (
    (
        "multimodal-rag-pipeline",
        "tests/fixtures/multimodal/multimodal_rag_pipeline.png",
        "leaf sunlight planets orbit bread cooking transit stations",
    ),
    (
        "retrieval-ablation-chart",
        "tests/fixtures/multimodal/retrieval_ablation_chart.png",
        "leaf sunlight planets orbit bread cooking transit stations",
    ),
    (
        "photosynthesis-leaf",
        "tests/fixtures/multimodal/photosynthesis_leaf.png",
        "Photosynthesis leaf diagram with sunlight, water, carbon dioxide, and oxygen.",
    ),
    (
        "solar-system",
        "tests/fixtures/multimodal/solar_system.png",
        "Solar system astronomy illustration with the sun, planets, stars, and orbits.",
    ),
    (
        "transit-map",
        "tests/fixtures/multimodal/transit_map.png",
        "City transit network map with colored rail lines, stations, and interchanges.",
    ),
    (
        "bread-recipe",
        "tests/fixtures/multimodal/bread_recipe.png",
        "Bread recipe process from ingredients and mixing through oven baking.",
    ),
    (
        "water-cycle",
        "tests/fixtures/multimodal/water_cycle.png",
        "Flow diagram with several branches and arrows converging through a cycle.",
    ),
    (
        "fruit-sales-chart",
        "tests/fixtures/multimodal/fruit_sales_chart.png",
        "Blue and violet grouped bars in a comparison chart.",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--collection", default="golden_multimodal")
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="Refresh captions without calling the vision provider.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    settings = load_settings(config_path)
    settings = replace(
        settings,
        vision_embedding=replace(
            settings.vision_embedding,
            enabled=True,
            provider="dashscope",
        ),
    )
    text_embedding = EmbeddingFactory.create(settings)
    vision_embedding = (
        None if args.skip_vision else VisionEmbeddingFactory.create(settings)
    )
    if not args.skip_vision and vision_embedding is None:
        raise RuntimeError("vision embedding could not be created")
    text_store = VectorStoreFactory.create(settings, collection_name=args.collection)
    vision_store = VectorStoreFactory.create(
        settings,
        collection_name=f"{args.collection}__vision",
    )

    captions = [item[2] for item in FIXTURES]
    caption_vectors = text_embedding.embed(captions)
    text_records = []
    vision_records = []
    for (image_id, relative_path, caption), caption_vector in zip(
        FIXTURES,
        caption_vectors,
    ):
        image_path = PROJECT_ROOT / relative_path
        metadata = {
            "image_id": image_id,
            "source_path": relative_path,
            "tenant_id": "default",
            "modality": "image",
            "caption": caption,
            "text": caption,
        }
        text_records.append(
            {
                "id": f"caption-{image_id}",
                "vector": caption_vector,
                "metadata": metadata,
            }
        )
        if vision_embedding is not None:
            image_vector = vision_embedding.embed_image(str(image_path))
            vision_records.append(
                {
                    "id": image_id,
                    "vector": image_vector.vector,
                    "metadata": metadata,
                }
            )

    text_store.upsert(text_records)
    if vision_records:
        vision_store.upsert(vision_records)
    routes = "caption records" if args.skip_vision else "caption and vision records"
    print(f"[OK] Seeded {len(FIXTURES)} {routes} into {args.collection}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
