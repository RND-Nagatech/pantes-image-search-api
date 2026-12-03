#!/usr/bin/env python3
"""Index local jewelry photos into the embedded Qdrant collection."""

from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

import numpy as np
from PIL import Image
from qdrant_client import QdrantClient, models

from app.config import settings
from app.embedder import ImageEmbedder
from app.image_utils import PREPROCESSING_VERSION, prepare_image
from app.local_catalog import catalog_images


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace", action="store_true", help="Replace the existing Qdrant collection")
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def build_points(images: dict[str, Path], embedder: ImageEmbedder, batch_size: int) -> list[models.PointStruct]:
    points: list[models.PointStruct] = []
    entries = list(images.items())
    for offset in range(0, len(entries), batch_size):
        batch = entries[offset:offset + batch_size]
        prepared = []
        for _, path in batch:
            with Image.open(path) as image:
                prepared.append(prepare_image(image))
        vectors = embedder.encode_images(prepared).astype(np.float32)
        for (barcode, path), vector in zip(batch, vectors, strict=True):
            points.append(models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"pantes-image/{barcode}")),
                vector=vector.tolist(),
                payload={
                    "barcode": barcode,
                    "filename": path.name,
                    "model_version": embedder.model_version,
                    "preprocessing_version": PREPROCESSING_VERSION,
                },
            ))
        print(f"Embedded {min(offset + batch_size, len(entries))}/{len(entries)} images", flush=True)
    return points


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    try:
        images = catalog_images(settings.image_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if not images:
        raise SystemExit(f"No images found in {settings.image_dir}")

    path = Path(settings.qdrant_path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    try:
        client = QdrantClient(path=str(path))
    except RuntimeError as exc:
        raise SystemExit("Stop the backend before indexing: Qdrant files are in use") from exc
    try:
        exists = client.collection_exists(settings.qdrant_collection)
        if exists and not args.replace:
            raise SystemExit("Collection already exists. Stop backend and use --replace to rebuild it.")

        embedder = ImageEmbedder(settings.model_name, settings.model_revision, device=settings.device)
        points = build_points(images, embedder, args.batch_size)
        if exists:
            client.delete_collection(settings.qdrant_collection)
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=models.VectorParams(size=len(points[0].vector), distance=models.Distance.COSINE),
        )
        for offset in range(0, len(points), args.batch_size):
            client.upsert(
                collection_name=settings.qdrant_collection,
                points=points[offset:offset + args.batch_size],
                wait=True,
            )
        count = client.count(settings.qdrant_collection, exact=True).count
        if count != len(points):
            raise RuntimeError(f"Indexed {count}/{len(points)} images")
        print(f"Ready: {count} images in {settings.qdrant_collection}. Restart backend to load it.")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
