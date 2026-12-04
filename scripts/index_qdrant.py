#!/usr/bin/env python3
"""Index local jewelry photos into the configured Qdrant collection."""

from __future__ import annotations

import argparse
import sys
import uuid
from collections.abc import Iterator
from itertools import chain
from pathlib import Path

import numpy as np
from PIL import Image
from qdrant_client import models

from app.config import settings
from app.embedder import ImageEmbedder
from app.image_utils import PREPROCESSING_VERSION, prepare_image
from app.local_catalog import catalog_images
from app.qdrant_store import create_qdrant_client


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replace", action="store_true", help="Replace the existing Qdrant collection")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help=f"Catalog image directory (default: {settings.image_dir})",
    )
    return parser.parse_args()


def build_point_batches(
    images: dict[str, Path], embedder: ImageEmbedder, batch_size: int
) -> Iterator[list[models.PointStruct]]:
    entries = list(images.items())
    for offset in range(0, len(entries), batch_size):
        batch = entries[offset:offset + batch_size]
        points: list[models.PointStruct] = []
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
        print(f"Encoded {min(offset + batch_size, len(entries))}/{len(entries)} images", flush=True)
        yield points


def build_points(images: dict[str, Path], embedder: ImageEmbedder, batch_size: int) -> list[models.PointStruct]:
    """Build all points for callers that need a materialized list."""
    points: list[models.PointStruct] = []
    for batch in build_point_batches(images, embedder, batch_size):
        points.extend(batch)
    return points


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    image_dir = getattr(args, "image_dir", None) or settings.image_dir
    try:
        images = catalog_images(image_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if not images:
        raise SystemExit(f"No images found in {image_dir}")

    path = Path(settings.qdrant_path).resolve()
    remote_url = settings.qdrant_url.strip() if settings.qdrant_url else None
    if not remote_url:
        path.mkdir(parents=True, exist_ok=True)
    client = None
    try:
        client = create_qdrant_client(
            path=str(path),
            url=remote_url,
            api_key=settings.qdrant_api_key,
            prefer_grpc=settings.qdrant_prefer_grpc,
            grpc_port=settings.qdrant_grpc_port,
            timeout=settings.qdrant_timeout_seconds,
        )
        exists = client.collection_exists(settings.qdrant_collection)
    except Exception as exc:
        endpoint = remote_url or str(path)
        if client is not None:
            client.close()
        raise SystemExit(f"Tidak dapat terhubung ke Qdrant di {endpoint}: {exc}") from exc
    try:
        if exists and not args.replace:
            raise SystemExit("Collection already exists. Stop backend and use --replace to rebuild it.")

        embedder = ImageEmbedder(settings.model_name, settings.model_revision, device=settings.device)
        batches = iter(build_point_batches(images, embedder, args.batch_size))
        first_batch = next(batches, None)
        if not first_batch:
            raise SystemExit(f"No images found in {image_dir}")
        if exists:
            client.delete_collection(settings.qdrant_collection)
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=models.VectorParams(
                size=len(first_batch[0].vector), distance=models.Distance.COSINE
            ),
        )
        print(f"Collection ready: {settings.qdrant_collection}; uploading in batches", flush=True)
        indexed = 0
        for points in chain((first_batch,), batches):
            client.upsert(
                collection_name=settings.qdrant_collection,
                points=points,
                wait=True,
            )
            indexed += len(points)
            print(f"Uploaded {indexed}/{len(images)} images", flush=True)
        count = client.count(settings.qdrant_collection, exact=True).count
        if count != indexed:
            raise RuntimeError(f"Indexed {count}/{indexed} images")
        print(f"Ready: {count} images in {settings.qdrant_collection}. Restart backend to load it.")
        return 0
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    sys.exit(main())
