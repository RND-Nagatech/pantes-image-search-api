#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from app.config import settings
from app.embedder import ImageEmbedder, l2_normalize
from app.image_utils import PREPROCESSING_VERSION
from app.vector_index import build_index as build_ann_index
from app.vector_index import save_index

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ANN index for barcode image search")
    parser.add_argument("--image-dir", required=True, help="Catalog image directory")
    parser.add_argument("--index-root", default=settings.index_root)
    parser.add_argument("--model-name", default=settings.model_name)
    parser.add_argument("--model-revision", default=settings.model_revision)
    parser.add_argument("--version", default=None, help="Index version id")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hnsw-m", type=int, default=32)
    parser.add_argument("--no-augment", action="store_true", help="Disable augmentation")
    parser.add_argument("--activate", action="store_true", help="Activate built index")
    return parser.parse_args()


def list_images(image_dir: Path) -> list[Path]:
    return sorted([p for p in image_dir.rglob("*") if p.suffix.lower() in SUPPORTED_EXTS])


def barcode_from_path(path: Path) -> str:
    return path.stem


def augment_image(image: Image.Image) -> list[Image.Image]:
    aug = [image]
    aug.append(image.rotate(-7, fillcolor=(255, 255, 255)))
    aug.append(image.rotate(7, fillcolor=(255, 255, 255)))
    aug.append(ImageEnhance.Brightness(image).enhance(0.9))
    aug.append(ImageEnhance.Brightness(image).enhance(1.1))
    aug.append(ImageEnhance.Contrast(image).enhance(0.9))
    aug.append(ImageEnhance.Contrast(image).enhance(1.1))
    return aug


def atomic_write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)


def run_build_index() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir)
    index_root = Path(args.index_root)
    if not image_dir.exists():
        raise SystemExit(f"image-dir does not exist: {image_dir}")
    index_root.mkdir(parents=True, exist_ok=True)

    version = args.version or datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    target_dir = index_root / version
    if target_dir.exists():
        raise SystemExit(f"index version already exists: {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=False)

    embedder = ImageEmbedder(args.model_name, args.model_revision, device=settings.device)
    all_paths = list_images(image_dir)
    if not all_paths:
        raise SystemExit("No supported image found")

    per_barcode_vectors: dict[str, list[np.ndarray]] = defaultdict(list)
    batch_images: list[Image.Image] = []
    batch_barcodes: list[str] = []

    def flush_batch() -> None:
        if not batch_images:
            return
        vectors = embedder.encode_images(batch_images)
        for barcode, vec in zip(batch_barcodes, vectors, strict=False):
            per_barcode_vectors[barcode].append(vec)
        batch_images.clear()
        batch_barcodes.clear()

    for path in all_paths:
        barcode = barcode_from_path(path)
        image = Image.open(path).convert("RGB")
        variants = [image] if args.no_augment else augment_image(image)
        for variant in variants:
            batch_images.append(variant)
            batch_barcodes.append(barcode)
            if len(batch_images) >= args.batch_size:
                flush_batch()
    flush_batch()

    barcodes = sorted(per_barcode_vectors.keys())
    aggregated = []
    for barcode in barcodes:
        stacked = np.stack(per_barcode_vectors[barcode]).astype(np.float32)
        mean_vec = stacked.mean(axis=0, keepdims=True)
        aggregated.append(mean_vec[0])
    vectors = np.stack(aggregated).astype(np.float32)
    vectors = l2_normalize(vectors)

    index_backend, ann_index = build_ann_index(vectors=vectors, hnsw_m=args.hnsw_m)
    save_index(index_backend=index_backend, ann_index=ann_index, path=target_dir / "index.faiss")
    np.save(target_dir / "vectors.npy", vectors.astype(np.float16))
    (target_dir / "mapping.json").write_text(json.dumps(barcodes))
    manifest = {
        "index_version": version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "model_version": embedder.model_version,
        "preprocessing_version": PREPROCESSING_VERSION,
        "total_vectors": int(vectors.shape[0]),
        "source_images": len(all_paths),
        "augment_enabled": not args.no_augment,
        "index_backend": index_backend,
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    if args.activate:
        pointer_path = Path(settings.current_index_pointer)
        pointer_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(pointer_path, {"active_version": version})

    print(
        f"Built index version={version} vectors={vectors.shape[0]} backend={index_backend} dir={target_dir}"
    )


if __name__ == "__main__":
    run_build_index()
