#!/usr/bin/env python3
"""Build a Firebase image manifest and optionally sync its images for CLIP indexing."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

from app.config import settings
from app.firebase_images import barcode_from_object, parse_storage_url


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Also copy images to local catalog/ for index building")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing catalog images")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not settings.firebase_storage_url:
        raise SystemExit("Set APP_FIREBASE_STORAGE_URL in .env")

    from google.cloud import storage

    bucket, prefix = parse_storage_url(settings.firebase_storage_url)
    client = (
        storage.Client.from_service_account_json(settings.firebase_service_account_file)
        if settings.firebase_service_account_file else storage.Client()
    )
    objects: dict[str, list[str]] = defaultdict(list)
    total = 0
    print(f"Memeriksa gambar Firebase di gs://{bucket}/{prefix}...", flush=True)
    for blob in client.list_blobs(bucket, prefix=prefix, timeout=settings.firebase_query_timeout_seconds):
        barcode = barcode_from_object(blob.name, prefix)
        if barcode is None:
            continue
        objects[barcode].append(blob.name)
        total += 1
        if total % 1000 == 0:
            print(f"{total} gambar ditemukan...", flush=True)

    for names in objects.values():
        names.sort()
    seen_names: dict[str, str] = {}
    if args.download:
        for names in objects.values():
            for name in names:
                filename = Path(name).name
                previous = seen_names.get(filename)
                if previous and previous != name:
                    raise SystemExit(f"Nama file ganda di Firebase: {filename} ({previous}, {name})")
                seen_names[filename] = name

    payload = {"version": 1, "bucket": bucket, "prefix": prefix, "objects": dict(sorted(objects.items()))}
    output = Path(settings.firebase_manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output.with_suffix(output.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False))
    os.replace(temp_path, output)
    print(f"Manifest: {output} ({len(objects)} barcode, {total} gambar)")

    if not args.download:
        print("Untuk membangun index similarity, jalankan lagi dengan --download lalu build_index.py.")
        return

    catalog = Path("catalog")
    catalog.mkdir(parents=True, exist_ok=True)

    downloaded = skipped = 0
    for name in seen_names.values():
        destination = catalog / Path(name).name
        if destination.exists() and not args.overwrite:
            skipped += 1
            continue
        temp_file: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=catalog, prefix=".firebase-", delete=False) as handle:
                temp_file = Path(handle.name)
            client.bucket(bucket).blob(name).download_to_filename(str(temp_file), timeout=settings.firebase_query_timeout_seconds)
            os.replace(temp_file, destination)
            downloaded += 1
        finally:
            if temp_file is not None:
                temp_file.unlink(missing_ok=True)
        if downloaded % 100 == 0:
            print(f"{downloaded} gambar diunduh...", flush=True)
    print(f"Katalog siap: {downloaded} diunduh, {skipped} sudah ada. Lokasi: {catalog}")


if __name__ == "__main__":
    main()
