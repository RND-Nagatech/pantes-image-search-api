from __future__ import annotations

import re
from pathlib import Path

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
BARCODE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def catalog_image_path(image_dir: str | Path, barcode: str) -> Path | None:
    """Find one catalog image without rescanning the whole image directory.

    The indexer still needs ``catalog_images`` to enumerate every asset, but the
    HTTP image endpoint only needs one known barcode. Looking up the four
    supported extensions directly keeps a catalog with many files responsive.
    """
    if not BARCODE_PATTERN.fullmatch(barcode):
        return None

    root = Path(image_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")

    for extension in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = (root / f"{barcode}{extension}").resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            return candidate
    return None


def catalog_images(image_dir: str | Path) -> dict[str, Path]:
    root = Path(image_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    images: dict[str, Path] = {}
    for path in sorted(root.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTS or not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            continue
        barcode = path.stem
        if not BARCODE_PATTERN.fullmatch(barcode):
            raise ValueError(f"Invalid barcode filename: {path.name}")
        if barcode in images:
            raise ValueError(f"Duplicate barcode image: {barcode}")
        images[barcode] = path
    return images
