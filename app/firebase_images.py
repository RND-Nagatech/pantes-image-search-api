"""Read-only Firebase Storage image resolution using an offline object manifest."""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

from app.product_service import BARCODE_PATTERN

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024


def parse_storage_url(url: str) -> tuple[str, str]:
    parsed = urlparse(url.strip())
    if parsed.scheme == "gs" and parsed.netloc:
        prefix = unquote(parsed.path.lstrip("/")).strip("/")
        if ".." in PurePosixPath(prefix).parts:
            raise ValueError("Invalid Firebase Storage prefix")
        return parsed.netloc, f"{prefix}/" if prefix else ""
    if parsed.scheme == "https" and parsed.hostname == "firebasestorage.googleapis.com":
        parts = parsed.path.split("/")
        if len(parts) >= 5 and parts[1:3] == ["v0", "b"] and parts[4] == "o":
            return parts[3], ""
    raise ValueError("APP_FIREBASE_STORAGE_URL must be gs://bucket/prefix or a Firebase Storage bucket URL")


def barcode_from_object(name: str, prefix: str) -> str | None:
    if not name.startswith(prefix):
        return None
    relative = PurePosixPath(name[len(prefix) :])
    if not relative.parts or relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() not in IMAGE_EXTENSIONS:
        return None
    barcode = relative.stem
    return barcode if BARCODE_PATTERN.fullmatch(barcode) else None


class FirebaseImageService:
    def __init__(self, *, url: str, service_account_file: str, manifest_path: str, timeout_seconds: int = 15):
        self.bucket, self.prefix = parse_storage_url(url)
        self.service_account_file = service_account_file
        self.manifest_path = Path(manifest_path)
        self.timeout_seconds = timeout_seconds
        self._manifest_mtime: int | None = None
        self._objects: dict[str, list[str]] = {}
        self._client = None

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            raise FileNotFoundError("Firebase image manifest not built")
        mtime = self.manifest_path.stat().st_mtime_ns
        if mtime == self._manifest_mtime:
            return
        payload = json.loads(self.manifest_path.read_text())
        if payload.get("version") != 1 or payload.get("bucket") != self.bucket or payload.get("prefix") != self.prefix:
            raise ValueError("Firebase image manifest does not match configured bucket/prefix")
        objects = payload.get("objects")
        if not isinstance(objects, dict):
            raise ValueError("Invalid Firebase image manifest")
        self._objects = {
            barcode: [name for name in names if isinstance(name, str) and barcode_from_object(name, self.prefix) == barcode]
            for barcode, names in objects.items()
            if isinstance(barcode, str) and BARCODE_PATTERN.fullmatch(barcode) and isinstance(names, list)
        }
        self._manifest_mtime = mtime

    def object_name(self, barcode: str) -> str:
        if not BARCODE_PATTERN.fullmatch(barcode):
            raise ValueError("Invalid barcode")
        self._load_manifest()
        names = self._objects.get(barcode, [])
        if not names:
            raise FileNotFoundError("Image not found in Firebase manifest")
        return names[0]

    def download(self, barcode: str) -> tuple[bytes, str]:
        name = self.object_name(barcode)
        if self._client is None:
            from google.cloud import storage

            self._client = (
                storage.Client.from_service_account_json(self.service_account_file)
                if self.service_account_file else storage.Client()
            )
        blob = self._client.bucket(self.bucket).blob(name)
        blob.reload(timeout=self.timeout_seconds)
        if blob.size is not None and blob.size > MAX_IMAGE_BYTES:
            raise ValueError("Firebase image exceeds size limit")
        image = blob.download_as_bytes(timeout=self.timeout_seconds)
        if len(image) > MAX_IMAGE_BYTES:
            raise ValueError("Firebase image exceeds size limit")
        content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        return image, content_type
