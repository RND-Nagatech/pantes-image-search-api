from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import numpy as np
from app.vector_index import ANNIndex, load_index


class IndexLoadError(RuntimeError):
    pass


@dataclass(slots=True)
class LoadedIndex:
    version: str
    ann_index: ANNIndex
    vectors: np.ndarray
    mapping: list[str]
    manifest: dict[str, Any]


class IndexStore:
    def __init__(self, index_root: str, pointer_path: str):
        self.index_root = Path(index_root)
        self.pointer_path = Path(pointer_path)
        self._active: LoadedIndex | None = None
        self._lock = RLock()

    def _read_pointer(self) -> str:
        if not self.pointer_path.exists():
            raise IndexLoadError(f"Pointer file not found: {self.pointer_path}")
        pointer = json.loads(self.pointer_path.read_text())
        version = pointer.get("active_version")
        if not version:
            raise IndexLoadError("Pointer file missing active_version")
        return version

    def _load_version(self, version: str) -> LoadedIndex:
        base = self.index_root / version
        if not base.exists():
            raise IndexLoadError(f"Index version not found: {version}")

        mapping_file = base / "mapping.json"
        vectors_file = base / "vectors.npy"
        manifest_file = base / "manifest.json"
        index_file = base / "index.faiss"

        for file_path in (mapping_file, vectors_file, manifest_file):
            if not file_path.exists():
                raise IndexLoadError(f"Index artifact missing: {file_path}")

        mapping: list[str] = json.loads(mapping_file.read_text())
        vectors = np.load(vectors_file).astype(np.float32)
        vectors = vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12)
        manifest = json.loads(manifest_file.read_text())
        index_backend = manifest.get("index_backend", "faiss_hnsw")

        try:
            ann_index = load_index(
                index_backend=index_backend,
                vectors=vectors,
                path=index_file if index_file.exists() else None,
            )
        except RuntimeError as exc:
            raise IndexLoadError(str(exc)) from exc

        if len(mapping) != vectors.shape[0]:
            raise IndexLoadError("mapping/vectors length mismatch")
        if ann_index.ntotal != vectors.shape[0]:
            raise IndexLoadError("ann index total/vectors mismatch")

        return LoadedIndex(
            version=version,
            ann_index=ann_index,
            vectors=vectors,
            mapping=mapping,
            manifest=manifest,
        )

    def load_active(self) -> LoadedIndex:
        version = self._read_pointer()
        loaded = self._load_version(version)
        with self._lock:
            self._active = loaded
        return loaded

    def get_active(self) -> LoadedIndex:
        with self._lock:
            if self._active is None:
                raise IndexLoadError("Active index not loaded")
            return self._active

    def swap_to(self, version: str) -> None:
        _ = self._load_version(version)
        tmp_path = self.pointer_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps({"active_version": version}))
        os.replace(tmp_path, self.pointer_path)
        self.load_active()

    def health(self) -> dict[str, Any]:
        with self._lock:
            if self._active is None:
                return {"index_loaded": False, "index_version": None}
            return {"index_loaded": True, "index_version": self._active.version}
