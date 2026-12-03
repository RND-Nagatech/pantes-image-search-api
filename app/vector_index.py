from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

try:
    import faiss  # type: ignore
except Exception:
    faiss = None


class ANNIndex(Protocol):
    @property
    def ntotal(self) -> int: ...

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]: ...


def faiss_available() -> bool:
    return faiss is not None


@dataclass(slots=True)
class NumpyFlatIndex:
    vectors: np.ndarray

    @property
    def ntotal(self) -> int:
        return int(self.vectors.shape[0])

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.ntotal == 0:
            return (
                np.empty((query.shape[0], 0), dtype=np.float32),
                np.empty((query.shape[0], 0), dtype=np.int64),
            )
        scores = query @ self.vectors.T
        k = max(1, min(k, self.ntotal))
        top_idx = np.argpartition(scores, kth=self.ntotal - k, axis=1)[:, -k:]
        top_scores = np.take_along_axis(scores, top_idx, axis=1)
        order = np.argsort(top_scores, axis=1)[:, ::-1]
        sorted_idx = np.take_along_axis(top_idx, order, axis=1).astype(np.int64)
        sorted_scores = np.take_along_axis(top_scores, order, axis=1).astype(np.float32)
        return sorted_scores, sorted_idx


@dataclass(slots=True)
class FaissANNIndex:
    index: object

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        distances, indices = self.index.search(query, k)
        return distances.astype(np.float32), indices.astype(np.int64)


def build_index(vectors: np.ndarray, hnsw_m: int) -> tuple[str, ANNIndex]:
    if faiss_available():
        dim = vectors.shape[1]
        index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 200
        index.hnsw.efSearch = 64
        index.add(vectors)
        return "faiss_hnsw", FaissANNIndex(index=index)
    return "numpy_flat", NumpyFlatIndex(vectors=vectors)


def save_index(index_backend: str, ann_index: ANNIndex, path: Path) -> None:
    if index_backend == "faiss_hnsw":
        if not faiss_available():
            raise RuntimeError("FAISS backend selected but faiss is unavailable")
        faiss.write_index(ann_index.index, str(path))


def load_index(index_backend: str, vectors: np.ndarray, path: Path | None = None) -> ANNIndex:
    if index_backend == "faiss_hnsw":
        if not faiss_available():
            raise RuntimeError("faiss not installed but index backend requires faiss_hnsw")
        if path is None or not path.exists():
            raise RuntimeError("index.faiss not found for faiss_hnsw backend")
        return FaissANNIndex(index=faiss.read_index(str(path)))
    return NumpyFlatIndex(vectors=vectors)
