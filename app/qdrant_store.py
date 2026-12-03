from __future__ import annotations

from pathlib import Path

import numpy as np

from app.image_utils import PREPROCESSING_VERSION


class QdrantStore:
    def __init__(self, path: str, collection: str):
        from qdrant_client import QdrantClient

        self.collection = collection
        self.client = QdrantClient(path=str(Path(path).resolve()))

    def index_info(self, model_version: str) -> tuple[bool, str | None]:
        if not self.client.collection_exists(self.collection):
            return False, None
        count = self.client.count(self.collection, exact=True).count
        if count == 0:
            return False, None
        points, _ = self.client.scroll(
            self.collection, limit=1, with_payload=True, with_vectors=False
        )
        if not points:
            return False, None
        payload = points[0].payload or {}
        if (payload.get("model_version") != model_version or
                payload.get("preprocessing_version") != PREPROCESSING_VERSION):
            return False, None
        return True, f"{self.collection}:{count}"

    def search(
        self,
        vector: np.ndarray,
        limit: int,
        *,
        offset: int = 0,
        score_threshold: float | None = None,
    ) -> list[tuple[str, float]]:
        results = self.client.query_points(
            collection_name=self.collection,
            query=vector.astype(np.float32).tolist(),
            limit=limit,
            offset=offset,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        ).points
        return [
            (str(point.payload["barcode"]), max(-1.0, min(1.0, float(point.score))))
            for point in results
            if point.payload and point.payload.get("barcode")
        ]

    def close(self) -> None:
        self.client.close()
