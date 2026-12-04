from __future__ import annotations

from pathlib import Path

import numpy as np
from qdrant_client import models

from app.image_utils import PREPROCESSING_VERSION


def create_qdrant_client(
    *,
    path: str,
    url: str | None = None,
    api_key: str = "",
    prefer_grpc: bool = False,
    grpc_port: int = 6334,
    timeout: int = 30,
):
    from qdrant_client import QdrantClient

    if url and url.strip():
        return QdrantClient(
            url=url.strip(),
            api_key=api_key or None,
            prefer_grpc=prefer_grpc,
            grpc_port=grpc_port,
            timeout=timeout,
        )
    return QdrantClient(path=str(Path(path).resolve()))


class QdrantStore:
    def __init__(
        self,
        path: str,
        collection: str,
        *,
        url: str | None = None,
        api_key: str = "",
        prefer_grpc: bool = False,
        grpc_port: int = 6334,
        timeout: int = 30,
    ):
        self.collection = collection
        self.client = create_qdrant_client(
            path=path,
            url=url,
            api_key=api_key,
            prefer_grpc=prefer_grpc,
            grpc_port=grpc_port,
            timeout=timeout,
        )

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
        exact: bool = False,
    ) -> list[tuple[str, float]]:
        results = self.client.query_points(
            collection_name=self.collection,
            query=vector.astype(np.float32).tolist(),
            limit=limit,
            offset=offset,
            score_threshold=score_threshold,
            search_params=models.SearchParams(exact=exact),
            with_payload=["barcode"],
            with_vectors=False,
        ).points
        return [
            (str(point.payload["barcode"]), max(-1.0, min(1.0, float(point.score))))
            for point in results
            if point.payload and point.payload.get("barcode")
        ]

    def search_all(
        self,
        vector: np.ndarray,
        *,
        score_threshold: float | None = None,
    ) -> list[tuple[str, float]]:
        """Return ranked matches so pagination and its total share one result set."""
        count = self.client.count(self.collection, exact=True).count
        if count == 0:
            return []
        return self.search(vector, count, score_threshold=score_threshold, exact=True)

    def close(self) -> None:
        self.client.close()
