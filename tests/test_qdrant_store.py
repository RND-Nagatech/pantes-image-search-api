from __future__ import annotations

import numpy as np
from qdrant_client import models

from app.image_utils import PREPROCESSING_VERSION
from app.qdrant_store import QdrantStore, create_qdrant_client


def test_remote_qdrant_client_configuration(monkeypatch):
    import qdrant_client

    received = {}

    class FakeClient:
        def __init__(self, **kwargs):
            received.update(kwargs)

    monkeypatch.setattr(qdrant_client, "QdrantClient", FakeClient)
    create_qdrant_client(
        path="unused-local-path",
        url="http://127.0.0.1:6333",
        api_key="test-key",
        prefer_grpc=True,
        grpc_port=6334,
        timeout=30,
    )

    assert received == {
        "url": "http://127.0.0.1:6333",
        "api_key": "test-key",
        "prefer_grpc": True,
        "grpc_port": 6334,
        "timeout": 30,
    }


def test_embedded_qdrant_search_and_model_guard(tmp_path):
    store = QdrantStore(str(tmp_path / "qdrant"), "test_images")
    try:
        assert store.index_info("clip@test") == (False, None)
        store.client.create_collection(
            "test_images", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE)
        )
        store.client.upsert("test_images", points=[
            models.PointStruct(id=1, vector=[1, 0, 0], payload={
                "barcode": "123", "filename": "123.jpg", "model_version": "clip@test",
                "preprocessing_version": PREPROCESSING_VERSION,
            }),
            models.PointStruct(id=2, vector=[0, 1, 0], payload={
                "barcode": "456", "filename": "456.jpg", "model_version": "clip@test",
                "preprocessing_version": PREPROCESSING_VERSION,
            }),
        ], wait=True)
        assert store.index_info("different@test") == (False, None)
        assert store.index_info("clip@test") == (True, "test_images:2")
        matches = store.search(np.array([1, 0, 0], dtype=np.float32), 2)
        assert matches[0][0] == "123"
        assert matches[0][1] > matches[1][1]
    finally:
        store.close()


def test_similarity_ignores_department_metadata(tmp_path):
    store = QdrantStore(str(tmp_path / "qdrant"), "visual_only")
    try:
        store.client.create_collection(
            "visual_only", vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE)
        )
        store.client.upsert("visual_only", points=[
            models.PointStruct(id=1, vector=[1.0, 0.0, 0.0], payload={"barcode": "a", "kode_dept": "BB"}),
            models.PointStruct(id=2, vector=[0.8, 0.6, 0.0], payload={"barcode": "b", "kode_dept": "BC"}),
            models.PointStruct(id=3, vector=[0.6, 0.8, 0.0], payload={"barcode": "c"}),
        ], wait=True)
        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        assert [barcode for barcode, _ in store.search(query, 10, score_threshold=0.75)] == ["a", "b"]
        assert [barcode for barcode, _ in store.search(query, 1, offset=1, score_threshold=0.75)] == ["b"]
        assert [barcode for barcode, _ in store.search_all(query, score_threshold=0.75)] == ["a", "b"]
        assert [barcode for barcode, _ in store.search_all(query, score_threshold=0.95)] == ["a"]
        store.client.set_payload("visual_only", payload={"kode_dept": "unrelated"}, points=[1, 2, 3])
        assert [barcode for barcode, _ in store.search(query, 10, score_threshold=0.75)] == ["a", "b"]
    finally:
        store.close()
