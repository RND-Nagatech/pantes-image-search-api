from __future__ import annotations

from argparse import Namespace
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as api
import scripts.index_qdrant as index_script
from app.qdrant_store import QdrantStore
from app.search_service import SearchService


class FakeEmbedder:
    model_version = "fake-clip@v1"

    def __init__(self, *_args, **_kwargs):
        self.encoding_calls = 0

    def encode_images(self, images):
        self.encoding_calls += 1
        vectors = []
        for image in images:
            red, _, blue = image.getpixel((image.width // 2, image.height // 2))
            vector = np.array([red, blue], dtype=np.float32)
            vectors.append(vector / np.linalg.norm(vector))
        return np.stack(vectors)


def test_index_search_and_rebuild_with_embedded_qdrant(monkeypatch, tmp_path):
    image_dir = tmp_path / "gambar"
    image_dir.mkdir()
    Image.new("RGB", (100, 100), "red").save(image_dir / "111.jpg")
    Image.new("RGB", (100, 100), "blue").save(image_dir / "222.jpg")
    monkeypatch.setattr(api.settings, "image_dir", str(image_dir))
    monkeypatch.setattr(api.settings, "qdrant_url", None)
    monkeypatch.setattr(api.settings, "qdrant_path", str(tmp_path / "qdrant"))
    monkeypatch.setattr(api.settings, "qdrant_collection", "test_images")
    monkeypatch.setattr(index_script, "ImageEmbedder", FakeEmbedder)
    monkeypatch.setattr(index_script, "parse_args", lambda: Namespace(
        replace=False,
        batch_size=1,
        image_dir=image_dir,
    ))

    assert index_script.main() == 0
    with pytest.raises(SystemExit, match="already exists"):
        index_script.main()
    monkeypatch.setattr(index_script, "parse_args", lambda: Namespace(
        replace=True,
        batch_size=1,
        image_dir=image_dir,
    ))
    assert index_script.main() == 0

    store = QdrantStore(api.settings.qdrant_path, api.settings.qdrant_collection)
    try:
        ready, version = store.index_info(FakeEmbedder.model_version)
        assert ready and version == "test_images:2"
        embedder = FakeEmbedder()
        api.state.search_service = SearchService(embedder, store, version, catalog_lookup=lambda barcodes: [
            {"barcode": barcode, "status": "ok", "total_items": 1, "total_stock": 1,
             "items": [{"kode_dept": "CN", "nama_jenis": "Cincin", "stock_on_hand": 1}]}
            for barcode in barcodes
        ])
        client = TestClient(api.create_app(load_models_on_startup=False))
        monkeypatch.setattr(api.settings, "similarity_threshold", -1.0)
        buffer = BytesIO()
        Image.new("RGB", (100, 100), "red").save(buffer, format="JPEG")
        response = client.post(
            "/v1/search-by-image",
            files={"image": ("query.jpg", buffer.getvalue(), "image/jpeg")},
            data={"page_size": "1", "offset": "0"},
        )
        assert response.status_code == 200
        assert response.json()["results"][0]["barcode_filename"] == "111"
        assert response.json()["total_results"] == 2
        assert response.json()["page_size"] == 1
        assert response.json()["offset"] == 0
        assert response.json()["has_more"] is True
        assert response.json()["next_offset"] == 1
        next_response = client.post(
            "/v1/search-by-image",
            files={"image": ("query.jpg", buffer.getvalue(), "image/jpeg")},
            data={"page_size": "1", "offset": "1"},
        )
        assert next_response.status_code == 200
        assert next_response.json()["results"][0]["barcode_filename"] == "222"
        assert next_response.json()["total_results"] == 2
        assert next_response.json()["has_more"] is False
        assert next_response.json()["query_id"] == response.json()["query_id"]
        assert embedder.encoding_calls == 1

        larger_page = client.post(
            "/v1/search-by-image",
            files={"image": ("query.jpg", buffer.getvalue(), "image/jpeg")},
            data={"page_size": "20", "offset": "0"},
        )
        assert larger_page.status_code == 200
        assert larger_page.json()["total_results"] == 2
        assert len(larger_page.json()["results"]) == 2
        assert larger_page.json()["has_more"] is False
        assert embedder.encoding_calls == 1

        monkeypatch.setattr(api.settings, "similarity_threshold", 0.9)
        filtered_page = client.post(
            "/v1/search-by-image",
            files={"image": ("query.jpg", buffer.getvalue(), "image/jpeg")},
            data={"page_size": "1", "offset": "0"},
        )
        assert filtered_page.status_code == 200
        assert filtered_page.json()["total_results"] == 1
        assert filtered_page.json()["has_more"] is False
        assert embedder.encoding_calls == 2
        assert client.get("/v1/catalog-image/111").status_code == 200
    finally:
        store.close()
