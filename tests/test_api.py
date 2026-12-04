from __future__ import annotations

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.decryption import encrypt_legacy_ascii
from app.schemas import SearchResponse, SearchResult


class FakeSearch:
    async def search(self, image_bytes: bytes, page_size: int, offset: int = 0, threshold: float | None = None):
        results = [SearchResult(barcode_filename="00000001", score=0.82)]
        return SearchResponse(
            query_id="test-query", latency_ms=12.5, model_version="fake@v1", index_version="test-v1",
            results=results[offset:offset + page_size], page_size=page_size, offset=offset,
            total_results=len(results),
            has_more=offset + page_size < len(results),
            next_offset=offset + page_size if offset + page_size < len(results) else None,
            similarity_threshold=0.60 if threshold is None else threshold,
        ), False


class FakeCollection:
    def __init__(self, rows):
        self.rows = rows

    def find(self, *_args, **_kwargs):
        return self.rows


def test_search_and_local_image_without_external_services(monkeypatch, tmp_path):
    image = Image.new("RGB", (100, 100), "white")
    image_path = tmp_path / "00000001.jpg"
    image.save(image_path)
    monkeypatch.setattr(main.settings, "image_dir", str(tmp_path))
    main.state.search_service = FakeSearch()
    client = TestClient(main.create_app(load_models_on_startup=False))

    similarity = client.post("/v1/search-by-image", files={"image": ("photo.jpg", b"image", "image/jpeg")})
    assert similarity.status_code == 200
    assert similarity.json()["results"][0]["barcode_filename"] == "00000001"

    result_image = client.get("/v1/catalog-image/00000001")
    assert result_image.status_code == 200
    assert result_image.headers["content-type"] == "image/jpeg"
    assert result_image.headers["x-content-type-options"] == "nosniff"
    assert result_image.content == image_path.read_bytes()

    assert client.get("/v1/catalog-image/missing").status_code == 404
    assert client.get("/v1/catalog-image/..%2Fsecret").status_code in (400, 404)


def test_product_details_uses_center_database_and_decrypts_name(monkeypatch):
    key = "abc"
    database = {
        "tm_barang": FakeCollection([{"kode_barcode": "00000001", "kode_dept": "CN", "stock_on_hand": 1}]),
        "tm_dept": FakeCollection([{"kode_dept": "CN", "nama_dept": encrypt_legacy_ascii("Cincin", key)}]),
    }
    monkeypatch.setattr(main, "_center_database", lambda: database)
    monkeypatch.setattr(main.settings, "enc_key_dec", key)
    client = TestClient(main.create_app(load_models_on_startup=False))

    response = client.post("/v1/product-details", json={
        "query_id": "test-query", "barcodes": ["00000001", "00000001", "missing"],
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["requested_count"] == 3
    assert payload["deduplicated_count"] == 2
    assert payload["results"][0] == {
        "barcode": "00000001", "status": "ok", "total_items": 1, "total_stock": 1,
        "items": [{"kode_dept": "CN", "nama_jenis": "Cincin", "stock_on_hand": 1}],
    }
    assert payload["results"][1]["status"] == "not_found"


def test_product_details_invalid_barcode_and_unavailable_center(monkeypatch):
    client = TestClient(main.create_app(load_models_on_startup=False))
    assert client.post("/v1/product-details", json={"barcodes": ["../bad"]}).status_code == 422

    def unavailable():
        raise RuntimeError("center connection failed")

    monkeypatch.setattr(main, "_center_database", unavailable)
    response = client.post("/v1/product-details", json={"barcodes": ["123"]})
    assert response.status_code == 503
    assert response.json()["error"] == "Database pusat belum bisa diakses."


def test_center_database_selects_only_configured_center_name(monkeypatch):
    import pymongo

    selected: list[str] = []

    class FakeClient:
        def __init__(self, *_args, **_kwargs):
            pass

        def __getitem__(self, name):
            selected.append(name)
            return {"name": name}

    monkeypatch.setattr(pymongo, "MongoClient", FakeClient)
    monkeypatch.setattr(main.settings, "mongo_uri", "mongodb://example.invalid:27017")
    monkeypatch.setattr(main.settings, "mongo_center_db", "pusat_test")
    monkeypatch.setattr(main.state, "mongo_client", None)

    database = main._center_database()
    assert database == {"name": "pusat_test"}
    assert selected == ["pusat_test"]


def test_invalid_upload_is_rejected():
    main.state.search_service = FakeSearch()
    client = TestClient(main.create_app(load_models_on_startup=False))
    response = client.post("/v1/search-by-image", files={"image": ("photo.txt", b"wrong", "text/plain")})
    assert response.status_code == 400


def test_boots_degraded_before_catalog_is_indexed(monkeypatch, tmp_path):
    monkeypatch.setattr(main.settings, "qdrant_url", None)
    monkeypatch.setattr(main.settings, "qdrant_path", str(tmp_path / "qdrant"))
    monkeypatch.setattr(main.settings, "qdrant_collection", "test_images")
    with TestClient(main.create_app(load_models_on_startup=True)) as client:
        health = client.get("/v1/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["index_loaded"] is False
        assert "index_qdrant.py" in health.json()["readiness_reason"]
        search = client.post("/v1/search-by-image", files={"image": ("photo.jpg", b"wrong")})
        assert search.status_code == 503
        assert "index_qdrant.py" in search.json()["error"]


def test_preprocessing_crops_center_consistently():
    from app.image_utils import load_image_from_bytes, prepare_image

    original = Image.new("RGB", (100, 80), "white")
    buffer = BytesIO()
    original.save(buffer, format="PNG")
    assert prepare_image(original).size == (86, 69)
    assert load_image_from_bytes(buffer.getvalue()).size == (86, 69)
