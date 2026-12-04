from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import app.main as api
from app.product_service import lookup_catalog_items
from app.search_service import SearchService


class FakeCollection:
    def __init__(self, rows):
        self.rows = rows

    def find(self, query, **kwargs):
        return [row for row in self.rows if all(
            row.get(field) in condition["$in"] for field, condition in query.items()
        )]


class FakeEmbedder:
    model_version = "test-stock@v1"

    def __init__(self):
        self.calls = 0

    def encode_images(self, _images):
        self.calls += 1
        return np.array([[1.0, 0.0]], dtype=np.float32)


class FakeStore:
    def __init__(self, hits):
        self.hits = hits

    def search_all(self, _vector, *, score_threshold):
        return [(barcode, score) for barcode, score in self.hits if score >= score_threshold]


def image_upload():
    buffer = BytesIO()
    Image.new("RGB", (100, 100), "red").save(buffer, format="JPEG")
    return {"image": ("query.jpg", buffer.getvalue(), "image/jpeg")}


def test_stock_filter_precedes_pagination_and_summary_covers_all_pages(monkeypatch):
    rows = [
        {"kode_barcode": "zero", "kode_dept": "CN", "stock_on_hand": 0},
        {"kode_barcode": "two", "kode_dept": "CN", "stock_on_hand": 2},
        *[{"kode_barcode": "a", "kode_dept": "CN", "stock_on_hand": 1} for _ in range(27)],
        {"kode_barcode": "b", "kode_dept": "CN", "stock_on_hand": "1"},
        {"kode_barcode": "c", "kode_dept": "CN", "stock_on_hand": 1},
        {"kode_barcode": "d", "kode_dept": "CN", "stock_on_hand": 1},
    ]
    database = {"tm_barang": FakeCollection(rows), "tm_dept": FakeCollection([
        {"kode_dept": "CN", "nama_dept": "Cincin"},
    ])}
    lookups = []

    def lookup(barcodes):
        lookups.append(barcodes)
        return lookup_catalog_items(database, barcodes, key="")

    embedder = FakeEmbedder()
    store = FakeStore([("zero", .99), ("two", .98), ("a", .96), ("b", .91), ("c", .90), ("d", .80)])
    service = SearchService(embedder, store, "stock-test:6", catalog_lookup=lookup)
    monkeypatch.setattr(api.state, "search_service", service)
    monkeypatch.setattr(api.settings, "similarity_threshold", .75)
    client = TestClient(api.create_app(load_models_on_startup=False))

    first = client.post("/v1/search-by-image", files=image_upload(), data={"page_size": "2"})
    assert first.status_code == 200
    first = first.json()
    assert [row["barcode_filename"] for row in first["results"]] == ["a", "b"]
    assert first["total_results"] == 4
    assert first["has_more"] is True
    assert first["next_offset"] == 2
    assert first["stock_summary"] == {
        "total_stock": 30,
        "representative": {"barcode_filename": "a", "nama_jenis": "Cincin", "score": .96},
    }
    assert len(first["products"][0]["items"]) == 20
    assert first["products"][0]["total_stock"] == 27
    assert all(item["stock_on_hand"] == 1 for product in first["products"] for item in product["items"])

    second = client.post("/v1/search-by-image", files=image_upload(), data={"page_size": "2", "offset": "2"})
    assert second.status_code == 200
    second = second.json()
    assert [row["barcode_filename"] for row in second["results"]] == ["c", "d"]
    assert second["has_more"] is False
    assert second["total_results"] == 4
    assert second["stock_summary"] == first["stock_summary"]
    assert embedder.calls == len(lookups) == 1


def test_summary_does_not_use_an_image_at_or_below_point_nine(monkeypatch):
    database = {"tm_barang": FakeCollection([
        {"kode_barcode": "a", "kode_dept": "CN", "stock_on_hand": 1},
        {"kode_barcode": "b", "kode_dept": "CN", "stock_on_hand": 0},
    ]), "tm_dept": FakeCollection([{"kode_dept": "CN", "nama_dept": "Cincin"}])}
    service = SearchService(
        FakeEmbedder(), FakeStore([("b", .99), ("a", .90)]), "stock-test:2",
        catalog_lookup=lambda barcodes: lookup_catalog_items(database, barcodes, key=""),
    )
    monkeypatch.setattr(api.state, "search_service", service)
    monkeypatch.setattr(api.settings, "similarity_threshold", .75)
    client = TestClient(api.create_app(load_models_on_startup=False))
    response = client.post("/v1/search-by-image", files=image_upload()).json()
    assert response["total_results"] == 1
    assert response["stock_summary"] == {"total_stock": 1, "representative": None}


def test_unavailable_stock_database_returns_error_instead_of_empty_stock(monkeypatch):
    def unavailable():
        raise RuntimeError("database offline")

    monkeypatch.setattr(api, "_center_database", unavailable)
    monkeypatch.setattr(api.state, "search_service", SearchService(
        FakeEmbedder(), FakeStore([("a", .96)]), "stock-test:1", catalog_lookup=api._lookup_stock_products,
    ))
    client = TestClient(api.create_app(load_models_on_startup=False))
    response = client.post("/v1/search-by-image", files=image_upload())
    assert response.status_code == 503
    assert "Stok database pusat" in response.json()["error"]
