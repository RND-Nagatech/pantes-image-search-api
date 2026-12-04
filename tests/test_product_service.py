from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.decryption import decrypt_display_text, encrypt_legacy_ascii
from app.firebase_images import FirebaseImageService, barcode_from_object, parse_storage_url
from app.product_service import lookup_catalog_items, lookup_products, validate_barcodes


def test_firebase_sync_cli_has_entrypoint():
    root = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, str(root / "scripts" / "sync_firebase_catalog.py"), "--help"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--download" in completed.stdout


class FakeCollection:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def find(self, query, *, projection, max_time_ms):
        self.calls.append((query, projection, max_time_ms))
        return self.rows


def test_legacy_decrypt_matches_pantes_agent_vector():
    assert encrypt_legacy_ascii("ABCD", "abc") == "A2A4A6A6"
    assert decrypt_display_text("A2A4A6A6", "abc") == "ABCD"
    assert decrypt_display_text("CINCIN", "") == "CINCIN"
    assert decrypt_display_text("A2A4A6A6", "") is None
    assert decrypt_display_text("NOT-HEX", "abc") == "NOT-HEX"


def test_product_lookup_joins_department_and_never_returns_ciphertext():
    key = "abc"
    barang = FakeCollection([{
        "kode_barcode": "00000001", "kode_dept": "CN", "nama_barang": encrypt_legacy_ascii("Cincin Mawar", key),
        "berat": 2.75, "stock_on_hand": 0, "kode_toko": "R16-36", "password": "PRIVATE",
    }])
    dept = FakeCollection([{"kode_dept": "CN", "nama_dept": encrypt_legacy_ascii("Cincin", key)}])
    database = {"tm_barang": barang, "tm_dept": dept}

    rows = lookup_products(database, ["00000001"], key=key)
    item = rows[0]["items"][0]
    assert rows[0]["status"] == "ok"
    assert item["nama_barang"] == "Cincin Mawar"
    assert item["nama_jenis"] == "Cincin"
    assert item["kode_jenis"] == "CN"
    assert item["berat"] == 2.75
    assert item["stock_on_hand"] == 0
    assert "PRIVATE" not in json.dumps(rows)
    assert "password" not in barang.calls[0][1]


def test_catalog_lookup_returns_only_center_fields_and_decrypted_name():
    key = "abc"
    encrypted = encrypt_legacy_ascii("Cincin", key)
    barang = FakeCollection([{
        "kode_barcode": "00000001", "kode_dept": "CN", "stock_on_hand": "1",
        "nama_barang": "SECRET", "kode_toko": "R16-36",
    }])
    dept = FakeCollection([{"kode_dept": "CN", "nama_dept": encrypted}])
    rows = lookup_catalog_items({"tm_barang": barang, "tm_dept": dept}, ["00000001"], key=key)

    assert rows == [{
        "barcode": "00000001", "status": "ok", "total_items": 1, "total_stock": 1,
        "items": [{"kode_dept": "CN", "nama_jenis": "Cincin", "stock_on_hand": 1}],
    }]
    assert "nama_barang" not in barang.calls[0][1]
    assert "kode_toko" not in barang.calls[0][1]
    assert encrypted not in json.dumps(rows)
    assert barang.calls[0][0]["stock_on_hand"] == {"$in": [1, "1", "1.0"]}
    assert dept.calls[0][0] == {"kode_dept": {"$in": ["CN"]}}


def test_catalog_lookup_falls_back_to_tm_barang_name_and_hides_ciphertext():
    key = "abc"
    encrypted = encrypt_legacy_ascii("Gelang", key)
    barang = FakeCollection([{
        "kode_barcode": 123, "kode_dept": "GL", "nama_jenis": encrypted, "stock_on_hand": 1,
    }])
    database = {"tm_barang": barang, "tm_dept": FakeCollection([])}
    assert lookup_catalog_items(database, ["123"], key=key)[0]["items"][0]["nama_jenis"] == "Gelang"

    unavailable = lookup_catalog_items(database, ["123"], key="")
    assert unavailable[0]["status"] == "partial"
    assert unavailable[0]["items"][0]["nama_jenis"] is None
    assert encrypted not in json.dumps(unavailable)


def test_catalog_lookup_keeps_multiple_center_rows_separate():
    key = "abc"
    barang = FakeCollection([
        {"kode_barcode": "123", "kode_dept": "CN", "stock_on_hand": 0},
        {"kode_barcode": "123", "kode_dept": "CN", "stock_on_hand": 4},
        {"kode_barcode": "123", "kode_dept": "CN", "stock_on_hand": 1},
        {"kode_barcode": "123", "kode_dept": "CN", "stock_on_hand": "1.0"},
    ])
    dept = FakeCollection([{"kode_dept": "CN", "nama_dept": encrypt_legacy_ascii("Cincin", key)}])
    result = lookup_catalog_items({"tm_barang": barang, "tm_dept": dept}, ["123"], key=key)[0]
    assert result["status"] == "ok"
    assert result["total_items"] == 2
    assert result["total_stock"] == 2
    assert [item["stock_on_hand"] for item in result["items"]] == [1, 1]


def test_missing_key_returns_partial_without_encrypted_names():
    ciphertext = encrypt_legacy_ascii("Gelang", "abc")
    database = {"tm_barang": FakeCollection([{"kode_barcode": "123", "nama_barang": ciphertext, "kode_dept": "GL"}]),
                "tm_dept": FakeCollection([{"kode_dept": "GL", "nama_dept": ciphertext}])}
    rows = lookup_products(database, ["123"], key="")
    assert rows[0]["status"] == "partial"
    assert rows[0]["items"][0]["nama_barang"] is None
    assert rows[0]["items"][0]["nama_jenis"] is None
    assert ciphertext not in json.dumps(rows)


def test_barcode_validation_and_not_found():
    assert validate_barcodes([" 00001 ", "00001", "2"], 2) == ["00001", "2"]
    with pytest.raises(ValueError):
        validate_barcodes(["../secret"], 3)
    assert lookup_products({"tm_barang": FakeCollection([]), "tm_dept": FakeCollection([])}, ["00001"], key="")[0]["status"] == "not_found"


def test_firebase_manifest_resolves_exact_barcode(tmp_path):
    bucket, prefix = parse_storage_url("gs://photos.appspot.com/foto_produk")
    assert barcode_from_object("foto_produk/sub/00001.jpg", prefix) == "00001"
    assert barcode_from_object("foto_produk/000010.jpg", prefix) == "000010"
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"version": 1, "bucket": bucket, "prefix": prefix,
                                "objects": {"00001": ["foto_produk/sub/00001.jpg"]}}))
    service = FirebaseImageService(url="gs://photos.appspot.com/foto_produk", service_account_file="", manifest_path=str(path))
    assert service.object_name("00001") == "foto_produk/sub/00001.jpg"
    with pytest.raises(FileNotFoundError):
        service.object_name("000010")
