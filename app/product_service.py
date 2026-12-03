"""Read-only, projected Mongo lookup for similarity barcodes."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from app.decryption import decrypt_display_text

BARCODE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
BARCODE_ALIASES = ("kode_barcode", "barcode", "kode_barang")


def validate_barcodes(values: list[str], limit: int) -> list[str]:
    barcodes = list(dict.fromkeys(value.strip() for value in values))
    if not barcodes or len(barcodes) > limit:
        raise ValueError(f"barcodes must contain 1..{limit} unique items")
    if any(not BARCODE_PATTERN.fullmatch(value) for value in barcodes):
        raise ValueError("Invalid barcode")
    return barcodes


def _barcode_candidates(barcode: str) -> list[str | int]:
    candidates: list[str | int] = [barcode]
    if barcode.isascii() and barcode.isdigit():
        number = int(barcode)
        if number <= 2**63 - 1:
            candidates.append(number)
    return candidates


def _matches(document: dict[str, Any], barcode: str, aliases: Iterable[str]) -> bool:
    for field in aliases:
        value = document.get(field)
        if isinstance(value, str) and value.strip() == barcode:
            return True
        if isinstance(value, int) and barcode.isascii() and barcode.isdigit() and value == int(barcode):
            return True
    return False


def _number(value: object) -> int | float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() else number


def _fetch_barcode_rows(
    collection: Any,
    barcodes: list[str],
    aliases: tuple[str, ...],
    projection: dict[str, int],
    timeout_ms: int,
) -> list[dict[str, Any]]:
    """Query the configured barcode field first, then fall back per alias.

    Avoid a broad `$or` across a multi-million-row collection. The configured
    field is indexed in the production `tm_barang` collection.
    """
    candidates = list(dict.fromkeys(candidate for barcode in barcodes for candidate in _barcode_candidates(barcode)))
    rows = list(collection.find(
        {aliases[0]: {"$in": candidates}},
        projection=projection,
        max_time_ms=timeout_ms,
    ))
    covered = {
        barcode
        for barcode in barcodes
        if any(_matches(row, barcode, aliases[:1]) for row in rows)
    }

    for alias in aliases[1:]:
        missing = [barcode for barcode in barcodes if barcode not in covered]
        if not missing:
            break
        alias_candidates = list(dict.fromkeys(
            candidate for barcode in missing for candidate in _barcode_candidates(barcode)
        ))
        fallback_rows = list(collection.find(
            {alias: {"$in": alias_candidates}},
            projection=projection,
            max_time_ms=timeout_ms,
        ))
        matched_fallback_rows = [
            row for row in fallback_rows
            if any(_matches(row, barcode, (alias,)) for barcode in missing)
        ]
        rows.extend(matched_fallback_rows)
        covered.update(
            barcode
            for barcode in missing
            if any(_matches(row, barcode, (alias,)) for row in matched_fallback_rows)
        )
    return rows


def lookup_products(
    database: Any,
    barcodes: list[str],
    *,
    key: str,
    barcode_field: str = "kode_barcode",
    barang_collection: str = "tm_barang",
    dept_collection: str = "tm_dept",
    timeout_ms: int = 10000,
    max_per_barcode: int = 20,
) -> list[dict[str, Any]]:
    aliases = tuple(dict.fromkeys((barcode_field, *BARCODE_ALIASES)))
    projection = {field: 1 for field in (*aliases, "kode_dept", "kode_jenis", "nama_jenis", "nama_dept", "nama_barang", "berat", "stock_on_hand", "kode_toko")}
    projection["_id"] = 0
    rows = _fetch_barcode_rows(database[barang_collection], barcodes, aliases, projection, timeout_ms)

    codes = sorted({str(row.get("kode_dept") or row.get("kode_jenis") or "").strip() for row in rows} - {""})
    departments: dict[str, object] = {}
    if codes:
        dept_rows = database[dept_collection].find(
            {"kode_dept": {"$in": codes}},
            projection={"_id": 0, "kode_dept": 1, "nama_dept": 1},
            max_time_ms=timeout_ms,
        )
        departments = {str(row["kode_dept"]).strip(): row.get("nama_dept") for row in dept_rows if row.get("kode_dept") is not None}

    results: list[dict[str, Any]] = []
    for barcode in barcodes:
        matched = [row for row in rows if _matches(row, barcode, aliases)]
        items = []
        for row in matched[:max_per_barcode]:
            code = str(row.get("kode_dept") or row.get("kode_jenis") or "").strip() or None
            jenis_raw = departments.get(code) if code else None
            if jenis_raw is None:
                jenis_raw = row.get("nama_jenis") or row.get("nama_dept")
            nama_jenis = decrypt_display_text(jenis_raw, key)
            nama_barang = decrypt_display_text(row.get("nama_barang"), key)
            items.append({
                "kode_jenis": code,
                "nama_jenis": nama_jenis,
                "nama_barang": nama_barang,
                "berat": _number(row.get("berat")),
                "stock_on_hand": _number(row.get("stock_on_hand")),
                "kode_toko": str(row["kode_toko"]).strip() if row.get("kode_toko") is not None else None,
                "decrypt_status": "ok" if nama_jenis and nama_barang else "unavailable",
            })
        status = "not_found" if not matched else "partial" if len(matched) > max_per_barcode or any(item["decrypt_status"] != "ok" for item in items) else "ok"
        results.append({"barcode": barcode, "status": status, "items": items, "total_items": len(matched)})
    return results


def lookup_catalog_items(
    database: Any,
    barcodes: list[str],
    *,
    key: str,
    barcode_field: str = "kode_barcode",
    barang_collection: str = "tm_barang",
    dept_collection: str = "tm_dept",
    timeout_ms: int = 10000,
    max_per_barcode: int = 20,
) -> list[dict[str, Any]]:
    """Read only the requested catalog fields from the center database."""
    aliases = tuple(dict.fromkeys((barcode_field, *BARCODE_ALIASES)))
    projection = {field: 1 for field in (*aliases, "kode_dept", "nama_jenis", "stock_on_hand")}
    projection["_id"] = 0
    rows = _fetch_barcode_rows(database[barang_collection], barcodes, aliases, projection, timeout_ms)

    codes = sorted({str(row.get("kode_dept") or "").strip() for row in rows} - {""})
    departments: dict[str, object] = {}
    if codes:
        dept_rows = database[dept_collection].find(
            {"kode_dept": {"$in": codes}},
            projection={"_id": 0, "kode_dept": 1, "nama_dept": 1},
            max_time_ms=timeout_ms,
        )
        departments = {
            str(row["kode_dept"]).strip(): row.get("nama_dept")
            for row in dept_rows if row.get("kode_dept") is not None
        }

    results: list[dict[str, Any]] = []
    for barcode in barcodes:
        matched = [row for row in rows if _matches(row, barcode, aliases)]
        items: list[dict[str, Any]] = []
        for row in matched[:max_per_barcode]:
            code = str(row.get("kode_dept") or "").strip() or None
            raw_name = departments.get(code) if code else None
            if raw_name is None:
                raw_name = row.get("nama_jenis")
            items.append({
                "kode_dept": code,
                "nama_jenis": decrypt_display_text(raw_name, key),
                "stock_on_hand": _number(row.get("stock_on_hand")),
            })
        incomplete = any(
            item["kode_dept"] is None or item["nama_jenis"] is None or item["stock_on_hand"] is None
            for item in items
        )
        status = "not_found" if not matched else "partial" if len(matched) > max_per_barcode or incomplete else "ok"
        results.append({"barcode": barcode, "status": status, "items": items, "total_items": len(matched)})
    return results
