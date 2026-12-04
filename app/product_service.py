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


def _group_barcode_rows(
    rows: list[dict[str, Any]], barcodes: list[str], aliases: tuple[str, ...]
) -> dict[str, list[dict[str, Any]]]:
    """Match string and numeric barcode aliases in linear time for bulk lookups."""
    grouped: dict[str, list[dict[str, Any]]] = {barcode: [] for barcode in barcodes}
    numeric: dict[int, list[str]] = {}
    for barcode in barcodes:
        if barcode.isascii() and barcode.isdigit():
            numeric.setdefault(int(barcode), []).append(barcode)
    for row in rows:
        matched: set[str] = set()
        for alias in aliases:
            value = row.get(alias)
            if isinstance(value, str) and value.strip() in grouped:
                matched.add(value.strip())
            elif isinstance(value, int):
                matched.update(numeric.get(value, []))
        for barcode in matched:
            grouped[barcode].append(row)
    return grouped


def _fetch_barcode_rows(
    collection: Any,
    barcodes: list[str],
    aliases: tuple[str, ...],
    projection: dict[str, int],
    timeout_ms: int,
    *,
    stock_one_only: bool = False,
) -> list[dict[str, Any]]:
    """Query the configured barcode field first, then fall back per alias.

    Avoid a broad `$or` across a multi-million-row collection. The configured
    field is indexed in the production `tm_barang` collection.
    """
    candidates = list(dict.fromkeys(candidate for barcode in barcodes for candidate in _barcode_candidates(barcode)))

    def fetch(alias: str, values: list[str | int], *, presence_only: bool = False) -> list[dict[str, Any]]:
        fetched = []
        for offset in range(0, len(values), 1000):
            query: dict[str, Any] = {alias: {"$in": values[offset:offset + 1000]}}
            if stock_one_only and not presence_only:
                query["stock_on_hand"] = {"$in": [1, "1", "1.0"]}
            fields = {"_id": 0, alias: 1} if presence_only else projection
            fetched.extend(collection.find(query, projection=fields, max_time_ms=timeout_ms))
        if stock_one_only and not presence_only:
            fetched = [row for row in fetched if _number(row.get("stock_on_hand")) == 1]
        return fetched

    rows = fetch(aliases[0], candidates)
    primary_groups = _group_barcode_rows(rows, barcodes, aliases[:1])
    covered = {
        barcode for barcode, matched in primary_groups.items() if matched
    }
    if stock_one_only and len(aliases) > 1:
        # Out-of-stock primary barcodes must not trigger expensive alias scans.
        missing = [barcode for barcode in barcodes if barcode not in covered]
        missing_candidates = list(dict.fromkeys(
            candidate for barcode in missing for candidate in _barcode_candidates(barcode)
        ))
        presence = fetch(aliases[0], missing_candidates, presence_only=True)
        covered.update(
            barcode for barcode, matched in _group_barcode_rows(presence, missing, aliases[:1]).items() if matched
        )

    for alias in aliases[1:]:
        missing = [barcode for barcode in barcodes if barcode not in covered]
        if not missing:
            break
        alias_candidates = list(dict.fromkeys(
            candidate for barcode in missing for candidate in _barcode_candidates(barcode)
        ))
        fallback_rows = fetch(alias, alias_candidates)
        fallback_groups = _group_barcode_rows(fallback_rows, missing, (alias,))
        matched_ids = {id(row) for matched in fallback_groups.values() for row in matched}
        rows.extend(row for row in fallback_rows if id(row) in matched_ids)
        covered.update(barcode for barcode, matched in fallback_groups.items() if matched)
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
    """Read catalog rows with stock exactly one from the center database."""
    aliases = tuple(dict.fromkeys((barcode_field, *BARCODE_ALIASES)))
    projection = {field: 1 for field in (*aliases, "kode_dept", "nama_jenis", "stock_on_hand")}
    projection["_id"] = 0
    rows = _fetch_barcode_rows(
        database[barang_collection], barcodes, aliases, projection, timeout_ms, stock_one_only=True
    )
    grouped_rows = _group_barcode_rows(rows, barcodes, aliases)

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
        matched = grouped_rows[barcode]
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
        results.append({
            "barcode": barcode, "status": status, "items": items,
            "total_items": len(matched), "total_stock": len(matched),
        })
    return results
