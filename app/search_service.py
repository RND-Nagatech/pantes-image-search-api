from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from app.config import settings
from app.embedder import ImageEmbedder
from app.image_utils import load_image_from_bytes
from app.qdrant_store import QdrantStore
from app.schemas import CatalogProduct, SearchResponse, SearchResult, StockRepresentative, StockSummary


@dataclass(slots=True)
class CacheItem:
    created_at: float
    query_id: str
    results: list[SearchResult]
    products: dict[str, CatalogProduct]
    stock_summary: StockSummary


class SearchService:
    def __init__(
        self, embedder: ImageEmbedder, store: QdrantStore, index_version: str,
        *, catalog_lookup: Callable[[list[str]], list[dict]],
    ):
        self.embedder = embedder
        self.store = store
        self.index_version = index_version
        self.catalog_lookup = catalog_lookup
        self._semaphore = asyncio.Semaphore(settings.inference_concurrency)
        self._cache: OrderedDict[str, CacheItem] = OrderedDict()
        self._cached_results = 0

    def _cache_key(self, image_bytes: bytes, threshold: float) -> str:
        digest = hashlib.sha256(image_bytes).hexdigest()
        return f"{digest}:{threshold!r}:{self.index_version}"

    def _read_cache(self, key: str) -> CacheItem | None:
        now = time.monotonic()
        item = self._cache.get(key)
        if not item:
            return None
        if now - item.created_at > settings.query_cache_ttl_seconds:
            self._cache.pop(key, None)
            self._cached_results -= len(item.results)
            return None
        self._cache.move_to_end(key)
        return item

    def _write_cache(self, key: str, item: CacheItem) -> None:
        # Keep the same result budget as the old cache of max-sized pages.
        result_budget = settings.query_cache_max_entries * settings.max_page_size
        if len(item.results) > result_budget or settings.query_cache_max_entries <= 0:
            return
        previous = self._cache.pop(key, None)
        if previous is not None:
            self._cached_results -= len(previous.results)
        self._cache[key] = item
        self._cached_results += len(item.results)
        self._cache.move_to_end(key)
        while len(self._cache) > settings.query_cache_max_entries or self._cached_results > result_budget:
            _, evicted = self._cache.popitem(last=False)
            self._cached_results -= len(evicted.results)

    def _search_sync(
        self, image_bytes: bytes, threshold: float,
    ) -> tuple[list[SearchResult], dict[str, CatalogProduct], StockSummary]:
        image = load_image_from_bytes(image_bytes)
        query_vec = self.embedder.encode_images([image]).astype(np.float32)[0]
        hits = self.store.search_all(
            query_vec,
            score_threshold=threshold,
        )
        if not hits:
            return [], {}, StockSummary(total_stock=0)

        catalog = self.catalog_lookup(list(dict.fromkeys(barcode for barcode, _ in hits)))
        products = {
            product.barcode: product
            for row in catalog
            if (product := CatalogProduct.model_validate(row)).total_stock > 0
        }
        results = [
            SearchResult(barcode_filename=barcode, score=score)
            for barcode, score in hits if barcode in products
        ]
        representative = next((match for match in results if match.score > 0.90), None)
        summary = StockSummary(
            total_stock=sum(products[match.barcode_filename].total_stock for match in results),
            representative=StockRepresentative(
                barcode_filename=representative.barcode_filename,
                score=representative.score,
                nama_jenis=next((
                    item.nama_jenis for item in products[representative.barcode_filename].items if item.nama_jenis
                ), None),
            ) if representative else None,
        )
        return results, products, summary

    async def search(
        self,
        image_bytes: bytes,
        page_size: int,
        offset: int = 0,
        threshold: float | None = None,
    ) -> tuple[SearchResponse, bool]:
        started = time.perf_counter()
        threshold = settings.similarity_threshold if threshold is None else threshold
        key = self._cache_key(image_bytes, threshold)
        cached = self._read_cache(key)
        cache_hit = cached is not None

        if cached is None:
            async with self._semaphore:
                cached = self._read_cache(key)
                cache_hit = cached is not None
                if cached is None:
                    results, products, summary = await asyncio.to_thread(self._search_sync, image_bytes, threshold)
                    cached = CacheItem(
                        created_at=time.monotonic(), query_id=str(uuid.uuid4()),
                        results=results, products=products, stock_summary=summary,
                    )
                    self._write_cache(key, cached)

        total_results = len(cached.results)
        has_more = offset + page_size < total_results
        return SearchResponse(
            query_id=cached.query_id,
            latency_ms=(time.perf_counter() - started) * 1000,
            model_version=self.embedder.model_version,
            index_version=self.index_version,
            results=cached.results[offset:offset + page_size],
            total_results=total_results,
            page_size=page_size,
            offset=offset,
            has_more=has_more,
            next_offset=offset + page_size if has_more else None,
            similarity_threshold=threshold,
            products=[cached.products[match.barcode_filename] for match in cached.results[offset:offset + page_size]],
            stock_summary=cached.stock_summary,
        ), cache_hit
