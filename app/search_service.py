from __future__ import annotations

import asyncio
import hashlib
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from app.config import settings
from app.embedder import ImageEmbedder
from app.image_utils import load_image_from_bytes
from app.qdrant_store import QdrantStore
from app.schemas import SearchResponse, SearchResult


@dataclass(slots=True)
class CacheItem:
    created_at: float
    response: SearchResponse


class SearchService:
    def __init__(self, embedder: ImageEmbedder, store: QdrantStore, index_version: str):
        self.embedder = embedder
        self.store = store
        self.index_version = index_version
        self._semaphore = asyncio.Semaphore(settings.inference_concurrency)
        self._cache: OrderedDict[str, CacheItem] = OrderedDict()

    def _cache_key(self, image_bytes: bytes, page_size: int, offset: int, threshold: float) -> str:
        digest = hashlib.sha256(image_bytes).hexdigest()
        return f"{digest}:{page_size}:{offset}:{threshold:.6f}:{self.index_version}"

    def _read_cache(self, key: str) -> SearchResponse | None:
        now = time.time()
        item = self._cache.get(key)
        if not item:
            return None
        if now - item.created_at > settings.query_cache_ttl_seconds:
            self._cache.pop(key, None)
            return None
        self._cache.move_to_end(key)
        return item.response

    def _write_cache(self, key: str, response: SearchResponse) -> None:
        self._cache[key] = CacheItem(created_at=time.time(), response=response)
        self._cache.move_to_end(key)
        while len(self._cache) > settings.query_cache_max_entries:
            self._cache.popitem(last=False)

    def _search_sync(self, image_bytes: bytes, page_size: int, offset: int, threshold: float) -> SearchResponse:
        started = time.perf_counter()
        image = load_image_from_bytes(image_bytes)
        query_vec = self.embedder.encode_images([image]).astype(np.float32)[0]
        hits = self.store.search(
            query_vec,
            page_size + 1,
            offset=offset,
            score_threshold=threshold,
        )
        has_more = len(hits) > page_size
        return SearchResponse(
            query_id=str(uuid.uuid4()),
            latency_ms=(time.perf_counter() - started) * 1000,
            model_version=self.embedder.model_version,
            index_version=self.index_version,
            results=[SearchResult(barcode_filename=barcode, score=score) for barcode, score in hits[:page_size]],
            page_size=page_size,
            offset=offset,
            has_more=has_more,
            next_offset=offset + page_size if has_more else None,
            similarity_threshold=threshold,
        )

    async def search(
        self,
        image_bytes: bytes,
        page_size: int,
        offset: int = 0,
        threshold: float | None = None,
    ) -> tuple[SearchResponse, bool]:
        threshold = settings.similarity_threshold if threshold is None else threshold
        key = self._cache_key(image_bytes, page_size, offset, threshold)
        cached = self._read_cache(key)
        if cached is not None:
            return cached, True

        async with self._semaphore:
            response = await asyncio.to_thread(self._search_sync, image_bytes, page_size, offset, threshold)
            self._write_cache(key, response)
            return response, False
