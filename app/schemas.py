from typing import Literal

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    barcode_filename: str = Field(description="Barcode filename from indexed catalog image")
    score: float = Field(ge=-1, le=1, description="Raw cosine similarity, not a probability")


class SearchResponse(BaseModel):
    query_id: str
    latency_ms: float
    model_version: str
    index_version: str
    results: list[SearchResult]
    page_size: int = Field(default=10, ge=1)
    offset: int = Field(default=0, ge=0)
    has_more: bool = False
    next_offset: int | None = Field(default=None, ge=0)
    similarity_threshold: float = Field(default=0.75, ge=-1, le=1)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    index_loaded: bool
    gpu_available: bool
    app_version: str
    model_version: str | None = None
    index_version: str | None = None
    readiness_reason: str | None = None


class CatalogItem(BaseModel):
    kode_dept: str | None
    nama_jenis: str | None
    stock_on_hand: int | float | None


class CatalogProduct(BaseModel):
    barcode: str
    status: Literal["ok", "partial", "not_found"]
    items: list[CatalogItem]
    total_items: int


class ProductDetailsResponse(BaseModel):
    query_id: str | None
    requested_count: int
    deduplicated_count: int
    results: list[CatalogProduct]
