from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from mimetypes import guess_type
from threading import Lock
from typing import Any

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict

from app.config import settings
from app.embedder import ImageEmbedder
from app.image_utils import ImageValidationError, validate_image_upload
from app.local_catalog import BARCODE_PATTERN, catalog_image_path
from app.metrics import CACHE_HIT_COUNT, REQUEST_COUNT, REQUEST_LATENCY, metrics_response
from app.product_service import lookup_catalog_items, validate_barcodes
from app.qdrant_store import QdrantStore
from app.schemas import HealthResponse, ProductDetailsResponse, SearchResponse
from app.search_service import SearchService


class AppState:
    embedder: ImageEmbedder | None = None
    qdrant_store: QdrantStore | None = None
    index_version: str | None = None
    search_service: SearchService | None = None
    readiness_reason: str | None = None
    mongo_client: Any = None


state = AppState()
logger = logging.getLogger(__name__)
mongo_lock = Lock()


class ProductDetailsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    barcodes: list[str]
    query_id: str | None = None


def _center_database():
    if not settings.mongo_uri or not settings.mongo_center_db:
        raise HTTPException(status_code=503, detail="Database pusat belum dikonfigurasi di backend.")
    with mongo_lock:
        if state.mongo_client is None:
            from pymongo import MongoClient

            state.mongo_client = MongoClient(
                settings.mongo_uri,
                connectTimeoutMS=5000,
                serverSelectionTimeoutMS=5000,
                socketTimeoutMS=settings.mongo_query_timeout_ms,
                retryWrites=False,
            )
    return state.mongo_client[settings.mongo_center_db]


def _lookup_stock_products(barcodes: list[str]) -> list[dict[str, Any]]:
    try:
        return lookup_catalog_items(
            _center_database(), barcodes, key=settings.enc_key_dec,
            barcode_field=settings.mongo_field_barcode,
            barang_collection=settings.mongo_tm_barang_collection,
            dept_collection=settings.mongo_tm_dept_collection,
            timeout_ms=settings.mongo_query_timeout_ms,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Center stock lookup failed")
        raise HTTPException(status_code=503, detail="Stok database pusat belum bisa diperiksa. Coba lagi.") from exc


def create_app(load_models_on_startup: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state.embedder = None
        state.qdrant_store = None
        state.index_version = None
        state.search_service = None
        state.readiness_reason = None
        if load_models_on_startup:
            try:
                store = QdrantStore(
                    settings.qdrant_path,
                    settings.qdrant_collection,
                    url=settings.qdrant_url,
                    api_key=settings.qdrant_api_key,
                    prefer_grpc=settings.qdrant_prefer_grpc,
                    grpc_port=settings.qdrant_grpc_port,
                    timeout=settings.qdrant_timeout_seconds,
                )
                model_version = f"{settings.model_name}@{settings.model_revision or 'main'}"
                ready, index_version = store.index_info(model_version)
                if ready and index_version:
                    state.qdrant_store = store
                    state.index_version = index_version
                    state.embedder = ImageEmbedder(
                        settings.model_name, settings.model_revision, device=settings.device
                    )
                    state.search_service = SearchService(
                        state.embedder, store, index_version, catalog_lookup=_lookup_stock_products
                    )
                else:
                    store.close()
                    state.readiness_reason = (
                        "Indeks gambar belum siap. Pastikan Qdrant aktif, lalu jalankan "
                        "python scripts/index_qdrant.py --replace dari folder pantes-image-search-api, kemudian restart backend."
                    )
                    logger.warning("Qdrant catalog is empty or incompatible; run scripts/index_qdrant.py")
            except Exception:
                logger.exception("Search service could not be initialized")
                endpoint = settings.qdrant_url or settings.qdrant_path
                state.readiness_reason = (
                    f"Backend pencarian belum siap. Periksa koneksi Qdrant di {endpoint} "
                    "dan log startup backend."
                )
                if state.qdrant_store:
                    state.qdrant_store.close()
                    state.qdrant_store = None
        try:
            yield
        finally:
            state.search_service = None
            state.embedder = None
            if state.mongo_client is not None:
                state.mongo_client.close()
                state.mongo_client = None
            if state.qdrant_store:
                state.qdrant_store.close()
                state.qdrant_store = None

    app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan)
    allowed_origins = [origin.strip() for origin in settings.cors_allowed_origins.split(",") if origin.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/v1/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        model_loaded = state.embedder is not None
        mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        gpu_available = bool(torch.cuda.is_available() or mps_available)
        index_loaded = state.search_service is not None
        index_version = state.index_version

        status = "ok" if model_loaded and index_loaded else "degraded"
        return HealthResponse(
            status=status,
            model_loaded=model_loaded,
            index_loaded=index_loaded,
            gpu_available=gpu_available,
            app_version=settings.app_version,
            model_version=state.embedder.model_version if state.embedder else None,
            index_version=index_version,
            readiness_reason=state.readiness_reason,
        )

    @app.get("/metrics")
    async def metrics():
        return metrics_response()

    @app.post("/v1/search-by-image", response_model=SearchResponse)
    async def search_by_image(
        image: UploadFile = File(...),
        page_size: int | None = Form(default=None),
        offset: int = Form(default=0),
        top_k: int | None = Form(default=None),
    ):
        started = time.perf_counter()
        service = _require_search_service()

        requested_page_size = page_size if page_size is not None else top_k or settings.default_page_size
        if requested_page_size < 1 or requested_page_size > settings.max_page_size:
            raise HTTPException(status_code=422, detail=f"page_size must be 1..{settings.max_page_size}")
        if offset < 0 or offset > settings.max_search_offset:
            raise HTTPException(status_code=422, detail=f"offset must be 0..{settings.max_search_offset}")

        data = await image.read(settings.max_upload_size_mb * 1024 * 1024 + 1)
        try:
            validate_image_upload(image.filename, data)
        except ImageValidationError as exc:
            REQUEST_COUNT.labels(status="validation_error").inc()
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            timeout_s = settings.search_timeout_ms / 1000.0
            response, cache_hit = await asyncio.wait_for(
                service.search(data, requested_page_size, offset, settings.similarity_threshold),
                timeout=timeout_s,
            )
            if cache_hit:
                CACHE_HIT_COUNT.inc()
            REQUEST_COUNT.labels(status="ok").inc()
            return response
        except TimeoutError as exc:
            REQUEST_COUNT.labels(status="timeout").inc()
            raise HTTPException(status_code=504, detail="Search timeout") from exc
        except HTTPException:
            REQUEST_COUNT.labels(status="stock_unavailable").inc()
            raise
        except ImageValidationError as exc:
            REQUEST_COUNT.labels(status="validation_error").inc()
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            REQUEST_COUNT.labels(status="error").inc()
            raise HTTPException(status_code=500, detail="Unhandled search error") from exc
        finally:
            REQUEST_LATENCY.observe(time.perf_counter() - started)

    @app.post("/v1/product-details", response_model=ProductDetailsResponse)
    async def product_details(request: ProductDetailsRequest):
        try:
            barcodes = validate_barcodes(request.barcodes, settings.product_batch_max)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        try:
            database = _center_database()
            results = await asyncio.wait_for(
                asyncio.to_thread(
                    lookup_catalog_items,
                    database,
                    barcodes,
                    key=settings.enc_key_dec,
                    barcode_field=settings.mongo_field_barcode,
                    barang_collection=settings.mongo_tm_barang_collection,
                    dept_collection=settings.mongo_tm_dept_collection,
                    timeout_ms=settings.mongo_query_timeout_ms,
                ),
                timeout=max(10, 2 * settings.mongo_query_timeout_ms / 1000 + 5),
            )
        except HTTPException:
            raise
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="Pencarian detail di database pusat terlalu lama.") from exc
        except Exception as exc:
            logger.exception("Center product lookup failed")
            raise HTTPException(status_code=503, detail="Database pusat belum bisa diakses.") from exc
        return {
            "query_id": request.query_id,
            "requested_count": len(request.barcodes),
            "deduplicated_count": len(barcodes),
            "results": results,
        }

    @app.get("/v1/catalog-image/{barcode}")
    async def catalog_image(barcode: str):
        if not BARCODE_PATTERN.fullmatch(barcode):
            raise HTTPException(status_code=400, detail="Barcode tidak valid")
        try:
            image = catalog_image_path(settings.image_dir, barcode)
        except (FileNotFoundError, ValueError):
            image = None
        if image is None:
            raise HTTPException(status_code=404, detail="Gambar belum tersedia")
        return FileResponse(path=image, media_type=guess_type(image.name)[0] or "application/octet-stream", headers={
            "Cache-Control": "private, max-age=86400",
            "X-Content-Type-Options": "nosniff",
        })

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_, exc: HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})

    return app


def _require_search_service() -> SearchService:
    if state.search_service is None:
        raise HTTPException(
            status_code=503,
            detail=state.readiness_reason or "Backend pencarian belum siap. Periksa /v1/health dan log startup.",
        )
    return state.search_service


app = create_app(load_models_on_startup=True)
