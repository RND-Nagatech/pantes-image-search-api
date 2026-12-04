from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_DIR = BACKEND_ROOT.parent / "diamond"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_prefix="APP_",
    )

    app_name: str = "Jewelry Image Search"
    app_version: str = "0.1.0"

    model_name: str = "facebook/dinov2-base"
    model_revision: str | None = None
    device: str = Field(default="auto", description="auto|cuda|mps|cpu")

    image_dir: str = str(DEFAULT_IMAGE_DIR)
    qdrant_url: str | None = "http://127.0.0.1:6333"
    qdrant_api_key: str = ""
    qdrant_prefer_grpc: bool = False
    qdrant_grpc_port: int = 6334
    qdrant_timeout_seconds: int = 30
    qdrant_path: str = str(BACKEND_ROOT / "data" / "qdrant-base")
    qdrant_collection: str = "pantes_images_base"
    index_root: str = str(BACKEND_ROOT / "data" / "indexes")
    current_index_pointer: str = str(BACKEND_ROOT / "data" / "indexes" / "current.json")

    default_top_k: int = 5
    max_top_k: int = 20
    ann_candidate_multiplier: int = 5
    default_page_size: int = 10
    max_page_size: int = 50
    max_search_offset: int = 10000
    similarity_threshold: float = Field(default=0.75, ge=-1, le=1)

    max_upload_size_mb: int = 10
    allowed_image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")

    inference_concurrency: int = 1
    search_timeout_ms: int = 15000

    query_cache_ttl_seconds: int = 60
    query_cache_max_entries: int = 1000
    cors_allowed_origins: str = "http://localhost:1754,http://127.0.0.1:1754"

    mongo_uri: str = ""
    mongo_center_db: str = ""
    mongo_tm_barang_collection: str = "tm_barang"
    mongo_tm_dept_collection: str = "tm_dept"
    mongo_field_barcode: str = "kode_barcode"
    mongo_query_timeout_ms: int = 10000
    product_batch_max: int = 50

    enc_key_dec: str = ""
    firebase_storage_url: str = ""
    firebase_service_account_file: str = ""
    firebase_manifest_path: str = str(BACKEND_ROOT / "data" / "firebase_images.json")
    firebase_query_timeout_seconds: int = 15


settings = Settings()


def _resolve_backend_path(value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else (BACKEND_ROOT / path).resolve())


for _path_field in (
    "image_dir",
    "qdrant_path",
    "index_root",
    "current_index_pointer",
    "firebase_manifest_path",
    "firebase_service_account_file",
):
    _path_value = getattr(settings, _path_field)
    if _path_value:
        setattr(settings, _path_field, _resolve_backend_path(_path_value))
