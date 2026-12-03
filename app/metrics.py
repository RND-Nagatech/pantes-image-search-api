from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.responses import Response

REQUEST_COUNT = Counter(
    "image_search_requests_total",
    "Total image search requests",
    ["status"],
)
REQUEST_LATENCY = Histogram(
    "image_search_request_latency_seconds",
    "Latency in seconds for image search requests",
    buckets=(0.05, 0.1, 0.2, 0.4, 0.8, 1.2, 2.0, 3.0, 5.0),
)
CACHE_HIT_COUNT = Counter("image_search_cache_hit_total", "Total query cache hits")


def metrics_response() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
