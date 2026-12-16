"""
Prometheus metrics for monitoring.
"""
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from fastapi import Response
import time
from functools import wraps

from ..utils.logger import get_logger


logger = get_logger(__name__)


# Define metrics
forecast_requests_total = Counter(
    "forecast_requests_total",
    "Total number of forecast requests",
    ["status"],
)

optimization_requests_total = Counter(
    "optimization_requests_total",
    "Total number of optimization requests",
    ["status"],
)

forecast_duration_seconds = Histogram(
    "forecast_duration_seconds",
    "Time spent generating forecasts",
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
)

optimization_duration_seconds = Histogram(
    "optimization_duration_seconds",
    "Time spent optimizing schedules",
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
)

model_predictions_total = Counter(
    "model_predictions_total",
    "Total number of model predictions made",
)

api_errors_total = Counter(
    "api_errors_total",
    "Total number of API errors",
    ["endpoint", "error_type"],
)

active_requests = Gauge(
    "active_requests",
    "Number of requests currently being processed",
)


def track_request_duration(metric: Histogram):
    """Decorator to track request duration."""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            start_time = time.time()
            try:
                result = await func(*args, **kwargs)
                return result
            finally:
                duration = time.time() - start_time
                metric.observe(duration)
        return wrapper
    return decorator


def get_metrics_endpoint():
    """Create metrics endpoint for Prometheus scraping."""
    async def metrics():
        return Response(
            content=generate_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )
    return metrics
