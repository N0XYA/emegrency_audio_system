"""
app/monitoring/metrics.py — Prometheus-метрики системы.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, start_http_server

from app.config import MONITORING_CONFIG

PREFIX = MONITORING_CONFIG.metrics_prefix

# ---------------------------------------------------------------------------
# Счётчики
# ---------------------------------------------------------------------------

requests_total = Counter(
    f"{PREFIX}_requests_total",
    "Общее число HTTP-запросов",
    ["mode", "status"],            # mode: batch|stream; status: ok|error
)

detections_total = Counter(
    f"{PREFIX}_detections_total",
    "Число обнаруженных аварийных событий",
    ["class_name"],
)

# ---------------------------------------------------------------------------
# Гистограммы
# ---------------------------------------------------------------------------

inference_latency = Histogram(
    f"{PREFIX}_inference_latency_seconds",
    "Задержка инференса (секунды)",
    ["mode"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
)

preprocessing_latency = Histogram(
    f"{PREFIX}_preprocessing_latency_seconds",
    "Задержка предобработки (секунды)",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5],
)

# ---------------------------------------------------------------------------
# Gauge (текущее состояние)
# ---------------------------------------------------------------------------

active_ws_connections = Gauge(
    f"{PREFIX}_active_websocket_connections",
    "Число активных WebSocket-соединений",
)

queue_size = Gauge(
    f"{PREFIX}_queue_size",
    "Размер очереди Celery",
)

model_loaded = Gauge(
    f"{PREFIX}_model_loaded",
    "1 если модель загружена, 0 иначе",
)

# ---------------------------------------------------------------------------
# Запуск HTTP-сервера метрик
# ---------------------------------------------------------------------------

def start_metrics_server() -> None:
    """
    Запускает HTTP-сервер Prometheus на порту из конфига.
    Вызывается один раз при старте приложения.
    """
    port = MONITORING_CONFIG.prometheus_port
    start_http_server(port)
