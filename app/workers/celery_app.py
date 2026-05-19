"""
app/workers/celery_app.py — Celery воркер для асинхронных задач инференса.

Запуск воркера:
    celery -A app.workers.celery_app worker --loglevel=info
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict

from celery import Celery
from celery.exceptions import Retry

from app.config import STORAGE_CONFIG

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Инициализация Celery
# ---------------------------------------------------------------------------

celery_app = Celery(
    "emergency_audio",
    broker=STORAGE_CONFIG.celery_broker_url,
    backend=STORAGE_CONFIG.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,                 # подтверждение после выполнения
    worker_prefetch_multiplier=1,        # один таск за раз (GPU)
    task_soft_time_limit=30,             # мягкий лимит 30 с
    task_time_limit=60,                  # жёсткий лимит 60 с
    result_expires=3600,                 # TTL результата в backend
    # Явно указываем, где искать задачи, чтобы воркер их зарегистрировал
    imports=("app.workers.celery_app",),
)


# ---------------------------------------------------------------------------
# Вспомогательная функция: инициализация модели в воркере
# ---------------------------------------------------------------------------

def _ensure_model_ready() -> None:
    """
    Инициализирует ModelManager если он ещё не готов.

    В воркере Celery принудительно используется CPU.
    MPS (Apple Metal) несовместим с fork-based пулом процессов:
    Metal-контекст не переживает fork() и вызывает SIGABRT в дочернем процессе.

    Бросает исключение если модель не найдена —
    задача уйдёт в FAILURE с понятным сообщением вместо зависания в PENDING.
    """
    import torch
    from app.modules.inference import model_manager

    if model_manager.is_ready:
        return

    # MPS падает при fork — всегда CPU в воркере
    model_manager.initialize(device=torch.device("cpu"))


# ---------------------------------------------------------------------------
# Задача: пакетный инференс файла
# ---------------------------------------------------------------------------

@celery_app.task(
    name="app.workers.celery_app.classify_file_task",
    bind=True,
    max_retries=2,
    default_retry_delay=1,
)
def classify_file_task(self, file_bytes_hex: str, request_id: str) -> Dict[str, Any]:
    """
    Celery-задача: классификация аудиофайла.

    Args:
        file_bytes_hex: содержимое файла в hex (JSON-сериализуемо).
        request_id:     UUID запроса для обновления БД.

    Returns:
        dict с результатом классификации.
    """
    from app.modules.inference import inference_engine

    try:
        _ensure_model_ready()

        file_bytes = bytes.fromhex(file_bytes_hex)

        t0 = time.perf_counter()
        result_obj = inference_engine.batch_infer_file(file_bytes)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        result = result_obj.to_dict()
        result["inference_time_ms"] = round(elapsed_ms, 2)
        result["request_id"] = request_id

        logger.info(
            f"classify_file_task: {result['predicted_class']} "
            f"(conf={result['confidence']:.4f}, {elapsed_ms:.1f} мс)"
        )
        return result

    except Retry:
        raise
    except Exception as exc:
        logger.error(f"classify_file_task ошибка [{request_id}]: {exc}", exc_info=True)
        raise self.retry(exc=exc)


# ---------------------------------------------------------------------------
# Задача: одиночный сегмент (потоковый режим)
# ---------------------------------------------------------------------------

@celery_app.task(
    name="app.workers.celery_app.classify_segment_task",
    bind=True,
    max_retries=1,
)
def classify_segment_task(
    self,
    chunk_hex: str,
    session_id: str,
) -> Dict[str, Any]:
    """
    Celery-задача: классификация одного чанка потокового аудио.

    Args:
        chunk_hex:  numpy-массив отсчётов в hex.
        session_id: идентификатор WebSocket-сессии.
    """
    import numpy as np
    from app.modules.inference import inference_engine

    try:
        _ensure_model_ready()

        chunk = np.frombuffer(bytes.fromhex(chunk_hex), dtype=np.float32)

        t0 = time.perf_counter()
        result_obj = inference_engine.infer_segment(chunk)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        result = result_obj.to_dict()
        result["session_id"] = session_id
        result["inference_time_ms"] = round(elapsed_ms, 2)
        return result

    except Retry:
        raise
    except Exception as exc:
        logger.error(f"classify_segment_task ошибка [{session_id}]: {exc}", exc_info=True)
        raise self.retry(exc=exc)
