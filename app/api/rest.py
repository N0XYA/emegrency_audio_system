"""
app/api/rest.py — HTTP REST контроллер.

Эндпоинты:
  POST /classify          — загрузка файла, синхронная классификация
  POST /classify/async    — загрузка файла, асинхронная (Celery)
  GET  /classify/result/{task_id} — получение результата async-задачи
  GET  /health            — статус сервиса
  GET  /classes           — список поддерживаемых классов
"""

from __future__ import annotations

import io
import logging
import time
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.config import SERVER_CONFIG, CLASSES, POSTPROCESSING_CONFIG
from app.modules.inference import inference_engine, model_manager, EMERGENCY_CLASSES
from app.modules.storage import redis_storage, postgres_storage
from app.monitoring.metrics import (
    requests_total, detections_total, inference_latency,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Схемы ответов
# ---------------------------------------------------------------------------

class ClassificationResponse(BaseModel):
    request_id: str
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    num_frames: int
    inference_time_ms: float
    is_alert: bool


class AsyncTaskResponse(BaseModel):
    task_id: str
    request_id: str
    status: str = "queued"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str = "1.0.0"


# ---------------------------------------------------------------------------
# Валидация файла
# ---------------------------------------------------------------------------

def validate_file(file: UploadFile) -> None:
    max_size = SERVER_CONFIG.max_file_size_mb * 1024 * 1024

    ext = (file.filename or "").rsplit(".", 1)[-1].lower()
    if ext not in SERVER_CONFIG.allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Неподдерживаемый формат: .{ext}. Разрешены: {SERVER_CONFIG.allowed_extensions}",
        )


# ---------------------------------------------------------------------------
# Эндпоинты
# ---------------------------------------------------------------------------

@router.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok" if model_manager.is_ready else "model_not_loaded",
        model_loaded=model_manager.is_ready,
    )


@router.get("/classes")
async def get_classes():
    return {"classes": CLASSES}


@router.post("/classify", response_model=ClassificationResponse)
async def classify_sync(
    request: Request,
    file: UploadFile = File(..., description="Аудиофайл WAV/MP3/FLAC"),
):
    """
    Синхронная классификация аудиофайла.

    Файл обрабатывается в текущем потоке. Подходит для небольших файлов.
    """
    validate_file(file)

    file_bytes = await file.read()
    if len(file_bytes) > SERVER_CONFIG.max_file_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Файл превышает {SERVER_CONFIG.max_file_size_mb} МБ.",
        )

    # Проверяем кэш
    cached = await redis_storage.get_cached_result(file_bytes)
    if cached:
        logger.debug("Возвращаем кэшированный результат.")
        return JSONResponse(content=cached)

    # Сохраняем запрос в БД
    client_ip = request.client.host if request.client else None
    request_id = await postgres_storage.save_request(
        mode="batch",
        filename=file.filename,
        file_size_bytes=len(file_bytes),
        client_ip=client_ip,
    )

    try:
        t0 = time.perf_counter()
        result_obj = inference_engine.batch_infer_file(io.BytesIO(file_bytes))
        elapsed_ms = (time.perf_counter() - t0) * 1000

        result_dict = result_obj.to_dict()
        # Аварийный сигнал — это предсказание из множества EMERGENCY_CLASSES.
        # Раньше сравнивалось с "background_noise", которого нет в CLASSES,
        # из-за чего is_alert всегда был True.
        is_alert = result_dict["predicted_class"] in EMERGENCY_CLASSES

        response_data = {
            "request_id": request_id,
            "predicted_class": result_dict["predicted_class"],
            "confidence": result_dict["confidence"],
            "probabilities": result_dict["probabilities"],
            "num_frames": 1,
            "inference_time_ms": round(elapsed_ms, 2),
            "is_alert": is_alert,
        }

        # Сохраняем результат
        await postgres_storage.save_result(
            request_id=request_id,
            predicted_class=result_dict["predicted_class"],
            confidence=result_dict["confidence"],
            probabilities=result_dict["probabilities"],
            inference_time_ms=elapsed_ms,
        )

        # Кэшируем
        await redis_storage.cache_result(file_bytes, response_data)

        # Метрики
        requests_total.labels(mode="batch", status="ok").inc()
        inference_latency.labels(mode="batch").observe(elapsed_ms / 1000)
        if is_alert:
            detections_total.labels(class_name=result_dict["predicted_class"]).inc()

        return JSONResponse(content=response_data)

    except Exception as e:
        await postgres_storage.save_error(request_id, str(e))
        requests_total.labels(mode="batch", status="error").inc()
        logger.error(f"Ошибка классификации: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ошибка при классификации: {str(e)}",
        )


@router.post("/classify/async", response_model=AsyncTaskResponse)
async def classify_async(
    request: Request,
    file: UploadFile = File(...),
):
    """
    Асинхронная классификация через Celery.

    Возвращает task_id немедленно. Результат можно получить через
    GET /classify/result/{task_id}.
    """
    from app.workers.celery_app import celery_app as _celery

    validate_file(file)
    file_bytes = await file.read()

    client_ip = request.client.host if request.client else None
    request_id = await postgres_storage.save_request(
        mode="batch",
        filename=file.filename,
        file_size_bytes=len(file_bytes),
        client_ip=client_ip,
    )

    # Передаём байты через hex (JSON-сериализуемо).
    # Используем send_task по полному имени — задача надёжно маршрутизируется
    # к воркеру вне зависимости от того, зарегистрирована ли она в текущем процессе.
    task = _celery.send_task(
        "app.workers.celery_app.classify_file_task",
        args=[file_bytes.hex(), request_id],
    )

    return AsyncTaskResponse(task_id=task.id, request_id=request_id)


@router.get("/classify/result/{task_id}")
async def get_task_result(task_id: str):
    """
    Получение результата асинхронной задачи по task_id.
    """
    from celery.result import AsyncResult
    from app.workers.celery_app import celery_app as _celery

    result = AsyncResult(task_id, app=_celery)

    if result.state == "PENDING":
        return {"task_id": task_id, "status": "pending"}
    elif result.state == "STARTED":
        return {"task_id": task_id, "status": "processing"}
    elif result.state == "SUCCESS":
        return {"task_id": task_id, "status": "done", "result": result.result}
    elif result.state == "FAILURE":
        return {"task_id": task_id, "status": "error", "detail": str(result.info)}
    else:
        return {"task_id": task_id, "status": result.state}
