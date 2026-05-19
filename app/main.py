from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.config import SERVER_CONFIG, TRAINING_CONFIG
from app.models.database import init_db
from app.modules.inference import model_manager
from app.modules.storage import redis_storage
from app.monitoring.metrics import start_metrics_server, model_loaded
from app.api.rest import router as rest_router
from app.api.websocket import router as ws_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Запуск сервиса...")

    try:
        await init_db()
        logger.info("PostgreSQL: схема инициализирована.")
    except Exception as e:
        logger.warning(f"PostgreSQL недоступен: {e}")

    try:
        await redis_storage.connect()
    except Exception as e:
        logger.warning(f"Redis недоступен: {e}")

    try:
        model_manager.initialize(model_path=TRAINING_CONFIG.best_model_path, device="mps")
        model_loaded.set(1)
        logger.info("Модель загружена и готова к инференсу.")
    except FileNotFoundError as e:
        logger.warning(
            f"Модель не найдена: {e}\n"
            "Сервер запущен БЕЗ модели. "
            "Запустите обучение: python -m training.train --data_dir <путь>"
        )
        model_loaded.set(0)

    try:
        start_metrics_server()
        logger.info(f"Prometheus метрики: http://0.0.0.0:{8001}/metrics")
    except Exception as e:
        logger.warning(f"Prometheus не запущен: {e}")

    logger.info(f"Сервис запущен: http://{SERVER_CONFIG.host}:{SERVER_CONFIG.port}")

    yield

    logger.info("Остановка сервиса...")
    try:
        await redis_storage.disconnect()
    except Exception:
        pass
    model_loaded.set(0)
    logger.info("Сервис остановлен.")


app = FastAPI(
    title="Intelligent Emergency Audio Recognition System",
    description=(
        "Система интеллектуального распознавания аварийных аудиосигналов "
        "на базе EfficientNet-B0. Поддерживает пакетную обработку (REST) "
        "и потоковый анализ в реальном времени (WebSocket)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Роутеры
app.include_router(rest_router, prefix="/api/v1", tags=["Classification"])
app.include_router(ws_router, tags=["Streaming"])

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", tags=["Frontend"], include_in_schema=False)
async def frontend():
    index = "static/index.html"
    return FileResponse(str(index))
