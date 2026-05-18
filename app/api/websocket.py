"""
app/api/websocket.py — WebSocket контроллер для потоковой классификации.

Протокол:
  Клиент подключается к /ws/stream.
  Сервер отвечает {"event": "connected", "session_id": "..."}

  Клиент периодически отправляет:
    - бинарные фреймы: raw PCM float32 mono 16 кГц (chunk_samples отсчётов)
    - или JSON: {"type": "ping"}

  Сервер отвечает JSON:
    - {"event": "result", "predicted_class": ..., "confidence": ..., ...}
    - {"event": "detection", "class": ..., "confidence": ..., ...}  — при аварии
    - {"event": "pong"}
    - {"event": "error", "detail": "..."}
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections import deque

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.config import AUDIO_CONFIG, SERVER_CONFIG, CLASSES
from app.modules.inference import inference_engine, model_manager
from app.modules.postprocessing import DecisionAggregator
from app.modules.storage import redis_storage, postgres_storage
from app.monitoring.metrics import active_ws_connections, detections_total

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Менеджер сессий (in-memory)
# ---------------------------------------------------------------------------

class SessionManager:
    """
    Хранит активные WebSocket-сессии с их состоянием:
      - кольцевой буфер аудиоданных
      - агрегатор решений (постобработка)
    """

    def __init__(self):
        self._sessions: dict[str, dict] = {}

    def create(self, session_id: str) -> dict:
        state = {
            "session_id": session_id,
            "ring_buffer": np.zeros(AUDIO_CONFIG.segment_samples, dtype=np.float32),
            "buffer_fill": 0,
            "aggregator": DecisionAggregator(session_id=session_id),
            "chunks_received": 0,
            "detections": 0,
            "created_at": time.time(),
        }
        self._sessions[session_id] = state
        return state

    def get(self, session_id: str) -> dict | None:
        return self._sessions.get(session_id)

    def remove(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def count(self) -> int:
        return len(self._sessions)


session_manager = SessionManager()


# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------

def update_ring_buffer(
    ring: np.ndarray,
    new_chunk: np.ndarray,
) -> np.ndarray:
    """
    Обновляет кольцевой буфер методом скольжения:
    вытесняет старые отсчёты, добавляет новые.

    ring:      [segment_samples] float32   — текущее содержимое буфера
    new_chunk: [chunk_samples]   float32   — входящий чанк

    Returns:
        обновлённый буфер [segment_samples]
    """
    seg_len = AUDIO_CONFIG.segment_samples     # 16 000
    chunk_len = len(new_chunk)

    # Сдвигаем буфер влево на chunk_len и добавляем новый чанк справа
    ring = np.roll(ring, -chunk_len)
    ring[-chunk_len:] = new_chunk[:seg_len]    # защита от больших чанков
    return ring


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------

@router.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket):
    await websocket.accept()

    session_id = str(uuid.uuid4())
    client_ip = websocket.client.host if websocket.client else "unknown"

    # Инициализация сессии
    state = session_manager.create(session_id)
    await redis_storage.create_session(session_id, client_ip)
    await postgres_storage.save_streaming_session(session_id, client_ip)
    active_ws_connections.inc()

    logger.info(f"WebSocket подключён: session={session_id}, ip={client_ip}")

    # Сообщаем клиенту его session_id
    await websocket.send_json({
        "event": "connected",
        "session_id": session_id,
        "chunk_samples": SERVER_CONFIG.ws_chunk_samples,
        "sample_rate": AUDIO_CONFIG.sample_rate,
        "classes": CLASSES,
    })

    try:
        while True:
            # Получаем данные (bytes или text)
            message = await websocket.receive()

            # --- Текстовое сообщение (ping или команды) ---
            if "text" in message and message["text"]:
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
                    await websocket.send_json({"event": "error", "detail": "Invalid JSON"})
                    continue

                if data.get("type") == "ping":
                    await websocket.send_json({"event": "pong"})
                    continue

                if data.get("type") == "reset":
                    state["aggregator"].reset()
                    state["ring_buffer"] = np.zeros(AUDIO_CONFIG.segment_samples, dtype=np.float32)
                    await websocket.send_json({"event": "reset_ok"})
                    continue

            # --- Бинарный фрейм: PCM float32 ---
            if "bytes" in message and message["bytes"]:
                raw_bytes = message["bytes"]

                try:
                    chunk = np.frombuffer(raw_bytes, dtype=np.float32)
                except ValueError as e:
                    await websocket.send_json({"event": "error", "detail": f"Bad audio data: {e}"})
                    continue

                # Проверка длины чанка
                expected = SERVER_CONFIG.ws_chunk_samples
                if len(chunk) != expected:
                    await websocket.send_json({
                        "event": "error",
                        "detail": f"Ожидается {expected} отсчётов, получено {len(chunk)}",
                    })
                    continue

                # Обновляем кольцевой буфер
                state["ring_buffer"] = update_ring_buffer(state["ring_buffer"], chunk)
                state["chunks_received"] += 1

                # Инференс на текущем содержимом буфера
                if not model_manager.is_ready:
                    await websocket.send_json({
                        "event": "error",
                        "detail": "Модель не загружена",
                    })
                    continue

                try:
                    t0 = time.perf_counter()
                    result_obj = inference_engine.infer_segment(state["ring_buffer"])
                    elapsed_ms = (time.perf_counter() - t0) * 1000

                    probs_np = result_obj.probabilities

                    # Постобработка (сглаживание + пороговая логика)
                    event = state["aggregator"].process(probs_np)

                    # Базовый ответ с вероятностями
                    response = {
                        "event": "result",
                        "predicted_class": result_obj.predicted_class,
                        "confidence": result_obj.confidence,
                        "probabilities": result_obj.to_dict()["probabilities"],
                        "inference_time_ms": round(elapsed_ms, 2),
                        "chunk_idx": state["chunks_received"],
                    }
                    await websocket.send_json(response)

                    # Событие обнаружения
                    if event is not None:
                        alert = event.to_dict()
                        await websocket.send_json(alert)
                        state["detections"] += 1
                        detections_total.labels(class_name=event.class_name).inc()

                        # Обновляем Redis-сессию
                        await redis_storage.update_session(
                            session_id,
                            chunks_received=state["chunks_received"],
                            detections=state["detections"],
                        )

                except Exception as e:
                    logger.error(f"Ошибка инференса [{session_id}]: {e}")
                    await websocket.send_json({"event": "error", "detail": str(e)})

    except WebSocketDisconnect:
        logger.info(f"WebSocket отключён: session={session_id}")

    except Exception as e:
        logger.error(f"WebSocket ошибка [{session_id}]: {e}")
        try:
            await websocket.send_json({"event": "error", "detail": str(e)})
        except Exception:
            pass

    finally:
        # Очистка сессии
        session_manager.remove(session_id)
        active_ws_connections.dec()
        await redis_storage.delete_session(session_id)
        await postgres_storage.close_streaming_session(session_id)
        await postgres_storage.update_streaming_session(
            session_id,
            chunks_received=state.get("chunks_received", 0),
            detections=state.get("detections", 0),
        )
        logger.info(
            f"Сессия завершена: {session_id}, "
            f"чанков={state.get('chunks_received', 0)}, "
            f"обнаружений={state.get('detections', 0)}"
        )
