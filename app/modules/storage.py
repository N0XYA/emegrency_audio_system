"""
app/modules/storage.py — Модуль хранения и мониторинга.

Подсистемы:
  - PostgresStorage : сохранение запросов и результатов
  - RedisStorage    : кэш результатов и управление WebSocket-сессиями
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from datetime import datetime
from typing import Any, Dict, Optional

import redis.asyncio as aioredis
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import STORAGE_CONFIG
from app.models.database import (
    ClassificationRequest, ClassificationResult,
    StreamingSession, get_session_factory,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Redis
# ---------------------------------------------------------------------------

class RedisStorage:
    """
    Быстрое хранилище для кэширования результатов и управления сессиями.
    """

    def __init__(self):
        self._client: Optional[aioredis.Redis] = None

    async def connect(self) -> None:
        self._client = await aioredis.from_url(
            STORAGE_CONFIG.redis_url,
            encoding="utf-8",
            decode_responses=True,
        )
        logger.info("Redis подключён.")

    async def disconnect(self) -> None:
        if self._client:
            await self._client.close()

    def _client_or_raise(self) -> aioredis.Redis:
        if self._client is None:
            raise RuntimeError("RedisStorage не подключён. Вызовите connect().")
        return self._client

    # --- Кэш результатов ---

    @staticmethod
    def _cache_key(file_bytes: bytes) -> str:
        digest = hashlib.sha256(file_bytes).hexdigest()
        return f"result:{digest}"

    async def get_cached_result(self, file_bytes: bytes) -> Optional[Dict]:
        key = self._cache_key(file_bytes)
        raw = await self._client_or_raise().get(key)
        if raw:
            logger.debug(f"Cache HIT: {key}")
            return json.loads(raw)
        return None

    async def cache_result(self, file_bytes: bytes, result: Dict) -> None:
        key = self._cache_key(file_bytes)
        await self._client_or_raise().setex(
            key,
            STORAGE_CONFIG.cache_ttl_seconds,
            json.dumps(result),
        )
        logger.debug(f"Cache SET: {key}")

    # --- Управление WebSocket-сессиями ---

    def _session_key(self, session_id: str) -> str:
        return f"session:{session_id}"

    async def create_session(self, session_id: str, client_ip: str) -> None:
        key = self._session_key(session_id)
        data = {
            "session_id": session_id,
            "client_ip": client_ip,
            "created_at": datetime.utcnow().isoformat(),
            "chunks_received": 0,
            "detections": 0,
        }
        await self._client_or_raise().setex(
            key,
            STORAGE_CONFIG.session_ttl_seconds,
            json.dumps(data),
        )
        logger.info(f"WebSocket-сессия создана: {session_id}")

    async def get_session(self, session_id: str) -> Optional[Dict]:
        raw = await self._client_or_raise().get(self._session_key(session_id))
        return json.loads(raw) if raw else None

    async def update_session(self, session_id: str, **kwargs) -> None:
        key = self._session_key(session_id)
        raw = await self._client_or_raise().get(key)
        if raw:
            data = json.loads(raw)
            data.update(kwargs)
            await self._client_or_raise().setex(
                key,
                STORAGE_CONFIG.session_ttl_seconds,
                json.dumps(data),
            )

    async def delete_session(self, session_id: str) -> None:
        await self._client_or_raise().delete(self._session_key(session_id))
        logger.info(f"Сессия удалена: {session_id}")


# ---------------------------------------------------------------------------
# PostgreSQL
# ---------------------------------------------------------------------------

class PostgresStorage:
    """
    Долговременное хранилище результатов классификации.
    """

    @staticmethod
    async def _get_session() -> AsyncSession:
        factory = get_session_factory()
        return factory()

    async def save_request(
        self,
        mode: str,
        filename: Optional[str] = None,
        file_size_bytes: Optional[int] = None,
        session_id: Optional[str] = None,
        client_ip: Optional[str] = None,
    ) -> str:
        """
        Создаёт запись запроса. Возвращает request_id (str UUID).
        """
        async with await self._get_session() as session:
            req = ClassificationRequest(
                id=uuid.uuid4(),
                mode=mode,
                filename=filename,
                file_size_bytes=file_size_bytes,
                session_id=session_id,
                client_ip=client_ip,
                status="processing",
            )
            session.add(req)
            await session.commit()
            return str(req.id)

    async def save_result(
        self,
        request_id: str,
        predicted_class: str,
        confidence: float,
        probabilities: Dict[str, float],
        num_frames: int = 1,
        inference_time_ms: float = 0.0,
    ) -> None:
        """
        Сохраняет результат классификации и помечает запрос как выполненный.
        """
        # Импорт здесь, чтобы избежать циклической зависимости storage ↔ inference.
        from app.modules.inference import EMERGENCY_CLASSES

        async with await self._get_session() as session:
            result = ClassificationResult(
                id=uuid.uuid4(),
                request_id=uuid.UUID(request_id),
                predicted_class=predicted_class,
                confidence=confidence,
                probabilities=probabilities,
                num_frames=num_frames,
                inference_time_ms=round(inference_time_ms, 2),
                is_alert=(predicted_class in EMERGENCY_CLASSES),
            )
            session.add(result)

            # Обновляем статус запроса
            req = await session.get(ClassificationRequest, uuid.UUID(request_id))
            if req:
                req.status = "done"

            await session.commit()

    async def save_error(self, request_id: str, error_message: str) -> None:
        async with await self._get_session() as session:
            req = await session.get(ClassificationRequest, uuid.UUID(request_id))
            if req:
                req.status = "error"
                req.error_message = error_message
                await session.commit()

    async def save_streaming_session(
        self, session_id: str, client_ip: Optional[str] = None
    ) -> None:
        async with await self._get_session() as session:
            s = StreamingSession(
                id=session_id,
                client_ip=client_ip,
            )
            session.add(s)
            try:
                await session.commit()
            except Exception:
                await session.rollback()

    async def update_streaming_session(
        self, session_id: str, chunks_received: int = 0, detections: int = 0
    ) -> None:
        async with await self._get_session() as session:
            s = await session.get(StreamingSession, session_id)
            if s:
                s.total_chunks_received += chunks_received
                s.total_detections += detections
                s.last_activity = datetime.utcnow()
                await session.commit()

    async def close_streaming_session(self, session_id: str) -> None:
        async with await self._get_session() as session:
            s = await session.get(StreamingSession, session_id)
            if s:
                s.is_active = False
                s.last_activity = datetime.utcnow()
                await session.commit()


# Глобальные экземпляры
redis_storage = RedisStorage()
postgres_storage = PostgresStorage()
