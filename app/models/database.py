"""
app/models/database.py — SQLAlchemy модели для PostgreSQL.

Таблицы:
  - classification_requests : метаданные каждого запроса
  - classification_results  : результаты классификации
  - streaming_sessions      : активные WebSocket-сессии
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    JSON, Boolean, Column, DateTime, Float, ForeignKey,
    Integer, String, Text, create_engine,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, relationship

from app.config import STORAGE_CONFIG


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Таблицы
# ---------------------------------------------------------------------------

class ClassificationRequest(Base):
    """
    Метаданные запроса классификации (REST или WebSocket).
    """
    __tablename__ = "classification_requests"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    mode = Column(String(16), nullable=False)          # "batch" | "stream"
    filename = Column(String(512), nullable=True)      # оригинальное имя файла
    file_size_bytes = Column(Integer, nullable=True)
    duration_seconds = Column(Float, nullable=True)
    session_id = Column(String(64), nullable=True)     # для stream-режима
    client_ip = Column(String(64), nullable=True)
    status = Column(String(32), default="pending")     # pending|processing|done|error
    error_message = Column(Text, nullable=True)

    result = relationship("ClassificationResult", back_populates="request", uselist=False)


class ClassificationResult(Base):
    """
    Результат классификации, привязанный к запросу.
    """
    __tablename__ = "classification_results"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    request_id = Column(UUID(as_uuid=True), ForeignKey("classification_requests.id"), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    predicted_class = Column(String(64), nullable=False)
    confidence = Column(Float, nullable=False)
    probabilities = Column(JSON, nullable=False)       # {class_name: float}
    num_frames = Column(Integer, nullable=True)        # число сегментов
    inference_time_ms = Column(Float, nullable=True)   # задержка инференса

    is_alert = Column(Boolean, default=False)          # True если predicted_class — аварийный (сирена)

    request = relationship("ClassificationRequest", back_populates="result")


class StreamingSession(Base):
    """
    Активная WebSocket-сессия клиента.
    """
    __tablename__ = "streaming_sessions"

    id = Column(String(64), primary_key=True)         # уникальный session_id
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    last_activity = Column(DateTime, default=datetime.utcnow, nullable=False)
    client_ip = Column(String(64), nullable=True)
    is_active = Column(Boolean, default=True)
    total_chunks_received = Column(Integer, default=0)
    total_detections = Column(Integer, default=0)


# ---------------------------------------------------------------------------
# Движок и сессия (async)
# ---------------------------------------------------------------------------

_engine = None
_session_factory = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = create_async_engine(
            STORAGE_CONFIG.postgres_url,
            pool_pre_ping=True,
            echo=False,
        )
    return _engine


def get_session_factory():
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _session_factory


async def get_db_session() -> AsyncSession:
    """Dependency для FastAPI (используется через Depends)."""
    factory = get_session_factory()
    async with factory() as session:
        yield session


async def init_db() -> None:
    """Создаёт все таблицы если они не существуют."""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
