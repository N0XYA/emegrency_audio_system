"""
app/modules/inference.py — Модуль инференса.

Компоненты:
  - ModelManager   : однократная загрузка модели при старте сервиса
  - InferenceEngine: пакетный и потоковый инференс
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch

from app.config import (
    CLASSES, IDX_TO_CLASS, MODEL_CONFIG, TRAINING_CONFIG,
    POSTPROCESSING_CONFIG,
)
from app.modules.model import EmergencyAudioClassifier
from app.modules.preprocessing import (
    get_normalizer, preprocess_file, preprocess_chunk,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Менеджер модели (Singleton)
# ---------------------------------------------------------------------------

class ModelManager:
    """
    Загружает модель один раз при старте сервиса и хранит её в памяти.
    Потокобезопасен для read-only инференса.
    """

    _instance: Optional["ModelManager"] = None

    def __new__(cls) -> "ModelManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def initialize(
        self,
        model_path: Optional[Path] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        if self._initialized:
            logger.info("ModelManager уже инициализирован.")
            return

        if device is None:
            # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = device

        if model_path is None:
            model_path = TRAINING_CONFIG.best_model_path

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Файл модели не найден: {model_path}. "
                "Сначала запустите обучение: python -m training.train --data_dir <путь>"
            )

        logger.info(f"Загрузка модели с {model_path} на {device}...")
        t0 = time.perf_counter()
        self.model = EmergencyAudioClassifier.load(model_path, device=device)
        self.model = self.model.to(device) 
        self.model.eval()
        elapsed = time.perf_counter() - t0
        logger.info(f"Модель загружена за {elapsed:.2f} с")

        # Загружаем статистики нормализации
        norm = get_normalizer()
        if not norm._loaded:
            loaded = norm.load()
            if not loaded:
                logger.warning(
                    "Статистики нормализации не найдены — нормализация отключена. "
                    "Запустите обучение для их вычисления."
                )

        self._initialized = True

    @property
    def is_ready(self) -> bool:
        return self._initialized

    def get_model(self) -> EmergencyAudioClassifier:
        if not self._initialized:
            raise RuntimeError("ModelManager не инициализирован. Вызовите initialize().")
        return self.model


# Глобальный экземпляр
model_manager = ModelManager()


# ---------------------------------------------------------------------------
# Результат классификации
# ---------------------------------------------------------------------------

class ClassificationResult:
    def __init__(
        self,
        probabilities: np.ndarray,          # [num_classes] float32
        class_names: List[str] = CLASSES,
    ):
        self.probabilities = probabilities
        self.class_names = class_names
        self.predicted_idx: int = int(np.argmax(probabilities))
        self.predicted_class: str = class_names[self.predicted_idx]
        self.confidence: float = float(probabilities[self.predicted_idx])

    def to_dict(self) -> Dict:
        return {
            "predicted_class": self.predicted_class,
            "confidence": round(self.confidence, 4),
            "probabilities": {
                cls: round(float(p), 4)
                for cls, p in zip(self.class_names, self.probabilities)
            },
        }

    def __repr__(self) -> str:
        return (
            f"ClassificationResult("
            f"class={self.predicted_class}, "
            f"confidence={self.confidence:.4f})"
        )


# ---------------------------------------------------------------------------
# Движок инференса
# ---------------------------------------------------------------------------

class InferenceEngine:
    """
    Выполняет классификацию аудиосегментов.

    Поддерживает:
      - batch_infer_file : весь файл → усреднение по фреймам
      - infer_segment    : один сегмент (потоковый режим)
      - batch_infer_segments : список тензоров → список результатов
    """

    def __init__(self, manager: ModelManager = model_manager):
        self._manager = manager

    @torch.no_grad()
    def _forward_batch(self, tensors: List[torch.Tensor]) -> np.ndarray:
        """
        Прямой проход пакета тензоров [3, 128, 32] через сеть.

        Returns:
            np.ndarray [N, num_classes]
        """
        model = self._manager.get_model()
        device = self._manager.device

        batch = torch.stack(tensors, dim=0).to(device)   # [N, 3, 128, 32]
        probs = model(batch).cpu().numpy()                # [N, num_classes]
        return probs

    # ------------------------------------------------------------------
    # Пакетный режим: весь файл
    # ------------------------------------------------------------------

    def batch_infer_file(
        self,
        source: Union[str, Path, bytes],
    ) -> ClassificationResult:
        """
        Инференс аудиофайла целиком.

        Все сегменты обрабатываются за один прямой проход.
        Итоговое решение — мягкое голосование (усреднение вероятностей).

        Returns:
            ClassificationResult с усреднёнными вероятностями.
        """
        t0 = time.perf_counter()

        # Предобработка
        segments = preprocess_file(source, normalize=True)
        if not segments:
            raise ValueError("Не удалось извлечь сегменты из аудиофайла.")

        # Инференс пакетом
        probs_matrix = self._forward_batch(segments)   # [M, C]

        # Мягкое голосование: среднее по фреймам
        avg_probs = probs_matrix.mean(axis=0)          # [C]

        elapsed = time.perf_counter() - t0
        logger.debug(
            f"batch_infer_file: {len(segments)} сегментов, "
            f"результат={CLASSES[avg_probs.argmax()]}, "
            f"время={elapsed*1000:.1f} мс"
        )

        return ClassificationResult(avg_probs)

    # ------------------------------------------------------------------
    # Потоковый режим: один сегмент
    # ------------------------------------------------------------------

    def infer_segment(self, chunk: np.ndarray) -> ClassificationResult:
        """
        Инференс одного чанка из потокового буфера.

        Args:
            chunk: np.ndarray [segment_samples] float32, 16 кГц, mono

        Returns:
            ClassificationResult
        """
        mel = preprocess_chunk(chunk, normalize=True)     # [3, 128, 32]
        probs = self._forward_batch([mel])                # [1, C]
        return ClassificationResult(probs[0])

    # ------------------------------------------------------------------
    # Пакетный инференс списка тензоров
    # ------------------------------------------------------------------

    def batch_infer_segments(
        self, tensors: List[torch.Tensor]
    ) -> List[ClassificationResult]:
        """
        Инференс списка уже предобработанных тензоров [3, 128, 32].

        Returns:
            Список ClassificationResult (по одному на тензор).
        """
        probs_matrix = self._forward_batch(tensors)   # [N, C]
        return [ClassificationResult(probs_matrix[i]) for i in range(len(tensors))]


# Глобальный экземпляр движка
inference_engine = InferenceEngine(model_manager)
