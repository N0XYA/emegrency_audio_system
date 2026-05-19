"""
app/modules/inference.py — Модуль инференса.

Компоненты:
  - ModelManager   : однократная загрузка модели при старте сервиса
  - InferenceEngine: пакетный и потоковый инференс

Важно: модель возвращает логиты. Softmax применяется здесь явно,
чтобы не смешивать его с CrossEntropyLoss при обучении.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

from app.config import (
    CLASSES, IDX_TO_CLASS, MODEL_CONFIG, TRAINING_CONFIG,
    POSTPROCESSING_CONFIG,
)
from app.modules.model import EmergencyAudioClassifier
from app.modules.preprocessing import (
    get_normalizer, preprocess_file, preprocess_chunk,
)
from app.modules.postprocessing import EMERGENCY_CLASSES

logger = logging.getLogger(__name__)

# Порог уверенности и отрыв top1-top2 — фильтры для понижения
# слабо-уверенных аварийных предсказаний до neutral.
#
# Калибровка значений:
#   - 5 классов ⇒ равномерный softmax даёт 0.20 на класс. Уверенное
#     предсказание сирены обычно даёт 0.5-0.9 на целевой класс.
#   - CONFIDENCE_THRESHOLD=0.30: «модель должна быть хотя бы немного
#     уверена выше уровня случайности (0.20)». Слишком высокий порог
#     (например, 0.55) демотит ВСЁ в neutral, т.к. в out-of-distribution
#     данных softmax часто размазан.
#   - MIN_TOP1_MARGIN=0.0: отключено по умолчанию (доверяем argmax).
#     Поднять до 0.05-0.10 если модель часто выдаёт два близких класса.
#
# Эти значения умышленно сделаны мягкими — лучше показать пользователю,
# что думает модель, чем спрятать всё за фильтром. Для жёсткой
# постобработки используется DecisionAggregator с per-class порогами
# из thresholds.json (после калибровки через evaluate.py).
CONFIDENCE_THRESHOLD = 0.30
MIN_TOP1_MARGIN = 0.0


# ---------------------------------------------------------------------------
# Менеджер модели (Singleton)
# ---------------------------------------------------------------------------

class ModelManager:
    """
    Загружает модель один раз при старте сервиса и хранит её в памяти.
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
        device=None,
    ) -> None:
        if self._initialized:
            logger.info("ModelManager уже инициализирован.")
            return

        if device is None or isinstance(device, str):
            if device == "mps" or (device is None and torch.backends.mps.is_available()):
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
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
        logger.info(f"Модель загружена за {time.perf_counter() - t0:.2f} с")

        norm = get_normalizer()
        if not norm._loaded:
            if not norm.load():
                logger.error(
                    "═══════════════════════════════════════════════════════\n"
                    "  КРИТИЧНО: файл norm_stats.npz НЕ найден.\n"
                    "  Модель обучалась С нормализацией мел-спектрограмм по μ/σ,\n"
                    "  поэтому без этих статистик инференс выдаёт МУСОР\n"
                    "  (вход модели в неправильном масштабе → выход недетерминированный).\n"
                    "\n"
                    "  Ожидаемое расположение: %s\n"
                    "  Решение: перезапустите обучение (python -m training.train --data_dir <путь>)\n"
                    "  — оно пересчитает статистики и сохранит их в checkpoints/stats/.\n"
                    "  ИЛИ скопируйте norm_stats.npz из существующего обучения.\n"
                    "═══════════════════════════════════════════════════════",
                    norm.STATS_FILE,
                )
            else:
                logger.info(
                    f"Статистики нормализации загружены: "
                    f"mean=[{norm.mean.min():.3f}, {norm.mean.max():.3f}], "
                    f"std=[{norm.std.min():.3f}, {norm.std.max():.3f}]"
                )

        self._initialized = True

    @property
    def is_ready(self) -> bool:
        return self._initialized

    def get_model(self) -> EmergencyAudioClassifier:
        if not self._initialized:
            raise RuntimeError("ModelManager не инициализирован. Вызовите initialize().")
        return self.model


model_manager = ModelManager()


# ---------------------------------------------------------------------------
# Результат классификации
# ---------------------------------------------------------------------------

class ClassificationResult:
    def __init__(
        self,
        probabilities: np.ndarray,   # [num_classes] float32, после softmax
        class_names: List[str] = CLASSES,
        threshold: float = CONFIDENCE_THRESHOLD,
        min_margin: float = MIN_TOP1_MARGIN,
    ):
        self.probabilities  = probabilities
        self.class_names    = class_names
        self.predicted_idx  = int(np.argmax(probabilities))
        self.confidence     = float(probabilities[self.predicted_idx])

        # Отрыв top-1 от top-2 — мера «решительности» предсказания.
        # Если модель колеблется (близкие вероятности у нескольких классов),
        # её ответу нельзя доверять, особенно с учётом известного смещения
        # обученной модели в сторону самого частого класса.
        sorted_probs = np.sort(probabilities)[::-1]
        self.margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) > 1 else 1.0

        # Сырое предсказание модели — argmax без фильтров.
        # Сохраняем для диагностики: пользователь видит, что думает
        # модель ДО постфильтра. Полезно понять, занижают ли фильтры
        # валидные срабатывания или модель действительно «не знает».
        self.raw_predicted_class = class_names[self.predicted_idx]

        top_class = class_names[self.predicted_idx]
        is_emergency = top_class in EMERGENCY_CLASSES
        confident = self.confidence >= threshold
        decisive = self.margin >= min_margin

        if is_emergency and confident and decisive:
            self.predicted_class = top_class
        else:
            # Недостаточная уверенность, малый отрыв или нейтральный класс —
            # классифицируем как нейтральный.
            self.predicted_class = next(
                (c for c in class_names if c not in EMERGENCY_CLASSES),
                "neutral",
            )

    def to_dict(self) -> Dict:
        return {
            "predicted_class": self.predicted_class,
            "raw_predicted_class": self.raw_predicted_class,
            "confidence": round(self.confidence, 4),
            "margin": round(self.margin, 4),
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
    def __init__(self, manager: ModelManager = model_manager):
        self._manager = manager

    @torch.no_grad()
    def _forward_batch(self, tensors: List[torch.Tensor]) -> np.ndarray:
        """
        Прямой проход пакета [3, 128, 32] → вероятности [N, num_classes].
        Softmax применяется здесь явно к логитам модели.
        """
        model  = self._manager.get_model()
        device = self._manager.device

        batch  = torch.stack(tensors, dim=0).to(device)  # [N, 3, 128, 32]
        logits = model(batch)                             # [N, num_classes] — логиты
        probs  = F.softmax(logits, dim=1).cpu().numpy()  # [N, num_classes]
        return probs

    # ------------------------------------------------------------------
    # Пакетный режим: весь файл
    # ------------------------------------------------------------------

    def batch_infer_file(
        self,
        source: Union[str, Path, bytes],
    ) -> ClassificationResult:
        """
        Инференс аудиофайла целиком. Мягкое голосование по сегментам.
        """
        segments = preprocess_file(source, normalize=True)
        if not segments:
            raise ValueError("Не удалось извлечь сегменты из аудиофайла.")

        probs_matrix = self._forward_batch(segments)   # [M, C]
        avg_probs    = probs_matrix.mean(axis=0)       # [C]

        logger.debug(
            f"batch_infer_file: {len(segments)} сегментов, "
            f"результат={CLASSES[avg_probs.argmax()]} ({avg_probs.max():.3f})"
        )
        return ClassificationResult(avg_probs)

    # ------------------------------------------------------------------
    # Потоковый режим: один сегмент
    # ------------------------------------------------------------------

    def infer_segment(
        self,
        chunk: np.ndarray,
        peak_override: Optional[float] = None,
    ) -> ClassificationResult:
        """
        Инференс одного чанка (потоковый режим).

        Args:
            chunk:         [segment_samples] float32, mono 16 кГц
            peak_override: пик для нормализации (см. preprocess_chunk).
                           В потоковом режиме сессия передаёт сюда
                           «бегущий пик» по последним нескольким секундам,
                           чтобы амплитудный масштаб совпадал с обучением
                           (где нормализация была по всему файлу).
        """
        mel   = preprocess_chunk(chunk, normalize=True, peak_override=peak_override)
        probs = self._forward_batch([mel])
        return ClassificationResult(probs[0])

    # ------------------------------------------------------------------
    # Пакетный инференс списка тензоров
    # ------------------------------------------------------------------

    def batch_infer_segments(
        self, tensors: List[torch.Tensor]
    ) -> List[ClassificationResult]:
        probs_matrix = self._forward_batch(tensors)
        return [ClassificationResult(probs_matrix[i]) for i in range(len(tensors))]


inference_engine = InferenceEngine(model_manager)
