"""
app/modules/postprocessing.py — Модуль постобработки и агрегации решений.

Компоненты:
  - SmoothingBuffer    : скользящее среднее вероятностей по последним N фреймам
  - ThresholdComparator: пороговое обнаружение с загрузкой из файла
  - HoldoffFilter      : подавление дублирующих событий
  - DecisionAggregator : объединяет всё выше в единый интерфейс
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from app.config import CLASSES, IDX_TO_CLASS, NUM_CLASSES, POSTPROCESSING_CONFIG

logger = logging.getLogger(__name__)

# Аварийные классы — те, по которым выдаются события обнаружения.
# Всё, что не входит сюда (например, «neutral»), не порождает алерт.
EMERGENCY_CLASSES = {"ambulance", "firetruck", "police", "air_raid_siren"}


# ---------------------------------------------------------------------------
# Буфер скользящего среднего
# ---------------------------------------------------------------------------

class SmoothingBuffer:
    """
    Хранит историю вероятностей для последних `window` фреймов
    и вычисляет скользящее среднее.

    y_smooth(t, i) = (1/window) * sum_{tau=0}^{window-1} y(t-tau, i)
    """

    def __init__(self, window: int = POSTPROCESSING_CONFIG.smoothing_window):
        self.window = window
        self._buffer: Deque[np.ndarray] = deque(maxlen=window)

    def update(self, probs: np.ndarray) -> np.ndarray:
        """
        Добавляет вектор вероятностей [num_classes] и возвращает сглаженный вектор.
        """
        self._buffer.append(probs.copy())
        smoothed = np.mean(np.stack(list(self._buffer), axis=0), axis=0)
        return smoothed

    def reset(self) -> None:
        self._buffer.clear()


# ---------------------------------------------------------------------------
# Загрузка и хранение порогов
# ---------------------------------------------------------------------------

class ThresholdComparator:
    """
    Сравнивает сглаженные вероятности с порогами θ_i каждого класса.

    Пороги загружаются из JSON (результат калибровки на валидации).
    При отсутствии файла используются значения по умолчанию (0.5).
    """

    def __init__(self):
        self.thresholds: Dict[str, float] = dict(
            POSTPROCESSING_CONFIG.default_thresholds
        )
        self._load_thresholds()

    def _load_thresholds(self) -> None:
        path = POSTPROCESSING_CONFIG.thresholds_path
        if not Path(path).exists():
            logger.info("Файл порогов не найден — используются значения по умолчанию.")
            return

        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)

        # Валидация: порог должен быть в [0, 1] (softmax-вероятность).
        # Если найдены значения вне этого диапазона — скорее всего это
        # логиты от старого evaluate.py (до фикса с softmax). Игнорируем
        # такие значения, чтобы не сломать detect() в постобработке.
        for cls, theta in loaded.items():
            if not isinstance(theta, (int, float)):
                logger.warning(f"Порог '{cls}': не число ({theta!r}) — пропускаю")
                continue
            if not (0.0 <= float(theta) <= 1.0):
                logger.warning(
                    f"Порог '{cls}'={theta} вне [0..1] — похоже, это логит "
                    f"из старого evaluate.py (до фикса softmax). Игнорирую, "
                    f"использую дефолт {self.thresholds.get(cls, 0.5)}. "
                    f"Перезапустите: python -m training.evaluate --data_dir <путь>"
                )
                continue
            self.thresholds[cls] = float(theta)

        logger.info(f"Пороги загружены из {path}: {self.thresholds}")

    def detect(self, smoothed_probs: np.ndarray) -> Optional[Tuple[str, float]]:
        """
        Возвращает (class_name, probability) если сглаженная вероятность
        хотя бы одного аварийного класса превышает порог.

        Нейтральный класс (фоновый шум) не генерирует событие обнаружения.
        Если несколько классов превышают порог — возвращается наиболее вероятный.

        Returns:
            (class_name, confidence) или None
        """
        best_class: Optional[str] = None
        best_prob: float = -1.0

        for i, class_name in enumerate(CLASSES):
            # Пропускаем все «не-аварийные» классы (neutral / background_noise).
            # Раньше тут было жёстко прописано "background_noise", а реальный
            # класс называется "neutral" — из-за этого нейтральные предсказания
            # могли проходить и выдаваться как события обнаружения.
            if class_name not in EMERGENCY_CLASSES:
                continue
            prob = float(smoothed_probs[i])
            theta = self.thresholds.get(class_name, 0.5)
            if prob >= theta and prob > best_prob:
                best_class = class_name
                best_prob = prob

        if best_class is not None:
            return best_class, best_prob
        return None

    def update_threshold(self, class_name: str, theta: float) -> None:
        """Обновляет порог для конкретного класса в runtime."""
        self.thresholds[class_name] = theta
        logger.info(f"Порог обновлён: {class_name} → {theta:.4f}")


# ---------------------------------------------------------------------------
# Фильтр подавления дублирующих событий
# ---------------------------------------------------------------------------

class HoldoffFilter:
    """
    Предотвращает многократные уведомления об одном и том же аварийном событии
    в течение holdoff_seconds секунд.

    Для каждого класса хранится время последнего срабатывания.
    """

    def __init__(self, holdoff_seconds: float = POSTPROCESSING_CONFIG.holdoff_seconds):
        self.holdoff_seconds = holdoff_seconds
        self._last_event: Dict[str, float] = {}   # class_name → timestamp

    def is_allowed(self, class_name: str) -> bool:
        """
        Возвращает True, если событие разрешено (holdoff истёк или первое событие).
        """
        now = time.monotonic()
        last = self._last_event.get(class_name, 0.0)
        return (now - last) >= self.holdoff_seconds

    def register(self, class_name: str) -> None:
        """Фиксирует время последнего события."""
        self._last_event[class_name] = time.monotonic()

    def reset(self, class_name: Optional[str] = None) -> None:
        if class_name is not None:
            self._last_event.pop(class_name, None)
        else:
            self._last_event.clear()


# ---------------------------------------------------------------------------
# Результат постобработки
# ---------------------------------------------------------------------------

class DetectionEvent:
    def __init__(
        self,
        class_name: str,
        confidence: float,
        smoothed_probs: np.ndarray,
        frame_idx: int,
        timestamp: float,
    ):
        self.class_name = class_name
        self.confidence = confidence
        self.smoothed_probs = smoothed_probs
        self.frame_idx = frame_idx
        self.timestamp = timestamp

    def to_dict(self) -> Dict:
        return {
            "event": "detection",
            "class": self.class_name,
            "confidence": round(self.confidence, 4),
            "frame_idx": self.frame_idx,
            "timestamp": round(self.timestamp, 3),
            "probabilities": {
                cls: round(float(self.smoothed_probs[i]), 4)
                for i, cls in enumerate(CLASSES)
            },
        }


# ---------------------------------------------------------------------------
# Главный агрегатор (потоковый режим)
# ---------------------------------------------------------------------------

class DecisionAggregator:
    """
    Объединяет SmoothingBuffer, ThresholdComparator и HoldoffFilter
    для потокового режима.

    Использование:
        aggregator = DecisionAggregator()
        for probs in stream:
            event = aggregator.process(probs)
            if event:
                send_alert(event)
    """

    def __init__(self, session_id: str = ""):
        self.session_id = session_id
        self.smoother = SmoothingBuffer()
        self.comparator = ThresholdComparator()
        self.holdoff = HoldoffFilter()
        self._frame_idx = 0

    def process(self, probs: np.ndarray) -> Optional[DetectionEvent]:
        """
        Обрабатывает один вектор вероятностей [num_classes].

        Returns:
            DetectionEvent при обнаружении, иначе None.
        """
        smoothed = self.smoother.update(probs)
        detection = self.comparator.detect(smoothed)
        self._frame_idx += 1

        if detection is None:
            return None

        class_name, confidence = detection

        if not self.holdoff.is_allowed(class_name):
            logger.debug(
                f"[{self.session_id}] Событие {class_name} подавлено holdoff-фильтром."
            )
            return None

        self.holdoff.register(class_name)

        event = DetectionEvent(
            class_name=class_name,
            confidence=confidence,
            smoothed_probs=smoothed,
            frame_idx=self._frame_idx,
            timestamp=time.time(),
        )
        logger.info(
            f"[{self.session_id}] ОБНАРУЖЕНО: {class_name} "
            f"(confidence={confidence:.4f}, frame={self._frame_idx})"
        )
        return event

    def reset(self) -> None:
        """Сбрасывает состояние агрегатора (при переподключении клиента)."""
        self.smoother.reset()
        self.holdoff.reset()
        self._frame_idx = 0


# ---------------------------------------------------------------------------
# Агрегация для пакетного режима (мягкое голосование)
# ---------------------------------------------------------------------------

def aggregate_batch(
    probs_list: List[np.ndarray],
) -> Dict:
    """
    Усредняет вероятности по всем фреймам файла и возвращает итоговое решение.

    Используется при пакетной обработке файлов (REST).

    Args:
        probs_list: список np.ndarray [num_classes], по одному на фрейм.

    Returns:
        dict с predicted_class, confidence, probabilities.
    """
    if not probs_list:
        raise ValueError("Список вероятностей пуст.")

    avg_probs = np.mean(np.stack(probs_list, axis=0), axis=0)   # [C]
    predicted_idx = int(avg_probs.argmax())
    predicted_class = CLASSES[predicted_idx]
    confidence = float(avg_probs[predicted_idx])

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
        "probabilities": {
            cls: round(float(avg_probs[i]), 4)
            for i, cls in enumerate(CLASSES)
        },
        "num_frames": len(probs_list),
    }
