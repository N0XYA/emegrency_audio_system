"""
config.py — Центральная конфигурация системы распознавания аварийных аудиосигналов.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict


# ---------------------------------------------------------------------------
# Пути проекта
# ---------------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
STATS_DIR = ROOT_DIR / "checkpoints" / "stats"
LOGS_DIR = ROOT_DIR / "logs"

for _d in (CHECKPOINTS_DIR, STATS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Классы
# ---------------------------------------------------------------------------

CLASSES: List[str] = [
    "ambulance",
    "firetruck",
    "police",
    "air_raid_siren",
    "neutral",
]

NUM_CLASSES: int = len(CLASSES)
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {i: c for c, i in CLASS_TO_IDX.items()}


# ---------------------------------------------------------------------------
# Параметры аудио
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 16_000
    segment_length: float = 1.0
    hop_length_seg: float = 0.5
    peak_norm_coeff: float = 0.99
    noise_estimation_samples: int = 8_000
    noise_suppression_alpha: float = 1.0
    # Нижний порог пика для нормализации: чанки тише этого
    # не усиливаются (иначе шум микрофона раздувается в 100-1000×
    # и модель видит «громкий шум» вместо тишины).
    streaming_min_peak: float = 0.02
    # Коэффициент затухания «бегущего пика» по сессии (потоковый режим).
    # Один чанк = hop_length_seg секунд. decay=0.92 ⇒ пик падает вдвое
    # примерно за 8 чанков ≈ 4 секунды.
    streaming_peak_decay: float = 0.92

    @property
    def segment_samples(self) -> int:
        return int(self.sample_rate * self.segment_length)

    @property
    def hop_samples(self) -> int:
        return int(self.sample_rate * self.hop_length_seg)


@dataclass(frozen=True)
class MelConfig:
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    f_min: float = 20.0
    f_max: float = 8_000.0
    eps: float = 1e-9
    expected_time_frames: int = 32
    expected_mel_bins: int = 128
    num_channels: int = 3


AUDIO_CONFIG = AudioConfig()
MEL_CONFIG = MelConfig()


# ---------------------------------------------------------------------------
# Аугментация
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AugmentationConfig:
    snr_min_db: float = 5.0
    snr_max_db: float = 30.0
    time_shift_max: float = 0.2
    time_stretch_min: float = 0.8
    time_stretch_max: float = 1.2
    pitch_shift_max_semitones: int = 2
    freq_mask_max_bins: int = 20
    time_mask_max_frames: int = 8
    num_freq_masks: int = 2
    num_time_masks: int = 2
    apply_prob: float = 0.5


AUGMENTATION_CONFIG = AugmentationConfig()


# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelConfig:
    backbone: str = "efficientnet_b0"
    pretrained: bool = True
    fc_hidden_dim: int = 512
    dropout_rate: float = 0.3
    num_classes: int = NUM_CLASSES
    input_height: int = 128
    input_width: int = 32
    input_channels: int = 3


MODEL_CONFIG = ModelConfig()


# ---------------------------------------------------------------------------
# Обучение
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    num_workers: int = 4
    pin_memory: bool = True
    batch_size_stage1: int = 32
    batch_size_stage2: int = 16
    stage1_epochs: int = 10
    stage1_lr: float = 1e-3
    stage2_epochs: int = 20
    stage2_lr: float = 1e-4
    weight_decay: float = 1e-4
    eta_min: float = 1e-6
    val_split: float = 0.15
    test_split: float = 0.15
    patience: int = 7
    best_model_path: Path = CHECKPOINTS_DIR / "v2/best_model.pt"
    final_model_path: Path = CHECKPOINTS_DIR / "v2/final_model.pt"


TRAINING_CONFIG = TrainingConfig()


# ---------------------------------------------------------------------------
# Постобработка
# ---------------------------------------------------------------------------

@dataclass
class PostprocessingConfig:
    smoothing_window: int = 3
    # Ключи должны точно совпадать с CLASSES (без суффикса _siren).
    # Класс «neutral» здесь нужен только для полноты — постобработка его
    # игнорирует и никогда не выдаёт как событие.
    # Дефолты намеренно мягкие (0.4). Жёсткие пороги в практике задаются
    # калибровкой по ROC-кривым через evaluate.py — она сохранит
    # per-class значения в checkpoints/thresholds.json. Только что
    # исправлен баг: до фикса evaluate.py сохранял пороги в ЛОГИТ-шкале
    # (например, θ=5.2) — такие значения теперь отбраковываются
    # ThresholdComparator'ом как невалидные.
    default_thresholds: Dict[str, float] = field(default_factory=lambda: {
        "ambulance":      0.4,
        "firetruck":      0.4,
        "police":         0.4,
        "air_raid_siren": 0.4,
        "neutral":        0.5,
    })
    holdoff_seconds: float = 5.0
    thresholds_path: Path = CHECKPOINTS_DIR / "thresholds.json"


POSTPROCESSING_CONFIG = PostprocessingConfig()


# ---------------------------------------------------------------------------
# Сервер
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    max_file_size_mb: int = 50
    allowed_extensions: tuple = ("wav", "mp3", "flac")
    ws_chunk_duration: float = 0.5
    ws_chunk_samples: int = 8_000
    queue_max_latency_ms: int = 500


SERVER_CONFIG = ServerConfig()


# ---------------------------------------------------------------------------
# Хранилище
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StorageConfig:
    postgres_url: str = "postgresql+asyncpg://user:password@localhost:5432/emergency_audio"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    cache_ttl_seconds: int = 3600
    session_ttl_seconds: int = 86_400


STORAGE_CONFIG = StorageConfig()


# ---------------------------------------------------------------------------
# Мониторинг
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MonitoringConfig:
    prometheus_port: int = 8001
    metrics_prefix: str = "emergency_audio"


MONITORING_CONFIG = MonitoringConfig()
