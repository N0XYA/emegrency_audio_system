"""
preprocessing.py — Модуль предварительной обработки аудиоданных.

Пайплайн:
  1. Декодирование (WAV / MP3 / FLAC)
  2. Ресемплирование → 16 000 Гц, монофонизация
  3. Пиковая нормализация амплитуды
  4. Подавление стационарного шума (спектральное вычитание)
  5. Сегментация скользящим окном (1 с / шаг 0,5 с)
  6. Мел-спектрограмма 128 × 32, логарифмирование
  7. Репликация в 3 канала
  8. Стандартизация по статистикам обучающей выборки
"""

from __future__ import annotations

import io
import logging
import numpy as np
import torch
import torchaudio
import torchaudio.transforms as T
from pathlib import Path
from typing import List, Optional, Tuple, Union

from app.config import AUDIO_CONFIG, MEL_CONFIG, STATS_DIR

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Вспомогательные функции низкого уровня
# ---------------------------------------------------------------------------

def load_audio(source: Union[str, Path, bytes, io.BytesIO]) -> Tuple[torch.Tensor, int]:
    """
    Декодирует аудиофайл WAV / MP3 / FLAC.

    Args:
        source: путь к файлу, bytes или BytesIO-объект.

    Returns:
        waveform: FloatTensor [channels, samples]
        sample_rate: частота дискретизации источника
    """
    if isinstance(source, (str, Path)):
        waveform, sr = torchaudio.load(str(source))
    elif isinstance(source, bytes):
        waveform, sr = torchaudio.load(io.BytesIO(source))
    elif isinstance(source, io.BytesIO):
        waveform, sr = torchaudio.load(source)
    else:
        raise TypeError(f"Unsupported source type: {type(source)}")
    return waveform, sr


def resample_and_mono(waveform: torch.Tensor, sr: int) -> torch.Tensor:
    """
    Ресемплирование к TARGET_SR и усреднение каналов → mono [1, samples].
    """
    target_sr = AUDIO_CONFIG.sample_rate

    # Ресемплирование
    if sr != target_sr:
        resampler = T.Resample(orig_freq=sr, new_freq=target_sr)
        waveform = resampler(waveform)

    # Монофонизация
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    return waveform  # [1, N]


def peak_normalize(
    waveform: torch.Tensor,
    min_peak: float = 0.0,
    override_peak: Optional[float] = None,
) -> torch.Tensor:
    """
    Пиковая нормализация: x_norm = 0.99 * x / peak.

    Args:
        waveform:     [1, N] аудиосигнал
        min_peak:     если фактический пик меньше min_peak — сигнал не масштабируется
                      (защищает от усиления шума микрофона в 100-1000 раз в тишине).
        override_peak: если задан — используется вместо max|waveform|. Применяется
                      в потоковом режиме, где сессия поддерживает «бегущий пик»
                      по последним нескольким секундам, чтобы приблизиться
                      к нормализации по файлу из обучения.
    """
    if override_peak is not None:
        peak = float(override_peak)
    else:
        peak = float(waveform.abs().max())

    effective_floor = max(min_peak, 1e-8)
    if peak >= effective_floor:
        waveform = AUDIO_CONFIG.peak_norm_coeff * waveform / peak
    return waveform


def spectral_subtraction(waveform: torch.Tensor) -> torch.Tensor:
    """
    Подавление стационарного шума методом спектрального вычитания.

    Профиль шума оценивается по первым noise_estimation_samples отсчётам.
    P_clean(m,k) = max(P(m,k) - alpha * N(k), 0)
    Восстановление через ISTFT с фазой оригинального сигнала.
    """
    cfg_a = AUDIO_CONFIG
    cfg_m = MEL_CONFIG

    signal = waveform[0].numpy()  # [N]
    n_fft = cfg_m.n_fft
    hop = cfg_m.hop_length
    win = np.hanning(n_fft)

    # --- Оценка профиля шума по ведущему фрагменту ---
    noise_seg = signal[: cfg_a.noise_estimation_samples]
    # Дополняем до n_fft если фрагмент короткий
    if len(noise_seg) < n_fft:
        noise_seg = np.pad(noise_seg, (0, n_fft - len(noise_seg)))

    noise_frames = _stft_frames(noise_seg, n_fft, hop, win)
    noise_power = np.mean(np.abs(noise_frames) ** 2, axis=1)  # [F]

    # --- STFT всего сигнала ---
    frames = _stft_frames(signal, n_fft, hop, win)  # [F, T]
    power = np.abs(frames) ** 2
    phase = np.angle(frames)

    # --- Вычитание ---
    alpha = cfg_a.noise_suppression_alpha
    clean_power = np.maximum(power - alpha * noise_power[:, None], 0.0)

    # --- ISTFT ---
    clean_mag = np.sqrt(clean_power)
    clean_frames = clean_mag * np.exp(1j * phase)
    clean_signal = _istft(clean_frames, n_fft, hop, win, len(signal))

    clean_tensor = torch.from_numpy(clean_signal.astype(np.float32)).unsqueeze(0)
    return clean_tensor


def _stft_frames(signal: np.ndarray, n_fft: int, hop: int, win: np.ndarray) -> np.ndarray:
    """Возвращает комплексный STFT [F, T] (F = n_fft//2 + 1)."""
    num_frames = 1 + (len(signal) - n_fft) // hop
    F = n_fft // 2 + 1
    frames = np.zeros((F, max(num_frames, 1)), dtype=complex)
    for i in range(max(num_frames, 1)):
        start = i * hop
        chunk = signal[start: start + n_fft]
        if len(chunk) < n_fft:
            chunk = np.pad(chunk, (0, n_fft - len(chunk)))
        spectrum = np.fft.rfft(chunk * win, n=n_fft)
        frames[:, i] = spectrum
    return frames


def _istft(frames: np.ndarray, n_fft: int, hop: int, win: np.ndarray, length: int) -> np.ndarray:
    """Обратный STFT методом overlap-add."""
    num_frames = frames.shape[1]
    signal = np.zeros(length + n_fft)
    win_sum = np.zeros(length + n_fft)
    for i in range(num_frames):
        frame_td = np.fft.irfft(frames[:, i], n=n_fft)
        start = i * hop
        signal[start: start + n_fft] += frame_td * win
        win_sum[start: start + n_fft] += win ** 2
    # нормировка на оконную функцию
    nonzero = win_sum > 1e-8
    signal[nonzero] /= win_sum[nonzero]
    return signal[:length]


# ---------------------------------------------------------------------------
# Сегментация и мел-спектрограмма
# ---------------------------------------------------------------------------

def segment_signal(waveform: torch.Tensor) -> List[torch.Tensor]:
    """
    Разбивает сигнал [1, N] на перекрывающиеся фрагменты [1, segment_samples].
    Последний фрагмент дополняется нулями при необходимости.
    """
    seg_len = AUDIO_CONFIG.segment_samples   # 16 000
    hop = AUDIO_CONFIG.hop_samples           # 8 000
    signal = waveform[0]                     # [N]
    N = signal.shape[0]
    segments = []

    start = 0
    while start < N:
        end = start + seg_len
        chunk = signal[start:end]
        if chunk.shape[0] < seg_len:
            # дополнение нулями
            pad = torch.zeros(seg_len - chunk.shape[0])
            chunk = torch.cat([chunk, pad])
        segments.append(chunk.unsqueeze(0))  # [1, seg_len]
        start += hop

    return segments


# Кэш MelSpectrogram-трансформа (per-device): создаётся один раз и переиспользуется.
# Раньше трансформ пересоздавался на каждый вызов compute_mel_spectrogram —
# это дорого, особенно при потоковом инференсе (2 раза в секунду).
_mel_transform_cache: dict = {}


def _get_mel_transform(device: torch.device) -> T.MelSpectrogram:
    key = str(device)
    if key not in _mel_transform_cache:
        cfg = MEL_CONFIG
        _mel_transform_cache[key] = T.MelSpectrogram(
            sample_rate=AUDIO_CONFIG.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            window_fn=torch.hann_window,
            power=2.0,
        ).to(device)
    return _mel_transform_cache[key]


def compute_mel_spectrogram(segment: torch.Tensor) -> torch.Tensor:
    """
    Вычисляет логарифмическую мел-спектрограмму для фрейма [1, seg_len].

    Возвращает тензор [3, 128, 32] (реплицировано по 3 каналам).
    """
    cfg = MEL_CONFIG
    mel_transform = _get_mel_transform(segment.device)

    mel = mel_transform(segment)          # [1, n_mels, T]
    mel = torch.log(mel + cfg.eps)        # логарифмирование

    # Подгонка временного измерения до 32
    target_t = cfg.expected_time_frames   # 32
    t = mel.shape[-1]
    if t < target_t:
        mel = torch.nn.functional.pad(mel, (0, target_t - t))
    elif t > target_t:
        mel = mel[..., :target_t]

    # [1, 128, 32] → [3, 128, 32]
    mel = mel.repeat(cfg.num_channels, 1, 1)
    return mel


# ---------------------------------------------------------------------------
# Нормализация по статистикам обучающей выборки
# ---------------------------------------------------------------------------

class FeatureNormalizer:
    """
    Стандартизация тензора мел-спектрограммы по статистикам обучающей выборки.

    Статистики сохраняются/загружаются из STATS_DIR/norm_stats.npz.
    """

    STATS_FILE = STATS_DIR / "norm_stats.npz"

    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self._loaded = False

    def fit(self, tensors: List[torch.Tensor]) -> None:
        """
        Вычисляет μ и σ по списку тензоров [3, 128, 32].
        Статистики — поэлементные (форма [3, 128, 32]).
        """
        stacked = torch.stack(tensors, dim=0).numpy()  # [N, 3, 128, 32]
        self.mean = stacked.mean(axis=0)               # [3, 128, 32]
        self.std  = stacked.std(axis=0) + 1e-8
        self._loaded = True
        self._save()

    def _save(self) -> None:
        np.savez(self.STATS_FILE, mean=self.mean, std=self.std)
        logger.info(f"Norm stats saved to {self.STATS_FILE}")

    def load(self) -> bool:
        if self.STATS_FILE.exists():
            data = np.load(self.STATS_FILE)
            self.mean = data["mean"]
            self.std  = data["std"]
            self._loaded = True
            logger.info("Norm stats loaded.")
            return True
        return False

    def transform(self, tensor: torch.Tensor) -> torch.Tensor:
        """Стандартизирует тензор [3, 128, 32]."""
        if not self._loaded:
            raise RuntimeError("FeatureNormalizer не инициализирован. Вызовите fit() или load().")
        mean = torch.from_numpy(self.mean).float()
        std  = torch.from_numpy(self.std).float()
        return (tensor - mean) / std


# Глобальный экземпляр нормализатора (загружается один раз при старте)
_normalizer = FeatureNormalizer()


def get_normalizer() -> FeatureNormalizer:
    return _normalizer


# ---------------------------------------------------------------------------
# Публичный интерфейс пайплайна
# ---------------------------------------------------------------------------

def preprocess_file(
    source: Union[str, Path, bytes, io.BytesIO],
    normalize: bool = True,
) -> List[torch.Tensor]:
    """
    Полный пайплайн предобработки аудиофайла.

    Args:
        source:    путь к файлу или байтовый буфер.
        normalize: применять стандартизацию по статистикам (нужна загруженная модель).

    Returns:
        Список тензоров [3, 128, 32] — по одному на каждый сегмент.

    Примечание: spectral_subtraction отключена — самописный ISTFT нарушает
    амплитуду сигнала (диапазон уходит в [-150, +95] вместо [-1, +1]),
    что полностью ломает мел-спектрограмму. Лог-мел и без того робастен
    к стационарному шуму за счёт логарифмирования.
    """
    # 1. Загрузка
    waveform, sr = load_audio(source)

    # 2. Ресемплирование + монофонизация
    waveform = resample_and_mono(waveform, sr)

    # 3. Нормализация амплитуды
    waveform = peak_normalize(waveform)

    # 4. Спектральное вычитание — ОТКЛЮЧЕНО (ломает амплитуду)
    # waveform = spectral_subtraction(waveform)

    # 5. Сегментация
    segments = segment_signal(waveform)

    # 6–7. Мел-спектрограмма + репликация каналов
    mel_segments = [compute_mel_spectrogram(seg) for seg in segments]

    # 8. Стандартизация
    if normalize and _normalizer._loaded:
        mel_segments = [_normalizer.transform(m) for m in mel_segments]

    return mel_segments


def preprocess_chunk(
    chunk: np.ndarray,
    normalize: bool = True,
    peak_override: Optional[float] = None,
) -> torch.Tensor:
    """
    Предобработка одного чанка из потокового буфера (numpy float32, mono 16 кГц).

    Args:
        chunk:         [segment_samples] float32
        normalize:     стандартизация по сохранённым μ/σ
        peak_override: если задан — используется как пик при нормализации
                       (потоковый режим передаёт сюда «бегущий пик» сессии).
                       Если None — берётся пик самого чанка с защитным
                       нижним порогом (см. AudioConfig.streaming_min_peak),
                       чтобы тишина не раздувалась до уровня сирены.

    Returns:
        Тензор [3, 128, 32]
    """
    waveform = torch.from_numpy(chunk).float().unsqueeze(0)  # [1, N]
    waveform = peak_normalize(
        waveform,
        min_peak=AUDIO_CONFIG.streaming_min_peak,
        override_peak=peak_override,
    )
    mel = compute_mel_spectrogram(waveform)
    if normalize and _normalizer._loaded:
        mel = _normalizer.transform(mel)
    return mel
