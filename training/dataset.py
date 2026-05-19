"""
training/dataset.py — Датасет для обучения классификатора аварийных сигналов.

Ожидаемая структура директории с данными (имена должны точно
совпадать с app.config.CLASSES):

    data/
        ambulance/        — звуки сирены скорой помощи
        firetruck/        — звуки сирены пожарной машины
        police/           — звуки полицейской сирены
        air_raid_siren/   — звуки сирены тревоги
        neutral/          — «всё, что не сирена» (см. ниже)

В neutral/ должны лежать РАЗНООБРАЗНЫЕ не-сиренные звуки, а не только
один тип (например, только трафик). Иначе модель научится отличать
«трафик vs сирены» и развалится на любом другом фоне. Рекомендованный
состав neutral/:
  - городской трафик (машины, мотоциклы, гудки автомобилей)
  - разговоры/толпа
  - музыка/радио
  - бытовой шум (вентиляция, кондиционеры, кухня)
  - природа (ветер, дождь, птицы)
  - тишина / комнатный фон микрофона
  - другие громкие но не-сиренные звуки (стуки, лай, удары, гонг и т.п.)

Количество файлов в neutral/ должно быть сопоставимо с суммой всех
аварийных классов (например, 4×N сирен ⇒ ~4N нейтральных).

Аугментации (применяются только для train-сплита):
  - Гауссовский шум (SNR 5–30 дБ)
  - Временной сдвиг
  - Растяжение по времени (librosa)
  - Сдвиг высоты тона (librosa)
  - SpecAugment: маскирование полос по частоте и времени
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

try:
    import librosa
    _LIBROSA_AVAILABLE = True
except ImportError:
    _LIBROSA_AVAILABLE = False
    logging.warning("librosa не установлена — time_stretch и pitch_shift недоступны.")

from app.config import (
    AUDIO_CONFIG, MEL_CONFIG, AUGMENTATION_CONFIG,
    TRAINING_CONFIG, CLASS_TO_IDX, CLASSES,
)
from app.modules.preprocessing import (
    load_audio, resample_and_mono, peak_normalize,
    spectral_subtraction, segment_signal, compute_mel_spectrogram,
    get_normalizer,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Аугментации временного сигнала
# ---------------------------------------------------------------------------

def add_gaussian_noise(signal: np.ndarray, snr_db: float) -> np.ndarray:
    """Добавляет гауссовский шум с заданным SNR."""
    power_x = np.mean(signal ** 2) + 1e-9
    sigma_n = np.sqrt(power_x / (10 ** (snr_db / 10)))
    noise = sigma_n * np.random.randn(len(signal))
    return signal + noise


def time_shift(signal: np.ndarray, max_shift: float) -> np.ndarray:
    """Циклический временной сдвиг (max_shift — доля от длины сигнала)."""
    shift = int(random.uniform(-max_shift, max_shift) * len(signal))
    return np.roll(signal, shift)


def time_stretch(signal: np.ndarray, rate: float) -> np.ndarray:
    """Растяжение по времени через librosa."""
    if not _LIBROSA_AVAILABLE:
        return signal
    stretched = librosa.effects.time_stretch(y=signal, rate=rate)
    # обрезаем/дополняем до исходной длины
    if len(stretched) > len(signal):
        return stretched[: len(signal)]
    return np.pad(stretched, (0, len(signal) - len(stretched)))


def pitch_shift(signal: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    """Сдвиг высоты тона на n_steps полутонов через librosa."""
    if not _LIBROSA_AVAILABLE:
        return signal
    return librosa.effects.pitch_shift(y=signal, sr=sr, n_steps=n_steps)


# ---------------------------------------------------------------------------
# SpecAugment
# ---------------------------------------------------------------------------

def spec_augment(mel: torch.Tensor) -> torch.Tensor:
    """
    Маскирует случайные полосы на мел-спектрограмме [C, n_mels, T].

    Применяет num_freq_masks по частотной оси и num_time_masks по временной.
    """
    cfg = AUGMENTATION_CONFIG
    mel = mel.clone()
    _, n_mels, T = mel.shape

    # Маскирование по частоте
    for _ in range(cfg.num_freq_masks):
        f = random.randint(0, cfg.freq_mask_max_bins)
        f0 = random.randint(0, max(n_mels - f, 0))
        mel[:, f0: f0 + f, :] = 0.0

    # Маскирование по времени
    for _ in range(cfg.num_time_masks):
        t = random.randint(0, cfg.time_mask_max_frames)
        t0 = random.randint(0, max(T - t, 0))
        mel[:, :, t0: t0 + t] = 0.0

    return mel


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class EmergencyAudioDataset(Dataset):
    """
    Датасет аварийных аудиосигналов.

    Каждый элемент — один сегмент длиной 1 с.
    Из одного аудиофайла может получиться несколько сегментов
    (скользящее окно шагом 0,5 с).
    """

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",          # "train" | "val" | "test"
        val_split: float = TRAINING_CONFIG.val_split,
        test_split: float = TRAINING_CONFIG.test_split,
        seed: int = TRAINING_CONFIG.seed,
        augment: bool = True,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.augment = augment and (split == "train")
        self.aug_cfg = AUGMENTATION_CONFIG

        # Собираем список файлов
        all_files: List[Tuple[Path, int]] = []
        for class_name in CLASSES:
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                logger.warning(f"Директория не найдена: {class_dir}")
                continue
            label = CLASS_TO_IDX[class_name]
            for ext in ("*.wav", "*.mp3", "*.flac", "*.WAV", "*.MP3", "*.FLAC"):
                for fp in class_dir.glob(ext):
                    all_files.append((fp, label))

        if not all_files:
            raise FileNotFoundError(f"Аудиофайлы не найдены в {self.data_dir}")

        # Детерминированное разбиение
        rng = random.Random(seed)
        rng.shuffle(all_files)
        n = len(all_files)
        n_test = max(1, int(n * test_split))
        n_val = max(1, int(n * val_split))

        if split == "test":
            file_subset = all_files[:n_test]
        elif split == "val":
            file_subset = all_files[n_test: n_test + n_val]
        else:
            file_subset = all_files[n_test + n_val:]

        # Разворачиваем файлы в сегменты
        self.samples: List[Tuple[Path, int, int]] = []  # (path, label, seg_idx)
        self._file_cache: dict = {}

        for fp, label in file_subset:
            try:
                waveform, sr = load_audio(fp)
                waveform = resample_and_mono(waveform, sr)
                waveform = peak_normalize(waveform)
                # spectral_subtraction отключена — ломает амплитуду сигнала,
                # пайплайн инференса её тоже не применяет.
                # waveform = spectral_subtraction(waveform)
                segs = segment_signal(waveform)
                for i in range(len(segs)):
                    self.samples.append((fp, label, i))
                # Кэшируем обработанный сигнал
                self._file_cache[fp] = (waveform, len(segs))
            except Exception as e:
                logger.warning(f"Ошибка обработки {fp}: {e}")

        logger.info(f"Dataset [{split}]: {len(self.samples)} сегментов из {len(file_subset)} файлов")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        fp, label, seg_idx = self.samples[idx]

        waveform, _ = self._file_cache[fp]
        segs = segment_signal(waveform)
        segment = segs[seg_idx]   # [1, 16000]

        # --- Аугментация временного сигнала ---
        if self.augment:
            sig = segment[0].numpy().astype(np.float64)
            sr = AUDIO_CONFIG.sample_rate
            cfg = self.aug_cfg

            if random.random() < cfg.apply_prob:
                snr = random.uniform(cfg.snr_min_db, cfg.snr_max_db)
                sig = add_gaussian_noise(sig, snr)

            if random.random() < cfg.apply_prob:
                sig = time_shift(sig, cfg.time_shift_max)

            if random.random() < cfg.apply_prob:
                rate = random.uniform(cfg.time_stretch_min, cfg.time_stretch_max)
                sig = time_stretch(sig.astype(np.float32), rate)

            if random.random() < cfg.apply_prob:
                steps = random.uniform(-cfg.pitch_shift_max_semitones, cfg.pitch_shift_max_semitones)
                sig = pitch_shift(sig.astype(np.float32), sr, steps)

            segment = torch.from_numpy(sig.astype(np.float32)).unsqueeze(0)

        # --- Мел-спектрограмма ---
        mel = compute_mel_spectrogram(segment)   # [3, 128, 32]

        # --- SpecAugment (только train) ---
        if self.augment and random.random() < self.aug_cfg.apply_prob:
            mel = spec_augment(mel)

        # --- Нормализация по статистикам ---
        norm = get_normalizer()
        if norm._loaded:
            mel = norm.transform(mel)

        return mel, label

    def get_class_weights(self) -> torch.Tensor:
        """
        Возвращает веса классов обратно пропорционально их частоте.
        Используется во взвешенной функции потерь.
        """
        counts = torch.zeros(len(CLASSES))
        for _, label, _ in self.samples:
            counts[label] += 1
        counts = counts.clamp(min=1)
        weights = 1.0 / counts
        weights = weights / weights.sum()
        return weights


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

def build_dataloaders(
    data_dir: Path,
    seed: int = TRAINING_CONFIG.seed,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Строит train / val / test DataLoader-ы.

    Для train используется WeightedRandomSampler для балансировки классов.
    """
    train_ds = EmergencyAudioDataset(data_dir, split="train", seed=seed, augment=True)
    val_ds   = EmergencyAudioDataset(data_dir, split="val",   seed=seed, augment=False)
    test_ds  = EmergencyAudioDataset(data_dir, split="test",  seed=seed, augment=False)

    # WeightedRandomSampler для балансировки классов в train
    sample_weights = torch.zeros(len(train_ds))
    class_weights = train_ds.get_class_weights()
    for i, (_, label, _) in enumerate(train_ds.samples):
        sample_weights[i] = class_weights[label]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_ds),
        replacement=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=TRAINING_CONFIG.batch_size_stage1,
        sampler=sampler,
        num_workers=TRAINING_CONFIG.num_workers,
        pin_memory=TRAINING_CONFIG.pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=TRAINING_CONFIG.batch_size_stage1,
        shuffle=False,
        num_workers=TRAINING_CONFIG.num_workers,
        pin_memory=TRAINING_CONFIG.pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=TRAINING_CONFIG.batch_size_stage1,
        shuffle=False,
        num_workers=TRAINING_CONFIG.num_workers,
        pin_memory=TRAINING_CONFIG.pin_memory,
    )

    return train_loader, val_loader, test_loader
