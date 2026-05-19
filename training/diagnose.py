"""
training/diagnose.py — Пошаговая диагностика инференса на одном файле.

Помогает понять, ПОЧЕМУ модель неверно классифицирует файл, на котором
она должна работать. Скрипт прогоняет файл через весь пайплайн и пишет
числовые характеристики каждого этапа.

Запуск:
    python -m training.diagnose --file /path/to/audio.wav \
                                --model_path checkpoints/v2/best_model.pt
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import (
    CLASSES, AUDIO_CONFIG, MEL_CONFIG, TRAINING_CONFIG,
    POSTPROCESSING_CONFIG,
)
from app.modules.model import EmergencyAudioClassifier
from app.modules.preprocessing import (
    load_audio, resample_and_mono, peak_normalize,
    segment_signal, compute_mel_spectrogram, get_normalizer,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_diagnosis(file_path: Path, model_path: Path) -> None:
    print("=" * 70)
    print(f"  ДИАГНОСТИКА: {file_path.name}")
    print("=" * 70)

    # ===== Шаг 1: устройство =====
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"\n[1] Устройство: {device}")

    # ===== Шаг 2: загрузка аудио =====
    print("\n[2] Загрузка аудио...")
    waveform, sr = load_audio(file_path)
    print(f"    sample_rate={sr} Hz, shape={tuple(waveform.shape)}, "
          f"duration={waveform.shape[-1] / sr:.2f} с")
    print(f"    peak={waveform.abs().max().item():.4f}, "
          f"rms={(waveform ** 2).mean().sqrt().item():.4f}")

    # ===== Шаг 3: ресемплинг и моно =====
    waveform = resample_and_mono(waveform, sr)
    print(f"\n[3] Ресемплинг → 16 кГц моно: shape={tuple(waveform.shape)}, "
          f"длительность {waveform.shape[-1] / AUDIO_CONFIG.sample_rate:.2f} с")

    # ===== Шаг 4: пиковая нормализация =====
    waveform_normed = peak_normalize(waveform)
    print(f"\n[4] Пиковая нормализация:")
    print(f"    до:    peak={waveform.abs().max().item():.4f}")
    print(f"    после: peak={waveform_normed.abs().max().item():.4f} "
          f"(должно быть ~0.99)")

    # ===== Шаг 5: сегментация =====
    segments = segment_signal(waveform_normed)
    print(f"\n[5] Сегментация на 1-секундные окна с шагом 0.5 с: "
          f"{len(segments)} сегментов")

    # ===== Шаг 6: статистики нормализации =====
    print("\n[6] Статистики нормализации мел-спектрограмм:")
    normalizer = get_normalizer()
    if not normalizer._loaded:
        loaded = normalizer.load()
        if not loaded:
            print("    ⛔ КРИТИЧНО: norm_stats.npz НЕ НАЙДЕН.")
            print(f"    Ожидаемый путь: {normalizer.STATS_FILE}")
            print(f"    Модель обучалась с нормализацией — без статистик")
            print(f"    инференс даёт мусор. Запустите обучение заново.")
            return
    print(f"    ✓ Загружено: mean=[{normalizer.mean.min():.3f}, "
          f"{normalizer.mean.max():.3f}], std=[{normalizer.std.min():.3f}, "
          f"{normalizer.std.max():.3f}]")

    # ===== Шаг 7: мел-спектрограмма =====
    mels = []
    for seg in segments:
        mel = compute_mel_spectrogram(seg)
        mel = normalizer.transform(mel)
        mels.append(mel)
    mel_stack = torch.stack(mels, dim=0)
    print(f"\n[7] Мел-спектрограммы: shape={tuple(mel_stack.shape)} "
          f"(ожидается [N, 3, 128, 32])")
    print(f"    диапазон значений: min={mel_stack.min().item():.3f}, "
          f"max={mel_stack.max().item():.3f}, mean={mel_stack.mean().item():.3f}")
    print(f"    (должно быть примерно 0-центрированно после нормализации)")

    # ===== Шаг 8: загрузка модели =====
    print(f"\n[8] Загрузка модели: {model_path}")
    if not model_path.exists():
        print(f"    ⛔ Файл модели не найден.")
        return
    model = EmergencyAudioClassifier.load(model_path, device=device).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    ✓ Загружено: {n_params:,} параметров, в eval-режиме")

    # ===== Шаг 9: forward =====
    print(f"\n[9] Forward pass:")
    with torch.no_grad():
        batch = mel_stack.to(device)
        logits = model(batch)
        probs  = F.softmax(logits, dim=1).cpu().numpy()

    # Покадровые предсказания
    print(f"\n    Покадровые softmax-вероятности (по сегментам):")
    print(f"    {'#':>3} | " + " | ".join(f"{c:>15}" for c in CLASSES))
    print(f"    {'-'*3}-+-" + "-+-".join(["-" * 15] * len(CLASSES)))
    for i, p in enumerate(probs):
        row = " | ".join(f"{v:>15.4f}" for v in p)
        argmax = int(np.argmax(p))
        marker = "  ←" if i == 0 or argmax != int(np.argmax(probs[i - 1])) else ""
        print(f"    {i:>3} | {row}  → {CLASSES[argmax]}{marker}")

    # ===== Шаг 10: агрегация =====
    print(f"\n[10] Усреднение по сегментам (как в batch_infer_file):")
    avg = probs.mean(axis=0)
    sorted_idx = np.argsort(avg)[::-1]
    for rank, idx in enumerate(sorted_idx, 1):
        bar = "█" * int(avg[idx] * 40)
        print(f"     {rank}. {CLASSES[idx]:<15} {avg[idx]:.4f}  {bar}")

    # ===== Шаг 11: вердикт =====
    top1 = int(np.argmax(avg))
    top2 = int(sorted_idx[1])
    margin = avg[top1] - avg[top2]
    print(f"\n[11] Финальный вердикт:")
    print(f"     top1: {CLASSES[top1]} = {avg[top1]:.4f}")
    print(f"     top2: {CLASSES[top2]} = {avg[top2]:.4f}")
    print(f"     margin (top1-top2): {margin:.4f}")
    print(f"\n     Предсказание модели: {CLASSES[top1]}")
    if CLASSES[top1] in {"ambulance", "firetruck", "police", "air_raid_siren"}:
        print(f"     ✓ Аварийный класс")
    else:
        print(f"     ⚠ Нейтральный класс — модель не услышала сирену")

    # ===== Подсказки =====
    print("\n" + "=" * 70)
    print("  ИНТЕРПРЕТАЦИЯ:")
    print("=" * 70)
    if avg[top1] < 0.4:
        print("  - Модель не уверена ни в одном классе (top1 < 0.4).")
        print("    Это значит модель не научилась выделять признаки или")
        print("    обработка входа отличается от обучения. Проверьте п. 4, 6, 7.")
    if margin < 0.05:
        print("  - Очень малый отрыв между классами — модель «колеблется».")
        print("    Признак сильного смещения или плохого обучения.")
    if mel_stack.std().item() < 0.5 or mel_stack.std().item() > 3.0:
        print(f"  - Подозрительный std мел-спектрограмм ({mel_stack.std().item():.3f}).")
        print("    После нормализации ожидается std ~ 1.0. Возможно, статистики")
        print("    norm_stats.npz несовместимы с этой моделью.")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Диагностика инференса")
    parser.add_argument("--file", type=Path, required=True,
                        help="Путь к аудиофайлу для диагностики")
    parser.add_argument("--model_path", type=Path,
                        default=TRAINING_CONFIG.best_model_path)
    args = parser.parse_args()
    run_diagnosis(args.file, args.model_path)
