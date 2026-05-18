"""
training/train.py — Двухэтапное обучение классификатора аварийных аудиосигналов.

Этап 1: backbone заморожен, обучается только голова (lr=1e-3, 10 эпох).
Этап 2: весь backbone разморожен, fine-tuning (lr=1e-4, 20 эпох, cosine schedule).

Запуск:
    python -m training.train --data_dir /path/to/data
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

# Добавляем корень проекта в путь
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import TRAINING_CONFIG, CLASSES, NUM_CLASSES
from app.modules.model import build_model, EmergencyAudioClassifier
from app.modules.preprocessing import get_normalizer
from training.dataset import EmergencyAudioDataset, build_dataloaders

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# ---------------------------------------------------------------------------
# Воспроизводимость
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Взвешенная функция потерь
# ---------------------------------------------------------------------------

def build_criterion(class_weights: torch.Tensor, device: torch.device) -> nn.CrossEntropyLoss:
    """
    CrossEntropyLoss с весами классов.
    Внимание: CrossEntropyLoss ожидает logits, поэтому при обучении
    мы НЕ применяем Softmax — он встроен в loss.
    Для инференса Softmax всё равно остаётся в голове модели.
    """
    return nn.CrossEntropyLoss(weight=class_weights.to(device))


# ---------------------------------------------------------------------------
# Один проход по эпохе
# ---------------------------------------------------------------------------

def run_epoch(
    model: EmergencyAudioClassifier,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    train: bool = True,
) -> tuple[float, float]:
    """
    Возвращает (loss, accuracy) за эпоху.
    Если optimizer=None — режим валидации.
    """
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(train):
        for batch_mel, batch_labels in loader:
            # batch_mel    = batch_mel.to(device, non_blocking=True)
            batch_mel = batch_mel.to(next(model.parameters()).device)
            batch_labels = batch_labels.to(device, non_blocking=True)

            # Forward
            # При обучении подаём логиты в loss (обходим Softmax в голове)
            # Для этого временно заменяем последний слой — нет, проще:
            # используем log_softmax + NLLLoss или просто принимаем
            # что CrossEntropyLoss принимает и вероятности тоже.
            # Но правильнее — убрать Softmax из forward при обучении.
            # Здесь используем прямой forward (с Softmax) + NLLLoss.
            probs = model(batch_mel)                    # [B, C] — вероятности
            log_probs = torch.log(probs + 1e-9)
            loss = nn.functional.nll_loss(
                log_probs, batch_labels,
                weight=criterion.weight,
            )

            if train and optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * batch_labels.size(0)
            preds = probs.argmax(dim=1)
            correct += (preds == batch_labels).sum().item()
            total += batch_labels.size(0)

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


# ---------------------------------------------------------------------------
# Ранняя остановка
# ---------------------------------------------------------------------------

class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False  # продолжаем
        self.counter += 1
        return self.counter >= self.patience


# ---------------------------------------------------------------------------
# Вычисление статистик нормализации
# ---------------------------------------------------------------------------

def compute_and_save_norm_stats(train_loader: DataLoader) -> None:
    """
    Вычисляет μ и σ по обучающей выборке (без аугментации, до нормализации).
    Сохраняет в STATS_DIR/norm_stats.npz.
    """
    normalizer = get_normalizer()
    if normalizer._loaded:
        logger.info("Статистики нормализации уже загружены, пропускаем вычисление.")
        return

    logger.info("Вычисление статистик нормализации...")
    tensors = []
    for batch_mel, _ in train_loader:
        for mel in batch_mel:
            tensors.append(mel)
        if len(tensors) >= 1000:   # достаточно 1000 образцов
            break
    normalizer.fit(tensors)
    logger.info("Статистики нормализации сохранены.")


# ---------------------------------------------------------------------------
# Основная функция обучения
# ---------------------------------------------------------------------------

def train(data_dir: Path) -> None:
    cfg = TRAINING_CONFIG
    set_seed(cfg.seed)

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Устройство: {device}")

    # --- Данные ---
    train_loader, val_loader, _ = build_dataloaders(data_dir, seed=cfg.seed)

    # --- Статистики нормализации (вычислить до обучения) ---
    # Временно отключаем нормализацию в датасете для сбора статистик
    compute_and_save_norm_stats(train_loader)

    # --- Модель ---
    model = build_model(pretrained=True, device=device)

    # Веса классов из обучающего датасета
    class_weights = train_loader.dataset.get_class_weights()
    criterion = build_criterion(class_weights, device)

    # ===================================================================
    # Этап 1: backbone заморожен, обучаем только голову
    # ===================================================================
    logger.info("=" * 60)
    logger.info("ЭТАП 1: обучение классификационной головы (backbone заморожен)")
    logger.info("=" * 60)

    model.freeze_backbone()
    optimizer1 = AdamW(
        model.get_trainable_params(),
        lr=cfg.stage1_lr,
        weight_decay=cfg.weight_decay,
    )

    early_stop = EarlyStopping(patience=cfg.patience)
    best_val_loss = float("inf")

    for epoch in range(1, cfg.stage1_epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer1, device, train=True)
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, None,       device, train=False)

        logger.info(
            f"[Stage1] Epoch {epoch:02d}/{cfg.stage1_epochs} | "
            f"Train loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"Val loss={val_loss:.4f} acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save(cfg.best_model_path)
            logger.info(f"  → Лучшая модель сохранена (val_loss={val_loss:.4f})")

        if early_stop(val_loss):
            logger.info(f"  → Ранняя остановка на эпохе {epoch}")
            break

    # ===================================================================
    # Этап 2: fine-tuning всей сети
    # ===================================================================
    logger.info("=" * 60)
    logger.info("ЭТАП 2: fine-tuning всей сети (backbone разморожен)")
    logger.info("=" * 60)

    model.unfreeze_backbone()
    optimizer2 = AdamW(
        model.parameters(),
        lr=cfg.stage2_lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = CosineAnnealingLR(
        optimizer2,
        T_max=cfg.stage2_epochs,
        eta_min=cfg.eta_min,
    )

    # Обновляем batch_size для этапа 2 (уменьшаем из-за большего числа параметров)
    train_loader2, val_loader2, _ = build_dataloaders(data_dir, seed=cfg.seed)
    train_loader2.dataset.augment = True

    early_stop2 = EarlyStopping(patience=cfg.patience)

    for epoch in range(1, cfg.stage2_epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader2, criterion, optimizer2, device, train=True)
        val_loss,   val_acc   = run_epoch(model, val_loader2,   criterion, None,        device, train=False)
        scheduler.step()

        lr_now = scheduler.get_last_lr()[0]
        logger.info(
            f"[Stage2] Epoch {epoch:02d}/{cfg.stage2_epochs} | "
            f"Train loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"Val loss={val_loss:.4f} acc={val_acc:.4f} | "
            f"LR={lr_now:.2e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save(cfg.best_model_path)
            logger.info(f"  → Лучшая модель сохранена (val_loss={val_loss:.4f})")

        if early_stop2(val_loss):
            logger.info(f"  → Ранняя остановка на эпохе {epoch}")
            break

    # Сохраняем финальную модель
    model.save(cfg.final_model_path)
    logger.info(f"Обучение завершено. Финальная модель: {cfg.final_model_path}")
    logger.info(f"Лучшая модель:                       {cfg.best_model_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение классификатора аварийных сигналов")
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Путь к директории с данными (структура: data/<class_name>/*.wav)",
    )
    args = parser.parse_args()
    train(args.data_dir)
