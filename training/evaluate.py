"""
training/evaluate.py — Оценка модели и калибровка порогов по ROC-кривым.

Запуск:
    python -m training.evaluate --data_dir /path/to/data --model_path checkpoints/best_model.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import CLASSES, NUM_CLASSES, POSTPROCESSING_CONFIG, TRAINING_CONFIG
from app.modules.model import EmergencyAudioClassifier
from training.dataset import build_dataloaders

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Сбор предсказаний
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_predictions(
    model: EmergencyAudioClassifier,
    loader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Возвращает (y_true, y_pred, y_proba).
      y_true  : [N]        int
      y_pred  : [N]        int
      y_proba : [N, C]     float — вероятности по каждому классу
    """
    model.eval()
    all_true, all_proba = [], []

    for batch_mel, batch_labels in loader:
        batch_mel = batch_mel.to(device, non_blocking=True)
        # КРИТИЧНО: модель возвращает логиты, не вероятности
        # (Softmax вынесен из forward для численной стабильности обучения).
        # Без F.softmax здесь calibrate_thresholds сохранил бы пороги в
        # логит-шкале (например, θ=5.2 или θ=-1.3), которые в инференсе
        # сравниваются с softmax-вероятностями [0..1] — пороги никогда
        # не пробиваются, события обнаружения не срабатывают.
        logits = model(batch_mel)
        probs  = F.softmax(logits, dim=1).cpu().numpy()
        all_proba.append(probs)
        all_true.append(batch_labels.numpy())

    y_proba = np.concatenate(all_proba, axis=0)   # [N, C]
    y_true  = np.concatenate(all_true,  axis=0)   # [N]
    y_pred  = y_proba.argmax(axis=1)              # [N]
    return y_true, y_pred, y_proba


# ---------------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------------

def print_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> None:
    acc = accuracy_score(y_true, y_pred)
    logger.info(f"\nAccuracy: {acc:.4f}\n")

    report = classification_report(y_true, y_pred, target_names=CLASSES, digits=4)
    logger.info(f"Classification Report:\n{report}")

    cm = confusion_matrix(y_true, y_pred)
    logger.info(f"Confusion Matrix:\n{cm}")

    # ROC-AUC (one-vs-rest)
    try:
        auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
        logger.info(f"ROC-AUC (macro, OvR): {auc:.4f}")
    except Exception as e:
        logger.warning(f"ROC-AUC не вычислен: {e}")


# ---------------------------------------------------------------------------
# Калибровка порогов по ROC-кривым
# ---------------------------------------------------------------------------

def calibrate_thresholds(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    target_fpr: float = 0.05,
) -> dict[str, float]:
    """
    Для каждого класса находит порог θ, при котором FPR ≤ target_fpr
    (или ближайший к нему порог по кривой ROC).

    Returns:
        dict: {class_name: threshold}
    """
    thresholds: dict[str, float] = {}

    for i, class_name in enumerate(CLASSES):
        # Бинарная задача: класс i vs остальные
        y_bin = (y_true == i).astype(int)

        if y_bin.sum() == 0:
            logger.warning(f"Класс '{class_name}' отсутствует в выборке — порог=0.5")
            thresholds[class_name] = 0.5
            continue

        fpr, tpr, thresh = roc_curve(y_bin, y_proba[:, i])

        # Находим наименьший порог при FPR ≤ target_fpr
        valid = np.where(fpr <= target_fpr)[0]
        if len(valid) > 0:
            best_idx = valid[np.argmax(tpr[valid])]
        else:
            # fallback: точка с минимальным FPR
            best_idx = np.argmin(fpr)

        theta = float(thresh[best_idx])
        thresholds[class_name] = round(theta, 4)
        logger.info(
            f"  {class_name}: θ={theta:.4f}  "
            f"FPR={fpr[best_idx]:.4f}  TPR={tpr[best_idx]:.4f}"
        )

    return thresholds


def save_thresholds(thresholds: dict[str, float], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2, ensure_ascii=False)
    logger.info(f"Пороги сохранены: {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def evaluate(data_dir: Path, model_path: Path) -> None:
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    logger.info(f"Загрузка модели: {model_path}")
    model = EmergencyAudioClassifier.load(model_path, device=device)
    model = model.to(device)

    _, val_loader, test_loader = build_dataloaders(data_dir)

    logger.info("--- Валидационная выборка ---")
    y_true_val, y_pred_val, y_proba_val = collect_predictions(model, val_loader, device)
    print_metrics(y_true_val, y_pred_val, y_proba_val)

    logger.info("\n--- Тестовая выборка ---")
    y_true_test, y_pred_test, y_proba_test = collect_predictions(model, test_loader, device)
    print_metrics(y_true_test, y_pred_test, y_proba_test)

    logger.info("\n--- Калибровка порогов по валидационной выборке ---")
    thresholds = calibrate_thresholds(y_true_val, y_proba_val)
    save_thresholds(thresholds, POSTPROCESSING_CONFIG.thresholds_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Оценка модели и калибровка порогов")
    parser.add_argument("--data_dir",   type=Path, required=True)
    parser.add_argument(
        "--model_path",
        type=Path,
        default=TRAINING_CONFIG.best_model_path,
    )
    args = parser.parse_args()
    evaluate(args.data_dir, args.model_path)
