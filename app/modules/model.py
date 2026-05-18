"""
model.py — Архитектура нейросетевого классификатора.

EfficientNet-B0 (backbone, предобучен на ImageNet)
  → Global Average Pooling
  → Linear(1280, 512) + ReLU
  → Dropout(0.3)
  → Linear(512, num_classes)
  → Softmax
"""

from __future__ import annotations

import logging
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights
from pathlib import Path
from typing import Optional

from app.config import MODEL_CONFIG, TRAINING_CONFIG

logger = logging.getLogger(__name__)


class EmergencyAudioClassifier(nn.Module):
    """
    Классификатор аварийных аудиосигналов на базе EfficientNet-B0.

    Входной тензор: [batch, 3, 128, 32]
    Выходной тензор: [batch, num_classes] — вероятности (Softmax)
    """

    def __init__(
        self,
        num_classes: int = MODEL_CONFIG.num_classes,
        fc_hidden_dim: int = MODEL_CONFIG.fc_hidden_dim,
        dropout_rate: float = MODEL_CONFIG.dropout_rate,
        pretrained: bool = MODEL_CONFIG.pretrained,
    ):
        super().__init__()

        # --- Backbone ---
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        # Убираем исходный классификатор EfficientNet
        # backbone.classifier = [Dropout, Linear(1280, 1000)]
        # Нас интересует только feature extractor + avgpool
        self.features = backbone.features   # свёрточные блоки
        self.avgpool  = backbone.avgpool    # AdaptiveAvgPool2d(1, 1)

        # Размерность выхода backbone EfficientNet-B0 = 1280
        backbone_out_dim = 1280

        # --- Классификационная голова ---
        self.head = nn.Sequential(
            nn.Linear(backbone_out_dim, fc_hidden_dim),  # 1280 → 512
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(fc_hidden_dim, num_classes),       # 512 → 5
            nn.Softmax(dim=1),
        )

        self.num_classes = num_classes
        logger.info(
            f"EmergencyAudioClassifier инициализирован: "
            f"backbone=EfficientNet-B0, head=1280→{fc_hidden_dim}→{num_classes}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 3, 128, 32]
        return: [B, num_classes]
        """
        x = self.features(x)    # [B, 1280, H', W']
        x = self.avgpool(x)     # [B, 1280, 1, 1]
        x = torch.flatten(x, 1) # [B, 1280]
        x = self.head(x)        # [B, num_classes]
        return x

    # ------------------------------------------------------------------
    # Управление заморозкой/разморозкой backbone
    # ------------------------------------------------------------------

    def freeze_backbone(self) -> None:
        """Замораживает все параметры backbone (этап 1 обучения)."""
        for param in self.features.parameters():
            param.requires_grad = False
        logger.info("Backbone заморожен.")

    def unfreeze_backbone(self) -> None:
        """Размораживает все параметры backbone (этап 2 обучения)."""
        for param in self.features.parameters():
            param.requires_grad = True
        logger.info("Backbone разморожен.")

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    # ------------------------------------------------------------------
    # Сохранение / загрузка
    # ------------------------------------------------------------------

    def save(self, path: Path) -> None:
        torch.save(self.state_dict(), path)
        logger.info(f"Модель сохранена: {path}")

    @classmethod
    def load(cls, path: Path, device: torch.device = torch.device("mps"), **kwargs) -> "EmergencyAudioClassifier":
        model = cls(**kwargs)
        state = torch.load(path, map_location=device)
        model.load_state_dict(state)
        model.eval()
        logger.info(f"Модель загружена: {path}")
        return model


# ---------------------------------------------------------------------------
# Вспомогательная функция для подсчёта параметров
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Параметры модели — всего: {total:,}, обучаемых: {trainable:,}")
    return trainable


# ---------------------------------------------------------------------------
# Фабричная функция
# ---------------------------------------------------------------------------

def build_model(pretrained: bool = True, device: Optional[torch.device] = None) -> EmergencyAudioClassifier:
    if device is None:
        # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = EmergencyAudioClassifier(pretrained=pretrained)
    model = model.to(device)
    count_parameters(model)
    return model
