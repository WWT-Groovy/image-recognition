"""模型定義：torchvision 的預訓練骨幹，最後一層換成 6 類輸出。"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

_BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    "wide_resnet50_2": (models.wide_resnet50_2, models.Wide_ResNet50_2_Weights.IMAGENET1K_V2),
}


def build_model(name: str = "resnet18", num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    if name not in _BACKBONES:
        raise ValueError(f"不支援的模型 {name}，可用：{sorted(_BACKBONES)}")
    fn, weights = _BACKBONES[name]
    model = fn(weights=weights if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_feature_extractor(name: str = "resnet18", pretrained: bool = True) -> nn.Module:
    """拿掉分類層，輸出全域平均池化後的特徵向量（給少樣本的線性分類器用）。"""
    model = build_model(name, num_classes=1, pretrained=pretrained)
    model.fc = nn.Identity()
    return model.eval()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
