"""Định nghĩa nhà máy khởi tạo mô hình Transfer Learning và cơ chế Freeze/Fine-tuning."""

from typing import Literal

import torch
from torch import nn
from torchvision import models

from ai.models.baseline_cnn import BaselineCNN

ModelName = Literal["baseline_cnn", "mobilenet_v2", "efficientnet_b0", "resnet50"]
SUPPORTED_MODELS: tuple[ModelName, ...] = (
    "baseline_cnn",
    "mobilenet_v2",
    "efficientnet_b0",
    "resnet50",
)


def create_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    dropout_rate: float = 0.3,
) -> nn.Module:
    """Khởi tạo mô hình theo tên và thay thế tầng phân loại cuối phù hợp số lớp rau."""
    if model_name == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes, dropout_rate=max(0.3, dropout_rate))

    if model_name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )
        return model

    if model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )
        return model

    if model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(
        f"Mô hình '{model_name}' không được hỗ trợ. Chọn một trong: {SUPPORTED_MODELS}"
    )


def _get_head_module(model: nn.Module, model_name: str) -> nn.Module:
    """Lấy tầng classifier head tương ứng từng kiến trúc."""
    if model_name == "resnet50":
        return model.fc
    if model_name in ("mobilenet_v2", "efficientnet_b0", "baseline_cnn"):
        return model.classifier
    raise ValueError(f"Không xác định được head cho mô hình: {model_name}")


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    """Đóng băng toàn bộ backbone, chỉ mở khóa tầng classifier head cho giai đoạn warm-up."""
    for param in model.parameters():
        param.requires_grad = False

    head = _get_head_module(model, model_name)
    for param in head.parameters():
        param.requires_grad = True


def unfreeze_for_finetuning(
    model: nn.Module,
    model_name: str,
    unfreeze_fraction: float = 0.35,
) -> None:
    """Mở khóa một phần các tầng sâu của backbone cùng classifier head để Fine-tuning."""
    head = _get_head_module(model, model_name)
    for param in head.parameters():
        param.requires_grad = True

    if model_name in ("mobilenet_v2", "efficientnet_b0"):
        feature_blocks = list(model.features.children())
        num_to_unfreeze = max(1, int(len(feature_blocks) * unfreeze_fraction))
        for block in feature_blocks[-num_to_unfreeze:]:
            for param in block.parameters():
                param.requires_grad = True
        return

    if model_name == "resnet50":
        for layer in (model.layer3, model.layer4):
            for param in layer.parameters():
                param.requires_grad = True
        return

    # Fallback: mở toàn bộ
    for param in model.parameters():
        param.requires_grad = True


def get_optimizer_param_groups(
    model: nn.Module,
    model_name: str,
    head_lr: float,
    backbone_lr: float,
) -> list[dict]:
    """Tạo param groups phân tách learning rate cho backbone và classifier head."""
    head = _get_head_module(model, model_name)
    head_param_ids = {id(p) for p in head.parameters()}

    backbone_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in head_param_ids
    ]
    head_params = [p for p in head.parameters() if p.requires_grad]

    groups: list[dict] = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    return groups


def get_recommended_batch_size(model_name: str) -> int:
    """Gợi ý batch_size an toàn cho GPU 2GB VRAM (MX350)."""
    if model_name == "resnet50":
        return 8
    return 16
