"""Định nghĩa mô hình Baseline CNN tự thiết kế làm mô hình đối chứng (Giai đoạn 3)."""

import torch
from torch import nn


class ConvBlock(nn.Module):
    """Khối trích xuất đặc trưng gồm 2 lớp Conv 3x3 + BatchNorm + ReLU + MaxPool."""

    def __init__(self, in_channels: int, out_channels: int, dropout_2d: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ]
        if dropout_2d > 0.0:
            layers.append(nn.Dropout2d(p=dropout_2d))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """Mạng CNN 4 khối làm mô hình đối chứng, tối ưu tham số với Global Average Pooling."""

    def __init__(self, num_classes: int, dropout_rate: float = 0.4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, dropout_2d=0.0),
            ConvBlock(32, 64, dropout_2d=0.05),
            ConvBlock(64, 128, dropout_2d=0.10),
            ConvBlock(128, 256, dropout_2d=0.15),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=max(0.1, dropout_rate - 0.1)),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        return self.classifier(x)


def count_trainable_parameters(model: nn.Module) -> int:
    """Đếm tổng số tham số có thể huấn luyện của mô hình."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
