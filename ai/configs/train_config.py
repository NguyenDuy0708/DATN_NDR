"""Cấu hình tiền xử lý ảnh, Data Augmentation và siêu tham số huấn luyện."""

from dataclasses import dataclass
from pathlib import Path

from ai.configs.dataset_config import ARTIFACTS_DIR, DATA_PROCESSED_DIR, MODEL_INPUT_SIZE, RANDOM_SEED

# Chuẩn hóa theo phân bố ImageNet (dùng đồng nhất giữa Baseline, Transfer Learning và FastAPI)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

BASELINE_ARTIFACTS_DIR: Path = ARTIFACTS_DIR / "baseline_cnn"


@dataclass(frozen=True)
class TrainConfig:
    """Siêu tham số huấn luyện tối ưu cho GPU NVIDIA MX350 (2GB VRAM) hoặc CPU."""

    image_size: int = MODEL_INPUT_SIZE[0]
    batch_size: int = 16
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    early_stopping_patience: int = 7
    num_workers: int = 2
    seed: int = RANDOM_SEED
    use_amp: bool = True
    processed_dir: Path = DATA_PROCESSED_DIR
    output_dir: Path = BASELINE_ARTIFACTS_DIR
