"""PyTorch Dataset và pipeline tiền xử lý + Data Augmentation cho dữ liệu rau Việt Nam."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from ai.configs.dataset_config import ALLOWED_IMAGE_EXTENSIONS, CLASS_KEYS, CLASS_MAP
from ai.configs.train_config import IMAGENET_MEAN, IMAGENET_STD


def build_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Tạo transform cho tập Train (có Augmentation) và Val/Test (chỉ chuẩn hóa)."""
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=25),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def discover_active_classes(train_dir: Path) -> list[str]:
    """Xác định danh sách lớp có ảnh trong train_dir theo đúng thứ tự chuẩn CLASS_KEYS."""
    if not train_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục train: {train_dir}. Hãy chạy Giai đoạn 2 trước."
        )

    active: list[str] = []
    for class_key in CLASS_KEYS:
        class_dir = train_dir / class_key
        if not class_dir.is_dir():
            continue
        has_images = any(
            p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
            for p in class_dir.iterdir()
        )
        if has_images:
            active.append(class_key)

    if len(active) < 2:
        raise ValueError(
            f"Cần ít nhất 2 lớp rau có ảnh trong {train_dir} để huấn luyện phân loại (hiện có: {len(active)})."
        )
    return active


class VegetableDataset(Dataset):
    """Dataset PyTorch dùng danh sách class_names cố định giữa train/val/test."""

    def __init__(
        self,
        split_dir: Path,
        class_names: list[str],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.split_dir = split_dir
        self.class_names = list(class_names)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        for class_key in self.class_names:
            class_dir = split_dir / class_key
            if not class_dir.is_dir():
                continue
            label_idx = self.class_to_idx[class_key]
            for img_path in sorted(class_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS:
                    self.samples.append((img_path, label_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            if self.transform is not None:
                tensor_img = self.transform(rgb_img)
            else:
                tensor_img = transforms.ToTensor()(rgb_img)
        return tensor_img, label

    def count_per_class(self) -> dict[str, int]:
        """Thống kê số lượng ảnh theo từng lớp trong split hiện tại."""
        counts = {name: 0 for name in self.class_names}
        for _, label in self.samples:
            counts[self.class_names[label]] += 1
        return counts


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Chuyển tensor đã chuẩn hóa ImageNet về mảng uint8 [H, W, C] để trực quan hóa."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype).view(3, 1, 1)
    img = (tensor.cpu() * std + mean).clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def save_augmentation_preview(
    dataset: VegetableDataset,
    output_path: Path,
    num_samples: int = 4,
    num_augments: int = 3,
) -> None:
    """Lưu lưới ảnh minh họa gốc và các biến thể sau Data Augmentation."""
    if len(dataset) == 0:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    step = max(1, len(dataset) // max(1, num_samples))
    chosen_indices = [i * step for i in range(min(num_samples, len(dataset)))]

    cols = num_augments + 1
    rows = len(chosen_indices)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, sample_idx in enumerate(chosen_indices):
        img_path, label_idx = dataset.samples[sample_idx]
        class_key = dataset.class_names[label_idx]
        name_vi = CLASS_MAP[class_key].name_vi if class_key in CLASS_MAP else class_key

        with Image.open(img_path) as raw_img:
            rgb_img = raw_img.convert("RGB")
            axes[r_idx, 0].imshow(rgb_img)
            axes[r_idx, 0].set_title(f"Gốc: {name_vi}", fontsize=9)
            axes[r_idx, 0].axis("off")

            for c_idx in range(1, cols):
                aug_tensor = dataset.transform(rgb_img) if dataset.transform else transforms.ToTensor()(rgb_img)
                axes[r_idx, c_idx].imshow(denormalize_image(aug_tensor))
                axes[r_idx, c_idx].set_title(f"Augment #{c_idx}", fontsize=9)
                axes[r_idx, c_idx].axis("off")

    fig.suptitle("Minh họa tiền xử lý và Data Augmentation trên tập Train", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
