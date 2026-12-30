"""Script huấn luyện mô hình đối chứng Baseline CNN (Giai đoạn 3)."""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ai.configs.dataset_config import CLASS_KEYS, CLASS_MAP, DATA_PROCESSED_DIR
from ai.configs.train_config import TrainConfig
from ai.datasets.pytorch_dataset import (
    VegetableDataset,
    build_transforms,
    discover_active_classes,
    save_augmentation_preview,
)
from ai.evaluate import evaluate_model
from ai.models.baseline_cnn import BaselineCNN, count_trainable_parameters


def set_seed(seed: int) -> None:
    """Cố định seed ngẫu nhiên để đảm bảo khả năng tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def plot_learning_curves(
    history: list[dict[str, float]],
    output_path: Path,
    title_prefix: str = "Baseline CNN",
) -> None:
    """Vẽ biểu đồ Loss và Accuracy của Train/Val theo từng epoch."""
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] * 100 for row in history]
    val_acc = [row["val_acc"] * 100 for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, train_loss, label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, val_loss, label="Val Loss", marker="s", markersize=3)
    axes[0].set_title(f"{title_prefix} - Learning Curve (Loss)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(epochs, train_acc, label="Train Accuracy", marker="o", markersize=3)
    axes[1].plot(epochs, val_acc, label="Val Accuracy", marker="s", markersize=3)
    axes[1].set_title(f"{title_prefix} - Learning Curve (Accuracy)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
) -> tuple[float, float]:
    """Huấn luyện 1 epoch trên tập Train và trả về (loss_tb, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if use_amp and scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    """Đánh giá mô hình trên tập Validation sau mỗi epoch."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if use_amp:
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
        else:
            logits = model(images)
            loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

    return running_loss / total, correct / total


def save_class_names(class_names: list[str], output_path: Path) -> None:
    """Lưu file class_names.json để đồng bộ nhãn giữa train, evaluate và backend."""
    payload = [
        {
            "index": idx,
            "class_key": key,
            "name_vi": CLASS_MAP[key].name_vi if key in CLASS_MAP else key,
        }
        for idx, key in enumerate(class_names)
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def run_training(cfg: TrainConfig) -> dict:
    """Thực thi toàn bộ luồng huấn luyện Baseline CNN và đánh giá trên tập Test."""
    set_seed(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.use_amp and device.type == "cuda"
    print(f"Thiết bị huấn luyện: {device} | AMP: {use_amp}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_dir = cfg.processed_dir / "train"
    val_dir = cfg.processed_dir / "val"
    test_dir = cfg.processed_dir / "test"

    class_names = discover_active_classes(train_dir)
    if len(class_names) < len(CLASS_KEYS):
        print(
            f"[Cảnh báo] Hiện chỉ có {len(class_names)}/{len(CLASS_KEYS)} lớp có ảnh trong train. "
            "Kết quả hiện tại chỉ mang tính kiểm thử pipeline; cần bổ sung đủ 15 lớp trước khi chốt báo cáo."
        )

    train_transform, eval_transform = build_transforms(image_size=cfg.image_size)
    train_dataset = VegetableDataset(train_dir, class_names=class_names, transform=train_transform)
    val_dataset = VegetableDataset(val_dir, class_names=class_names, transform=eval_transform)
    test_dataset = VegetableDataset(test_dir, class_names=class_names, transform=eval_transform)

    if len(val_dataset) == 0:
        raise ValueError(f"Tập validation ({val_dir}) đang rỗng, không thể đánh giá mô hình.")

    if len(train_dataset) < 100:
        print(
            f"[Lưu ý dữ liệu] Tập train hiện có {len(train_dataset)} ảnh "
            "(khuyến nghị tối thiểu 300-500 ảnh/lớp khi train chính thức)."
        )

    save_class_names(class_names, cfg.output_dir / "class_names.json")
    save_augmentation_preview(train_dataset, cfg.output_dir / "augmentation_preview.png")

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )

    model = BaselineCNN(num_classes=len(class_names)).to(device)
    print(f"Mô hình: BaselineCNN | Số lớp: {len(class_names)} | Tham số: {count_trainable_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict[str, float]] = []
    best_ckpt_path = cfg.output_dir / "best_model.pth"

    start_time = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, use_amp
        )
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device, use_amp)
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 5),
                "val_acc": round(val_acc, 5),
                "lr": current_lr,
            }
        )

        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc * 100:5.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc * 100:5.2f}% | LR: {current_lr:.1e}"
        )

        improved = (val_acc > best_val_acc) or (
            abs(val_acc - best_val_acc) < 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_name": "baseline_cnn",
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "image_size": cfg.image_size,
                    "best_epoch": best_epoch,
                    "best_val_acc": best_val_acc,
                    "best_val_loss": best_val_loss,
                },
                best_ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.early_stopping_patience:
                print(f"Early stopping tại epoch {epoch} (không cải thiện sau {cfg.early_stopping_patience} epoch).")
                break

    elapsed_sec = time.perf_counter() - start_time
    print(f"\nHoàn tất huấn luyện sau {elapsed_sec:.1f}s. Best Val Acc: {best_val_acc * 100:.2f}% (Epoch {best_epoch}).")

    history_csv = cfg.output_dir / "history.csv"
    with history_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"]
        )
        writer.writeheader()
        writer.writerows(history)

    plot_learning_curves(history, cfg.output_dir / "learning_curves.png")

    result_summary: dict = {
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "best_val_loss": round(best_val_loss, 4),
        "checkpoint_path": str(best_ckpt_path),
    }

    if len(test_dataset) > 0:
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        test_loader = DataLoader(
            test_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin_memory,
        )
        test_metrics = evaluate_model(
            model=model,
            dataloader=test_loader,
            class_names=class_names,
            device=device,
            output_dir=cfg.output_dir,
            split_name="test",
            model_label="Baseline CNN",
        )
        result_summary["test_metrics"] = test_metrics
        print(
            f"Test Accuracy: {test_metrics['accuracy'] * 100:.2f}% | "
            f"F1-Macro: {test_metrics['f1_macro'] * 100:.2f}%"
        )

    return result_summary


def parse_args() -> TrainConfig:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Huấn luyện Baseline CNN cho bộ dữ liệu rau Việt Nam.")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--patience", type=int, default=defaults.early_stopping_patience)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--no-amp", action="store_true", help="Tắt Automatic Mixed Precision")
    parser.add_argument("--processed-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    args = parser.parse_args()

    return TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.patience,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
    )


def main() -> None:
    cfg = parse_args()
    run_training(cfg)


if __name__ == "__main__":
    main()
