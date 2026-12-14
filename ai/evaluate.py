"""Module đánh giá mô hình phân loại (Accuracy, Precision, Recall, F1, Confusion Matrix)."""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import torch
from torch import nn
from torch.utils.data import DataLoader

from ai.configs.dataset_config import CLASS_MAP, DATA_PROCESSED_DIR
from ai.datasets.pytorch_dataset import VegetableDataset, build_transforms
from ai.models.baseline_cnn import BaselineCNN


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    """Vẽ và lưu ma trận nhầm lẫn kèm nhãn tiếng Việt rõ ràng."""
    display_labels = [
        CLASS_MAP[k].name_vi if k in CLASS_MAP else k for k in class_names
    ]
    n = len(display_labels)
    fig_size = max(7, min(14, int(n * 0.85)))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=display_labels,
        yticklabels=display_labels,
        title=title,
        ylabel="Nhãn thực tế (Ground Truth)",
        xlabel="Nhãn dự đoán (Predicted)",
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    class_names: list[str],
    device: torch.device,
    output_dir: Path,
    split_name: str = "test",
    model_label: str = "Baseline CNN",
) -> dict:
    """Chạy suy luận trên dataloader và tính đầy đủ các chỉ số đánh giá."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []

    total_time_sec = 0.0
    total_samples = 0

    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        start_t = time.perf_counter()
        logits = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_time_sec += time.perf_counter() - start_t

        preds = torch.argmax(logits, dim=1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(labels.tolist())
        total_samples += len(labels)

    if total_samples == 0:
        raise ValueError(f"Tập '{split_name}' không có ảnh nào để đánh giá.")

    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    label_indices = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    cls_report = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    cm_path = output_dir / f"confusion_matrix_{split_name}.png"
    plot_confusion_matrix(
        cm=cm,
        class_names=class_names,
        output_path=cm_path,
        title=f"Confusion Matrix - {model_label} ({split_name})",
    )

    metrics = {
        "model_label": model_label,
        "split": split_name,
        "num_samples": total_samples,
        "num_classes": len(class_names),
        "accuracy": round(acc, 4),
        "precision_macro": round(float(p_macro), 4),
        "recall_macro": round(float(r_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(p_weighted), 4),
        "recall_weighted": round(float(r_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "avg_inference_ms_per_image": round((total_time_sec / total_samples) * 1000.0, 3),
        "confusion_matrix_path": str(cm_path),
        "per_class_report": cls_report,
    }

    metrics_path = output_dir / f"{split_name}_metrics.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return metrics


def load_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    """Nạp mô hình đã lưu từ file checkpoint .pth."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = checkpoint.get("model_name", "baseline_cnn")
    class_names = checkpoint["class_names"]

    if model_name != "baseline_cnn":
        raise ValueError(f"Chưa hỗ trợ nạp model_name='{model_name}' trong evaluate.py Giai đoạn 3.")

    model = BaselineCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đánh giá mô hình từ file checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Đường dẫn tới best_model.pth")
    parser.add_argument("--split", type=str, default="test", choices=("val", "test"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--processed-dir", type=Path, default=DATA_PROCESSED_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model_from_checkpoint(args.checkpoint, device=device)
    class_names: list[str] = checkpoint["class_names"]
    image_size: int = int(checkpoint.get("image_size", 224))

    _, eval_transform = build_transforms(image_size=image_size)
    dataset = VegetableDataset(
        split_dir=args.processed_dir / args.split,
        class_names=class_names,
        transform=eval_transform,
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    metrics = evaluate_model(
        model=model,
        dataloader=dataloader,
        class_names=class_names,
        device=device,
        output_dir=args.checkpoint.parent,
        split_name=args.split,
        model_label=checkpoint.get("model_name", "Baseline CNN"),
    )

    print(f"=== KẾT QUẢ ĐÁNH GIÁ ({args.split.upper()}) ===")
    print(f"Số mẫu            : {metrics['num_samples']}")
    print(f"Accuracy          : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision (Macro) : {metrics['precision_macro'] * 100:.2f}%")
    print(f"Recall (Macro)    : {metrics['recall_macro'] * 100:.2f}%")
    print(f"F1-score (Macro)  : {metrics['f1_macro'] * 100:.2f}%")
    print(f"Tốc độ suy luận   : {metrics['avg_inference_ms_per_image']:.2f} ms/ảnh")
    print(f"Confusion Matrix  : {metrics['confusion_matrix_path']}")


if __name__ == "__main__":
    main()
