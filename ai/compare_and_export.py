"""So sánh kết quả các mô hình, hiệu chỉnh ngưỡng tin cậy và xuất mô hình tốt nhất."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from ai.configs.dataset_config import (
    ALLOWED_IMAGE_EXTENSIONS,
    ARTIFACTS_DIR,
    DATA_OOD_DIR,
    DATA_PROCESSED_DIR,
)
from ai.configs.train_config import IMAGENET_MEAN, IMAGENET_STD
from ai.datasets.pytorch_dataset import VegetableDataset, build_transforms
from ai.evaluate import load_model_from_checkpoint
from ai.models.transfer_models import SUPPORTED_MODELS

DEFAULT_CONFIDENCE_THRESHOLD: float = 0.65
DEFAULT_MIN_MARGIN: float = 0.10


def collect_model_summaries(artifacts_root: Path = ARTIFACTS_DIR) -> list[dict]:
    """Thu thập kết quả test_metrics.json và kích thước file weights của các mô hình đã train."""
    rows: list[dict] = []
    for model_name in SUPPORTED_MODELS:
        model_dir = artifacts_root / model_name
        metrics_path = model_dir / "test_metrics.json"
        ckpt_path = model_dir / "best_model.pth"
        if not metrics_path.exists() or not ckpt_path.exists():
            continue

        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)

        size_mb = ckpt_path.stat().st_size / (1024 * 1024)
        rows.append(
            {
                "model_name": model_name,
                "accuracy": float(metrics["accuracy"]),
                "precision_macro": float(metrics["precision_macro"]),
                "recall_macro": float(metrics["recall_macro"]),
                "f1_macro": float(metrics["f1_macro"]),
                "f1_weighted": float(metrics["f1_weighted"]),
                "avg_inference_ms": float(metrics["avg_inference_ms_per_image"]),
                "model_size_mb": round(size_mb, 2),
                "num_classes": int(metrics["num_classes"]),
                "num_test_samples": int(metrics["num_samples"]),
                "checkpoint_path": str(ckpt_path),
                "class_names_path": str(model_dir / "class_names.json"),
            }
        )

    rows.sort(
        key=lambda r: (r["f1_macro"], r["accuracy"], -r["avg_inference_ms"]),
        reverse=True,
    )
    return rows


def plot_model_comparison(rows: list[dict], output_path: Path) -> None:
    """Vẽ biểu đồ cột so sánh Accuracy, Precision, Recall, F1-Score giữa các mô hình."""
    if not rows:
        return

    model_labels = [r["model_name"] for r in rows]
    x = np.arange(len(model_labels))
    width = 0.2

    acc = [r["accuracy"] * 100 for r in rows]
    prec = [r["precision_macro"] * 100 for r in rows]
    rec = [r["recall_macro"] * 100 for r in rows]
    f1 = [r["f1_macro"] * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - 1.5 * width, acc, width, label="Accuracy", color="#2e7d32")
    ax.bar(x - 0.5 * width, prec, width, label="Precision (Macro)", color="#1976d2")
    ax.bar(x + 0.5 * width, rec, width, label="Recall (Macro)", color="#fbc02d")
    ax.bar(x + 1.5 * width, f1, width, label="F1-Score (Macro)", color="#d32f2f")

    ax.set_ylabel("Tỉ lệ (%)")
    ax.set_ylim(0, 105)
    ax.set_title("So sánh hiệu năng các mô hình phân loại rau Việt Nam (Tập Test)")
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def calibrate_confidence_threshold(
    checkpoint_path: Path,
    processed_dir: Path = DATA_PROCESSED_DIR,
    ood_dir: Path = DATA_OOD_DIR,
) -> dict:
    """Hiệu chỉnh ngưỡng tin cậy trên tập Val và tập ảnh ngoài phạm vi (nếu có)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device=device)
    class_names: list[str] = ckpt["class_names"]
    image_size = int(ckpt.get("image_size", 224))
    _, eval_tf = build_transforms(image_size=image_size)

    val_ds = VegetableDataset(processed_dir / "val", class_names=class_names, transform=eval_tf)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=0)

    in_dist_confs: list[float] = []
    in_dist_correct: list[bool] = []

    for images, labels in val_loader:
        probs = torch.softmax(model(images.to(device)), dim=1).cpu()
        max_probs, preds = torch.max(probs, dim=1)
        in_dist_confs.extend(max_probs.tolist())
        in_dist_correct.extend((preds == labels).tolist())

    ood_confs: list[float] = []
    if ood_dir.exists():
        ood_files = [
            p for p in ood_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
        ]
        for path in ood_files:
            with Image.open(path) as img:
                tensor = eval_tf(img.convert("RGB")).unsqueeze(0).to(device)
                probs = torch.softmax(model(tensor), dim=1)
                ood_confs.append(float(torch.max(probs).item()))

    candidates = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    threshold_analysis: list[dict] = []
    best_threshold = DEFAULT_CONFIDENCE_THRESHOLD
    best_score = -1.0

    for th in candidates:
        accepted = [(c, ok) for c, ok in zip(in_dist_confs, in_dist_correct) if c >= th]
        coverage = len(accepted) / len(in_dist_confs) if in_dist_confs else 0.0
        selective_acc = (
            sum(1 for _, ok in accepted if ok) / len(accepted) if accepted else 0.0
        )
        ood_reject_rate = (
            sum(1 for c in ood_confs if c < th) / len(ood_confs) if ood_confs else None
        )

        threshold_analysis.append(
            {
                "threshold": th,
                "val_coverage": round(coverage, 4),
                "val_selective_accuracy": round(selective_acc, 4),
                "ood_rejection_rate": round(ood_reject_rate, 4) if ood_reject_rate is not None else None,
            }
        )

        # Chỉ tự động tối ưu ngưỡng nếu có OOD samples và val đủ tốt (> 50% accuracy)
        if ood_reject_rate is not None and len(in_dist_confs) >= 15:
            score = 0.5 * selective_acc + 0.3 * ood_reject_rate + 0.2 * coverage
            if score > best_score:
                best_score = score
                best_threshold = th

    basis = (
        "calibrated_with_val_and_ood"
        if (ood_confs and len(in_dist_confs) >= 15)
        else "default_safe_threshold_pending_full_dataset_and_ood"
    )
    return {
        "recommended_threshold": best_threshold,
        "recommended_min_margin": DEFAULT_MIN_MARGIN,
        "calibration_basis": basis,
        "val_samples_checked": len(in_dist_confs),
        "ood_samples_checked": len(ood_confs),
        "threshold_sweep": threshold_analysis,
    }


def export_best_model(
    artifacts_root: Path = ARTIFACTS_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    ood_dir: Path = DATA_OOD_DIR,
) -> dict:
    """So sánh các mô hình, lưu bảng tổng hợp và xuất mô hình tốt nhất vào artifacts/best_model/."""
    rows = collect_model_summaries(artifacts_root=artifacts_root)
    if not rows:
        raise FileNotFoundError(
            "Chưa tìm thấy kết quả đánh giá mô hình nào trong artifacts/. Hãy chạy train trước."
        )

    comparison_dir = artifacts_root / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    csv_path = comparison_dir / "model_comparison.csv"
    fieldnames = [
        "model_name",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "f1_weighted",
        "avg_inference_ms",
        "model_size_mb",
        "num_classes",
        "num_test_samples",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})

    json_path = comparison_dir / "model_comparison.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    chart_path = comparison_dir / "model_comparison.png"
    plot_model_comparison(rows, chart_path)

    winner = rows[0]
    best_dir = artifacts_root / "best_model"
    best_dir.mkdir(parents=True, exist_ok=True)

    src_ckpt = Path(winner["checkpoint_path"])
    dst_ckpt = best_dir / "model.pth"
    shutil.copy2(src_ckpt, dst_ckpt)

    src_classes = Path(winner["class_names_path"])
    dst_classes = best_dir / "class_names.json"
    shutil.copy2(src_classes, dst_classes)

    calibration = calibrate_confidence_threshold(
        checkpoint_path=dst_ckpt,
        processed_dir=processed_dir,
        ood_dir=ood_dir,
    )

    inference_config = {
        "model_name": winner["model_name"],
        "image_size": 224,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "confidence_threshold": calibration["recommended_threshold"],
        "min_top1_top2_margin": calibration["recommended_min_margin"],
        "calibration_basis": calibration["calibration_basis"],
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics_on_test": {
            "accuracy": winner["accuracy"],
            "precision_macro": winner["precision_macro"],
            "recall_macro": winner["recall_macro"],
            "f1_macro": winner["f1_macro"],
            "avg_inference_ms": winner["avg_inference_ms"],
            "model_size_mb": winner["model_size_mb"],
            "num_classes": winner["num_classes"],
            "num_test_samples": winner["num_test_samples"],
        },
        "calibration_details": calibration,
    }

    config_path = best_dir / "inference_config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(inference_config, f, ensure_ascii=False, indent=2)

    return {
        "winner": winner,
        "comparison_rows": rows,
        "inference_config_path": str(config_path),
        "comparison_csv": str(csv_path),
        "comparison_chart": str(chart_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="So sánh các mô hình và xuất best_model.")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    result = export_best_model(artifacts_root=args.artifacts_dir)
    print("=== BẢNG SO SÁNH CÁC MÔ HÌNH ===")
    print(f"{'Mô hình':<18} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1-Mac':>8} {'Latency':>10} {'Size(MB)':>9}")
    print("-" * 74)
    for r in result["comparison_rows"]:
        print(
            f"{r['model_name']:<18} "
            f"{r['accuracy']*100:>7.2f}% "
            f"{r['precision_macro']*100:>7.2f}% "
            f"{r['recall_macro']*100:>7.2f}% "
            f"{r['f1_macro']*100:>7.2f}% "
            f"{r['avg_inference_ms']:>8.2f}ms "
            f"{r['model_size_mb']:>8.2f}"
        )
    print(f"\nMô hình tốt nhất đã xuất: {result['winner']['model_name']} -> artifacts/best_model/")


if __name__ == "__main__":
    main()
