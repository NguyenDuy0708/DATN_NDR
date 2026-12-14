"""Phân tích dữ liệu khám phá (EDA) và xuất biểu đồ thống kê cho báo cáo đồ án."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ai.configs.dataset_config import (
    CLASS_KEYS,
    CLASS_MAP,
    DATA_PROCESSED_DIR,
    EDA_ARTIFACTS_DIR,
)


def load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    """Đọc file clean_manifest.csv."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {manifest_path}. Hãy chạy 'python -m ai.datasets.validate_and_dedup' trước."
        )
    with manifest_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_split_summary(summary_path: Path) -> list[dict[str, str]] | None:
    """Đọc file split_summary.csv nếu đã thực hiện bước chia tập."""
    if not summary_path.exists():
        return None
    with summary_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_class_distribution(
    counts_by_class: dict[str, int],
    split_rows: list[dict[str, str]] | None,
    output_path: Path,
) -> None:
    """Vẽ biểu đồ phân bố số lượng ảnh theo 15 lớp rau."""
    labels = [CLASS_MAP[k].name_vi for k in CLASS_KEYS]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(13, 6))
    if split_rows:
        by_key = {row["class_key"]: row for row in split_rows}
        train_vals = [int(by_key.get(k, {}).get("train", 0)) for k in CLASS_KEYS]
        val_vals = [int(by_key.get(k, {}).get("val", 0)) for k in CLASS_KEYS]
        test_vals = [int(by_key.get(k, {}).get("test", 0)) for k in CLASS_KEYS]

        ax.bar(x, train_vals, label="Train", color="#2e7d32")
        ax.bar(x, val_vals, bottom=train_vals, label="Validation", color="#fbc02d")
        bottom_test = np.array(train_vals) + np.array(val_vals)
        ax.bar(x, test_vals, bottom=bottom_test, label="Test", color="#1976d2")
        ax.set_title("Phân bố số lượng ảnh sạch theo 15 lớp rau (Train / Val / Test)")
        ax.legend()
    else:
        vals = [counts_by_class.get(k, 0) for k in CLASS_KEYS]
        ax.bar(x, vals, color="#2e7d32")
        ax.set_title("Phân bố số lượng ảnh hợp lệ theo 15 lớp rau")

    ax.set_ylabel("Số lượng ảnh")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_resolution_distribution(rows: list[dict[str, str]], output_path: Path) -> None:
    """Vẽ biểu đồ phân bố kích thước (width, height) và tỉ lệ khung hình (aspect ratio)."""
    widths = [int(r["width"]) for r in rows]
    heights = [int(r["height"]) for r in rows]
    ratios = [float(r["aspect_ratio"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(widths, heights, alpha=0.45, s=18, color="#1565c0")
    axes[0].set_title("Phân bố kích thước ảnh (Width vs Height)")
    axes[0].set_xlabel("Chiều rộng (px)")
    axes[0].set_ylabel("Chiều cao (px)")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].hist(ratios, bins=25, color="#00897b", edgecolor="white")
    axes[1].set_title("Phân bố tỉ lệ khung hình (Width / Height)")
    axes[1].set_xlabel("Aspect Ratio")
    axes[1].set_ylabel("Số lượng ảnh")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_eda_report(
    processed_dir: Path = DATA_PROCESSED_DIR,
    output_dir: Path = EDA_ARTIFACTS_DIR,
) -> dict:
    """Tính thống kê mô tả và sinh các biểu đồ EDA vào artifacts/eda/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_manifest(processed_dir / "clean_manifest.csv")
    if not rows:
        raise ValueError(
            "clean_manifest.csv chưa có dữ liệu ảnh hợp lệ để phân tích EDA. "
            "Hãy thu thập ảnh vào data/raw/ và chạy lại validate_and_dedup."
        )

    counts_by_class: dict[str, int] = defaultdict(int)
    widths: list[int] = []
    heights: list[int] = []
    ratios: list[float] = []

    for r in rows:
        counts_by_class[r["class_key"]] += 1
        widths.append(int(r["width"]))
        heights.append(int(r["height"]))
        ratios.append(float(r["aspect_ratio"]))

    split_rows = load_split_summary(processed_dir / "split_summary.csv")

    dist_chart = output_dir / "class_distribution.png"
    res_chart = output_dir / "image_resolution_distribution.png"
    plot_class_distribution(counts_by_class, split_rows, dist_chart)
    plot_resolution_distribution(rows, res_chart)

    summary = {
        "total_clean_images": len(rows),
        "num_classes_with_data": sum(1 for k in CLASS_KEYS if counts_by_class.get(k, 0) > 0),
        "min_images_per_class": min(counts_by_class.get(k, 0) for k in CLASS_KEYS),
        "max_images_per_class": max(counts_by_class.get(k, 0) for k in CLASS_KEYS),
        "width_stats": {
            "min": int(np.min(widths)),
            "median": float(np.median(widths)),
            "max": int(np.max(widths)),
        },
        "height_stats": {
            "min": int(np.min(heights)),
            "median": float(np.median(heights)),
            "max": int(np.max(heights)),
        },
        "aspect_ratio_stats": {
            "min": round(float(np.min(ratios)), 4),
            "median": round(float(np.median(ratios)), 4),
            "max": round(float(np.max(ratios)), 4),
        },
        "charts": [str(dist_chart), str(res_chart)],
    }

    summary_json_path = output_dir / "eda_summary.json"
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sinh báo cáo và biểu đồ EDA từ dữ liệu đã làm sạch.")
    parser.add_argument("--processed-dir", type=Path, default=DATA_PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=EDA_ARTIFACTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = generate_eda_report(processed_dir=args.processed_dir, output_dir=args.output_dir)
    print("=== HOÀN TẤT PHÂN TÍCH EDA ===")
    print(f"Tổng ảnh sạch : {summary['total_clean_images']}")
    print(f"Số lớp có ảnh : {summary['num_classes_with_data']} / {len(CLASS_KEYS)}")
    print(f"Biểu đồ đã lưu tại: {args.output_dir}")


if __name__ == "__main__":
    main()
