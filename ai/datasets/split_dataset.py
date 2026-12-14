"""Chia dữ liệu sạch thành tập train / val / test theo cụm để chống rò rỉ dữ liệu."""

import argparse
import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from ai.configs.dataset_config import (
    CLASS_KEYS,
    CLASS_MAP,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RANDOM_SEED,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)

SPLITS: tuple[str, str, str] = ("train", "val", "test")


def assign_clusters_to_splits(
    clusters: list[tuple[str, list[dict[str, str]]]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[dict[str, str]]]:
    """Phân bổ nguyên cụm ảnh vào train/val/test theo tỉ lệ mục tiêu."""
    rng = random.Random(seed)
    shuffled = list(clusters)
    rng.shuffle(shuffled)

    total_images = sum(len(items) for _, items in shuffled)
    targets = {
        "train": total_images * train_ratio,
        "val": total_images * val_ratio,
        "test": total_images * test_ratio,
    }
    assigned: dict[str, list[dict[str, str]]] = {s: [] for s in SPLITS}

    # Nếu có >= 3 cụm, đảm bảo mỗi tập val và test có ít nhất 1 cụm trước khi cân bằng tỉ lệ
    remaining = list(shuffled)
    if len(remaining) >= 3:
        # Ưu tiên lấy cụm nhỏ hơn cho val/test nếu tổng ít
        remaining.sort(key=lambda item: len(item[1]))
        assigned["test"].extend(remaining.pop(0)[1])
        assigned["val"].extend(remaining.pop(0)[1])
        rng.shuffle(remaining)

    for _, items in remaining:
        # Chọn tập đang thiếu tỉ lệ nhiều nhất so với mục tiêu
        best_split = max(
            SPLITS,
            key=lambda s: (targets[s] - len(assigned[s])) / max(targets[s], 1.0),
        )
        assigned[best_split].extend(items)

    return assigned


def verify_no_leakage(split_rows: dict[str, list[dict[str, str]]]) -> None:
    """Kiểm tra chéo để chắc chắn MD5 và cluster_id không bị trùng giữa các tập."""
    md5_sets = {s: {r["md5"] for r in rows} for s, rows in split_rows.items()}
    cluster_sets = {s: {r["cluster_id"] for r in rows} for s, rows in split_rows.items()}

    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for a, b in pairs:
        md5_overlap = md5_sets[a] & md5_sets[b]
        cluster_overlap = cluster_sets[a] & cluster_sets[b]
        if md5_overlap:
            raise AssertionError(f"Phát hiện trùng MD5 giữa {a} và {b}: {len(md5_overlap)} ảnh")
        if cluster_overlap:
            raise AssertionError(
                f"Phát hiện trùng cụm dHash giữa {a} và {b}: {len(cluster_overlap)} cụm"
            )


def export_standardized_image(src_path: Path, dst_path: Path) -> None:
    """Chuẩn hóa hướng EXIF, chuyển về RGB và lưu dưới dạng JPEG sạch."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        rgb_img = ImageOps.exif_transpose(img).convert("RGB")
        rgb_img.save(dst_path, format="JPEG", quality=95)


def run_split_dataset(
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = RANDOM_SEED,
    clean_existing: bool = True,
) -> dict[str, dict[str, int]]:
    """Đọc clean_manifest.csv và chia dữ liệu ra data/processed/{train,val,test}."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Tổng tỉ lệ train_ratio + val_ratio + test_ratio phải bằng 1.0")

    manifest_path = processed_dir / "clean_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Chưa tìm thấy {manifest_path}. Hãy chạy 'python -m ai.datasets.validate_and_dedup' trước."
        )

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(
            "clean_manifest.csv đang rỗng (chưa có ảnh hợp lệ nào trong data/raw/). "
            "Hãy thêm ảnh trước khi chia tập dữ liệu."
        )

    if clean_existing:
        for split_name in SPLITS:
            split_dir = processed_dir / split_name
            if split_dir.exists():
                shutil.rmtree(split_dir)

    by_class_cluster: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        by_class_cluster[row["class_key"]][row["cluster_id"]].append(row)

    split_rows: dict[str, list[dict[str, str]]] = {s: [] for s in SPLITS}
    summary: dict[str, dict[str, int]] = {}
    exported_records: list[dict[str, str]] = []

    for class_key in CLASS_KEYS:
        clusters_dict = by_class_cluster.get(class_key, {})
        clusters = list(clusters_dict.items())
        if not clusters:
            summary[class_key] = {"train": 0, "val": 0, "test": 0, "total": 0}
            continue

        assigned = assign_clusters_to_splits(
            clusters=clusters,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )

        summary[class_key] = {
            "train": len(assigned["train"]),
            "val": len(assigned["val"]),
            "test": len(assigned["test"]),
            "total": sum(len(assigned[s]) for s in SPLITS),
        }

        for split_name in SPLITS:
            split_rows[split_name].extend(assigned[split_name])
            for idx, item in enumerate(assigned[split_name], start=1):
                src_path = raw_dir / item["image_path"]
                dst_rel = Path(split_name) / class_key / f"{class_key}_{idx:05d}.jpg"
                dst_path = processed_dir / dst_rel
                export_standardized_image(src_path, dst_path)
                exported_records.append(
                    {
                        "split": split_name,
                        "class_key": class_key,
                        "source_path": item["image_path"],
                        "processed_path": dst_rel.as_posix(),
                        "md5": item["md5"],
                        "cluster_id": item["cluster_id"],
                    }
                )

    verify_no_leakage(split_rows)

    split_manifest_path = processed_dir / "split_manifest.csv"
    with split_manifest_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["split", "class_key", "source_path", "processed_path", "md5", "cluster_id"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(exported_records)

    summary_path = processed_dir / "split_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["class_key", "name_vi", "train", "val", "test", "total"]
        )
        writer.writeheader()
        for class_key in CLASS_KEYS:
            stats = summary[class_key]
            writer.writerow(
                {
                    "class_key": class_key,
                    "name_vi": CLASS_MAP[class_key].name_vi,
                    **stats,
                }
            )

    return summary


def print_split_summary(summary: dict[str, dict[str, int]]) -> None:
    """In bảng thống kê số ảnh train/val/test sau khi chia."""
    print("=== KẾT QUẢ CHIA TẬP DỮ LIỆU (CHỐNG RÒ RỈ THEO CỤM) ===")
    print(f"{'Lớp (class_key)':<18} {'Tên rau':<16} {'Train':>7} {'Val':>7} {'Test':>7} {'Tổng':>7}")
    print("-" * 66)
    totals = {"train": 0, "val": 0, "test": 0, "total": 0}
    for class_key in CLASS_KEYS:
        stats = summary[class_key]
        for k in totals:
            totals[k] += stats[k]
        print(
            f"{class_key:<18} {CLASS_MAP[class_key].name_vi:<16} "
            f"{stats['train']:>7} {stats['val']:>7} {stats['test']:>7} {stats['total']:>7}"
        )
    print("-" * 66)
    print(
        f"{'TỔNG CỘNG':<35} {totals['train']:>7} {totals['val']:>7} {totals['test']:>7} {totals['total']:>7}"
    )
    print("\nĐã xác minh: 0 trùng lặp MD5 và 0 trùng lặp cụm dHash giữa train / val / test.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chia clean_manifest.csv thành train/val/test theo cụm chống rò rỉ dữ liệu."
    )
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--test-ratio", type=float, default=TEST_RATIO)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_split_dataset(
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print_split_summary(summary)


if __name__ == "__main__":
    main()
