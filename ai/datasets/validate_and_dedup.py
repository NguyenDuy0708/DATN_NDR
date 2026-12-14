"""Kiểm tra chất lượng ảnh thô, phát hiện ảnh hỏng, loại trùng lặp và gom cụm gần giống."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ai.configs.dataset_config import (
    ALLOWED_IMAGE_EXTENSIONS,
    CLASS_KEYS,
    CLASS_MAP,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DHASH_SIZE,
    MAX_FILE_SIZE_BYTES,
    MIN_FILE_SIZE_BYTES,
    MIN_IMAGE_HEIGHT,
    MIN_IMAGE_WIDTH,
    NEAR_DUPLICATE_HAMMING_THRESHOLD,
)


@dataclass
class ValidImageRecord:
    """Thông tin một ảnh hợp lệ sau bước kiểm tra và loại trùng chính xác."""

    image_path: str
    class_key: str
    width: int
    height: int
    aspect_ratio: float
    md5: str
    dhash: int
    cluster_id: str
    file_size_bytes: int


class UnionFind:
    """Cấu trúc Disjoint Set để gom các ảnh gần giống vào cùng một cụm."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            self.parent[root_b] = root_a


def compute_md5(file_path: Path) -> str:
    """Tính mã băm MD5 của file để phát hiện ảnh trùng lặp hoàn toàn."""
    hasher = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = DHASH_SIZE) -> int:
    """Tính Difference Hash (64-bit) để phát hiện ảnh chụp liên tiếp / gần giống."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]

    hash_value = 0
    for bit in diff.flatten():
        hash_value = (hash_value << 1) | int(bit)
    return hash_value


def validate_single_image(file_path: Path) -> tuple[bool, str, tuple[int, int, int] | None]:
    """Kiểm tra định dạng, dung lượng, tính toàn vẹn và kích thước tối thiểu của ảnh."""
    if file_path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        return False, f"Định dạng không hỗ trợ ({file_path.suffix})", None

    file_size = file_path.stat().st_size
    if file_size < MIN_FILE_SIZE_BYTES:
        return False, f"Dung lượng quá nhỏ ({file_size} bytes)", None
    if file_size > MAX_FILE_SIZE_BYTES:
        return False, f"Dung lượng vượt ngưỡng ({file_size} bytes)", None

    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            transposed = ImageOps.exif_transpose(img).convert("RGB")
            width, height = transposed.size
            if width < MIN_IMAGE_WIDTH or height < MIN_IMAGE_HEIGHT:
                return (
                    False,
                    f"Kích thước quá nhỏ ({width}x{height} < {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT})",
                    None,
                )
            dhash = compute_dhash(transposed)
            return True, "ok", (width, height, dhash)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, f"Ảnh lỗi hoặc không thể giải mã ({exc})", None


def cluster_near_duplicates(
    records: list[ValidImageRecord],
    hamming_threshold: int = NEAR_DUPLICATE_HAMMING_THRESHOLD,
) -> dict[str, int]:
    """Gom cụm ảnh gần giống trong từng lớp để chống rò rỉ dữ liệu khi chia tập."""
    by_class: dict[str, list[ValidImageRecord]] = defaultdict(list)
    for rec in records:
        by_class[rec.class_key].append(rec)

    cluster_counts: dict[str, int] = {}
    for class_key, class_records in by_class.items():
        n = len(class_records)
        uf = UnionFind(n)
        for i in range(n):
            h_i = class_records[i].dhash
            for j in range(i + 1, n):
                if (h_i ^ class_records[j].dhash).bit_count() <= hamming_threshold:
                    uf.union(i, j)

        root_to_cluster_idx: dict[int, int] = {}
        for i, rec in enumerate(class_records):
            root = uf.find(i)
            if root not in root_to_cluster_idx:
                root_to_cluster_idx[root] = len(root_to_cluster_idx)
            rec.cluster_id = f"{class_key}_c{root_to_cluster_idx[root]:05d}"

        cluster_counts[class_key] = len(root_to_cluster_idx)

    return cluster_counts


def run_validation_and_dedup(
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    hamming_threshold: int = NEAR_DUPLICATE_HAMMING_THRESHOLD,
) -> dict:
    """Quét data/raw, lọc ảnh hỏng/trùng lặp, gom cụm dHash và lưu manifest sạch."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    if not raw_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu thô: {raw_dir}")

    unexpected_dirs = [
        p.name for p in raw_dir.iterdir() if p.is_dir() and p.name not in CLASS_MAP
    ]

    rejected_files: list[dict[str, str]] = []
    exact_duplicates_same_class: list[dict[str, str]] = []
    cross_class_conflicts: list[dict[str, str]] = []

    seen_md5: dict[str, tuple[str, str]] = {}  # md5 -> (class_key, relative_path)
    valid_records: list[ValidImageRecord] = []
    raw_counts: dict[str, int] = {k: 0 for k in CLASS_KEYS}

    for class_key in CLASS_KEYS:
        class_dir = raw_dir / class_key
        if not class_dir.exists():
            continue

        files = sorted(
            p for p in class_dir.rglob("*") if p.is_file() and p.name != ".gitkeep"
        )
        raw_counts[class_key] = len(files)

        for file_path in files:
            rel_path = file_path.relative_to(raw_dir).as_posix()
            is_valid, reason, meta = validate_single_image(file_path)
            if not is_valid or meta is None:
                rejected_files.append({"path": rel_path, "class_key": class_key, "reason": reason})
                continue

            md5 = compute_md5(file_path)
            if md5 in seen_md5:
                first_class, first_path = seen_md5[md5]
                if first_class == class_key:
                    exact_duplicates_same_class.append(
                        {"duplicate_path": rel_path, "kept_path": first_path, "class_key": class_key}
                    )
                else:
                    cross_class_conflicts.append(
                        {
                            "path_a": first_path,
                            "class_a": first_class,
                            "path_b": rel_path,
                            "class_b": class_key,
                            "md5": md5,
                        }
                    )
                continue

            seen_md5[md5] = (class_key, rel_path)
            width, height, dhash = meta
            valid_records.append(
                ValidImageRecord(
                    image_path=rel_path,
                    class_key=class_key,
                    width=width,
                    height=height,
                    aspect_ratio=round(width / height, 4),
                    md5=md5,
                    dhash=dhash,
                    cluster_id="",
                    file_size_bytes=file_path.stat().st_size,
                )
            )

    cluster_counts = cluster_near_duplicates(valid_records, hamming_threshold=hamming_threshold)

    manifest_path = processed_dir / "clean_manifest.csv"
    fieldnames = [
        "image_path",
        "class_key",
        "width",
        "height",
        "aspect_ratio",
        "md5",
        "dhash",
        "cluster_id",
        "file_size_bytes",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in valid_records:
            row = asdict(rec)
            row["dhash"] = f"{rec.dhash:016x}"
            writer.writerow(row)

    valid_counts: dict[str, int] = {k: 0 for k in CLASS_KEYS}
    for rec in valid_records:
        valid_counts[rec.class_key] += 1

    report = {
        "raw_total": sum(raw_counts.values()),
        "valid_total": len(valid_records),
        "rejected_total": len(rejected_files),
        "exact_duplicates_same_class_total": len(exact_duplicates_same_class),
        "cross_class_conflicts_total": len(cross_class_conflicts),
        "unexpected_directories": unexpected_dirs,
        "per_class": {
            k: {
                "name_vi": CLASS_MAP[k].name_vi,
                "raw_files": raw_counts[k],
                "valid_files": valid_counts[k],
                "near_duplicate_clusters": cluster_counts.get(k, 0),
            }
            for k in CLASS_KEYS
        },
        "rejected_files": rejected_files,
        "exact_duplicates_same_class": exact_duplicates_same_class,
        "cross_class_conflicts": cross_class_conflicts,
    }

    report_path = processed_dir / "data_quality_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return report


def print_summary(report: dict) -> None:
    """In bảng tóm tắt chất lượng dữ liệu ra màn hình console."""
    print("=== BÁO CÁO KIỂM TRA & LÀM SẠCH DỮ LIỆU ===")
    print(f"Tổng file thô quét được        : {report['raw_total']}")
    print(f"Tổng ảnh hợp lệ (sau lọc trùng): {report['valid_total']}")
    print(f"Ảnh bị loại (hỏng/sai định dạng): {report['rejected_total']}")
    print(f"Ảnh trùng MD5 cùng lớp đã bỏ   : {report['exact_duplicates_same_class_total']}")
    print(f"Xung đột trùng MD5 khác lớp    : {report['cross_class_conflicts_total']}")

    if report["unexpected_directories"]:
        print(f"[Cảnh báo] Thư mục lạ trong data/raw/: {report['unexpected_directories']}")

    print("\nChi tiết theo 15 lớp rau:")
    print(f"{'Lớp (class_key)':<18} {'Tên rau':<16} {'Ảnh thô':>8} {'Hợp lệ':>8} {'Số cụm dHash':>14}")
    print("-" * 68)
    for class_key, stats in report["per_class"].items():
        print(
            f"{class_key:<18} {stats['name_vi']:<16} "
            f"{stats['raw_files']:>8} {stats['valid_files']:>8} {stats['near_duplicate_clusters']:>14}"
        )

    if report["raw_total"] == 0:
        print(
            "\n[Gợi ý] Hiện chưa có ảnh nào trong data/raw/. "
            "Hãy xem docs/huong_dan_thu_thap_du_lieu.md để bắt đầu thu thập ảnh."
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm tra ảnh hỏng, loại trùng lặp và gom cụm ảnh gần giống trong data/raw/."
    )
    parser.add_argument(
        "--hamming-threshold",
        type=int,
        default=NEAR_DUPLICATE_HAMMING_THRESHOLD,
        help=f"Ngưỡng khoảng cách Hamming của dHash để gom cụm ảnh gần giống (mặc định: {NEAR_DUPLICATE_HAMMING_THRESHOLD}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_validation_and_dedup(hamming_threshold=args.hamming_threshold)
    print_summary(report)


if __name__ == "__main__":
    main()
