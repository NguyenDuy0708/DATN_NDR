"""Script khởi tạo 15 thư mục lớp rau trong data/raw/ theo cấu hình chuẩn."""

from pathlib import Path

from ai.configs.dataset_config import (
    DATA_OOD_DIR,
    DATA_RAW_DIR,
    VEGETABLE_CLASSES,
)


def init_raw_directories(raw_dir: Path = DATA_RAW_DIR, ood_dir: Path = DATA_OOD_DIR) -> list[Path]:
    """Tạo sẵn thư mục cho 15 lớp rau trong data/raw/ và thư mục data/ood_samples/."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    ood_dir.mkdir(parents=True, exist_ok=True)

    created_dirs: list[Path] = []
    for spec in VEGETABLE_CLASSES:
        class_dir = raw_dir / spec.class_key
        class_dir.mkdir(parents=True, exist_ok=True)
        created_dirs.append(class_dir)

    return created_dirs


def main() -> None:
    """Chạy khởi tạo thư mục và in bảng ánh xạ tên thư mục <-> tên tiếng Việt."""
    created_dirs = init_raw_directories()
    print(f"Đã khởi tạo {len(created_dirs)} thư mục lớp rau trong: {DATA_RAW_DIR}\n")
    print(f"{'STT':<4} {'Thư mục (class_key)':<18} {'Tên tiếng Việt':<18} {'Nhóm'}")
    print("-" * 62)
    for idx, spec in enumerate(VEGETABLE_CLASSES, start=1):
        print(f"{idx:<4} {spec.class_key:<18} {spec.name_vi:<18} {spec.group}")
    print(f"\nThư mục ảnh ngoài phạm vi (OOD): {DATA_OOD_DIR}")


if __name__ == "__main__":
    main()
