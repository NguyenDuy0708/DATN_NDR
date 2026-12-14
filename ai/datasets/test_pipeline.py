"""Unit test kiểm tra logic làm sạch, loại trùng lặp, chia tập và EDA trên thư mục tạm."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ai.configs.dataset_config import CLASS_KEYS
from ai.datasets.eda_report import generate_eda_report
from ai.datasets.init_raw_folders import init_raw_directories
from ai.datasets.split_dataset import run_split_dataset
from ai.datasets.validate_and_dedup import run_validation_and_dedup


def _create_pattern_image(path: Path, seed: int, size: tuple[int, int] = (128, 128)) -> None:
    """Tạo ảnh kiểm thử có họa tiết khác biệt để kiểm tra dHash và MD5."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=95)


class TestDataPipeline(unittest.TestCase):
    """Kiểm thử toàn bộ logic pipeline dữ liệu Giai đoạn 2 trong thư mục tạm."""

    def test_validate_dedup_split_and_eda(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            ood_dir = tmp_path / "ood"
            processed_dir = tmp_path / "processed"
            eda_dir = tmp_path / "eda"

            init_raw_directories(raw_dir=raw_dir, ood_dir=ood_dir)
            for class_key in CLASS_KEYS:
                self.assertTrue((raw_dir / class_key).is_dir())

            # Tạo 6 ảnh phân biệt + 1 ảnh trùng MD5 + 1 ảnh hỏng cho 2 lớp đầu
            for class_idx, class_key in enumerate(CLASS_KEYS[:2]):
                class_dir = raw_dir / class_key
                for img_idx in range(6):
                    _create_pattern_image(
                        class_dir / f"img_{img_idx}.jpg",
                        seed=class_idx * 100 + img_idx,
                    )
                # Tạo 1 ảnh trùng lặp hoàn toàn (copy byte-for-byte)
                dup_bytes = (class_dir / "img_0.jpg").read_bytes()
                (class_dir / "img_0_copy.jpg").write_bytes(dup_bytes)

                # Tạo 1 file ảnh hỏng (rác)
                (class_dir / "corrupt.jpg").write_bytes(b"not_an_image_at_all" * 100)

            report = run_validation_and_dedup(raw_dir=raw_dir, processed_dir=processed_dir)
            self.assertEqual(report["raw_total"], 16)
            self.assertEqual(report["valid_total"], 12)
            self.assertEqual(report["rejected_total"], 2)
            self.assertEqual(report["exact_duplicates_same_class_total"], 2)

            summary = run_split_dataset(
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                clean_existing=True,
            )
            for class_key in CLASS_KEYS[:2]:
                self.assertEqual(summary[class_key]["total"], 6)
                self.assertGreaterEqual(summary[class_key]["train"], 1)
                self.assertGreaterEqual(summary[class_key]["val"], 1)
                self.assertGreaterEqual(summary[class_key]["test"], 1)

            eda_summary = generate_eda_report(processed_dir=processed_dir, output_dir=eda_dir)
            self.assertEqual(eda_summary["total_clean_images"], 12)
            self.assertTrue((eda_dir / "class_distribution.png").exists())
            self.assertTrue((eda_dir / "image_resolution_distribution.png").exists())
            self.assertTrue((eda_dir / "eda_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
