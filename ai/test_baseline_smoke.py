"""Unit test kiểm tra kiến trúc BaselineCNN, Data Augmentation và ánh xạ nhãn Dataset."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ai.datasets.pytorch_dataset import VegetableDataset, build_transforms
from ai.models.baseline_cnn import BaselineCNN, count_trainable_parameters


class TestBaselineStage3(unittest.TestCase):
    """Kiểm tra nhanh logic Giai đoạn 3 không cần dữ liệu thật."""

    def test_baseline_cnn_forward_shape(self) -> None:
        model = BaselineCNN(num_classes=15)
        self.assertGreater(count_trainable_parameters(model), 100_000)
        dummy_input = torch.randn(2, 3, 224, 224)
        out = model(dummy_input)
        self.assertEqual(out.shape, (2, 15))

    def test_transforms_and_consistent_class_mapping(self) -> None:
        train_tf, eval_tf = build_transforms(image_size=224)
        with tempfile.TemporaryDirectory() as tmp:
            val_dir = Path(tmp) / "val"
            (val_dir / "rau_muong").mkdir(parents=True)
            (val_dir / "bap_cai").mkdir(parents=True)

            arr = np.zeros((100, 100, 3), dtype=np.uint8)
            Image.fromarray(arr).save(val_dir / "bap_cai" / "sample.jpg")

            # Lớp 'rau_hung_que' không có trong val_dir nhưng chỉ số lớp vẫn phải giữ nguyên
            class_names = ["rau_muong", "rau_hung_que", "bap_cai"]
            ds = VegetableDataset(val_dir, class_names=class_names, transform=eval_tf)
            self.assertEqual(len(ds), 1)
            tensor_img, label = ds[0]
            self.assertEqual(tensor_img.shape, (3, 224, 224))
            self.assertEqual(label, 2)  # bap_cai đứng ở index 2

            # Kiểm tra train_tf không lỗi khi chạy trên PIL RGB
            with Image.open(val_dir / "bap_cai" / "sample.jpg") as img:
                aug_tensor = train_tf(img.convert("RGB"))
                self.assertEqual(aug_tensor.shape, (3, 224, 224))


if __name__ == "__main__":
    unittest.main()
