"""Unit test kiểm tra các mô hình Transfer Learning, cơ chế Freeze/Unfreeze và load checkpoint."""

import tempfile
import unittest
from pathlib import Path

import torch

from ai.evaluate import load_model_from_checkpoint
from ai.models.transfer_models import (
    SUPPORTED_MODELS,
    create_model,
    freeze_backbone,
    get_optimizer_param_groups,
    unfreeze_for_finetuning,
)


class TestStage4TransferModels(unittest.TestCase):
    """Kiểm tra khởi tạo và cơ chế Fine-tuning cho 4 kiến trúc mô hình."""

    def test_all_architectures_forward_and_freeze_unfreeze(self) -> None:
        x = torch.randn(2, 3, 224, 224)
        for model_name in SUPPORTED_MODELS:
            model = create_model(model_name, num_classes=15, pretrained=False)
            out = model(x)
            self.assertEqual(out.shape, (2, 15), msg=f"Output shape mismatch for {model_name}")

            if model_name != "baseline_cnn":
                freeze_backbone(model, model_name)
                trainable_warmup = sum(p.numel() for p in model.parameters() if p.requires_grad)
                total_params = sum(p.numel() for p in model.parameters())
                self.assertLess(trainable_warmup, total_params)
                self.assertGreater(trainable_warmup, 0)

                unfreeze_for_finetuning(model, model_name)
                trainable_ft = sum(p.numel() for p in model.parameters() if p.requires_grad)
                self.assertGreater(trainable_ft, trainable_warmup)

                groups = get_optimizer_param_groups(model, model_name, head_lr=3e-4, backbone_lr=1e-4)
                self.assertEqual(len(groups), 2)

    def test_checkpoint_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "best_model.pth"
            model = create_model("mobilenet_v2", num_classes=3, pretrained=False)
            torch.save(
                {
                    "model_name": "mobilenet_v2",
                    "model_state_dict": model.state_dict(),
                    "class_names": ["rau_muong", "bap_cai", "hanh_la"],
                    "image_size": 224,
                },
                ckpt_path,
            )
            loaded, ckpt = load_model_from_checkpoint(ckpt_path, device=torch.device("cpu"))
            self.assertEqual(ckpt["model_name"], "mobilenet_v2")
            out = loaded(torch.randn(1, 3, 224, 224))
            self.assertEqual(out.shape, (1, 3))


if __name__ == "__main__":
    unittest.main()
