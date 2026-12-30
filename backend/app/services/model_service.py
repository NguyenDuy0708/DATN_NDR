"""Dịch vụ nạp mô hình PyTorch tốt nhất và thực hiện suy luận nhận diện ảnh rau."""

import json
from pathlib import Path
import time

from PIL import Image
import torch
from torchvision import transforms

from ai.configs.dataset_config import CLASS_MAP
from ai.models.transfer_models import create_model
from backend.app.core.config import Settings


class ModelInferenceService:
    """Singleton service giữ model trong RAM/VRAM để suy luận nhanh cho FastAPI."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model: torch.nn.Module | None = None
        self.device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name: str | None = None
        self.class_names: list[str] = []
        self.name_vi_map: dict[str, str] = {}
        self.image_size: int = 224
        self.confidence_threshold: float = 0.65
        self.min_margin: float = 0.10
        self.transform: transforms.Compose | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        """Nạp model.pth, class_names.json và inference_config.json từ artifacts/best_model."""
        model_dir = Path(self.settings.model_dir)
        ckpt_path = model_dir / "model.pth"
        classes_path = model_dir / "class_names.json"
        config_path = model_dir / "inference_config.json"

        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy trọng số mô hình tại '{ckpt_path}'. "
                "Hãy chạy Giai đoạn 4 (compare_and_export) trước khi khởi động Backend."
            )

        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as f:
                cfg = json.load(f)
            self.image_size = int(cfg.get("image_size", 224))
            mean = tuple(cfg.get("mean", mean))
            std = tuple(cfg.get("std", std))
            self.confidence_threshold = float(cfg.get("confidence_threshold", 0.65))
            self.min_margin = float(cfg.get("min_top1_top2_margin", 0.10))

        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model_name = str(checkpoint.get("model_name", "mobilenet_v2"))

        if classes_path.exists():
            with classes_path.open("r", encoding="utf-8") as f:
                classes_meta = json.load(f)
            self.class_names = [item["class_key"] for item in classes_meta]
            self.name_vi_map = {item["class_key"]: item["name_vi"] for item in classes_meta}
        else:
            self.class_names = list(checkpoint["class_names"])
            self.name_vi_map = {
                k: CLASS_MAP[k].name_vi if k in CLASS_MAP else k for k in self.class_names
            }

        model = create_model(
            model_name=self.model_name,
            num_classes=len(self.class_names),
            pretrained=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()
        self.model = model

        self.transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    @torch.no_grad()
    def predict(self, rgb_img: Image.Image, top_k: int = 3) -> dict:
        """Dự đoán loại rau từ ảnh RGB và kiểm tra ngưỡng tin cậy cho ảnh ngoài phạm vi."""
        if not self.is_loaded or self.model is None or self.transform is None:
            raise RuntimeError("Mô hình AI chưa được nạp vào bộ nhớ.")

        tensor = self.transform(rgb_img).unsqueeze(0).to(self.device)
        start_t = time.perf_counter()
        logits = self.model(tensor)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        probs = torch.softmax(logits, dim=1)[0].cpu()
        inference_ms = (time.perf_counter() - start_t) * 1000.0

        k = min(top_k, len(self.class_names))
        top_probs, top_indices = torch.topk(probs, k=k)
        top_predictions: list[dict] = []
        for prob_val, idx_val in zip(top_probs.tolist(), top_indices.tolist()):
            key = self.class_names[idx_val]
            top_predictions.append(
                {
                    "class_key": key,
                    "name_vi": self.name_vi_map.get(key, key),
                    "confidence": round(float(prob_val), 4),
                }
            )

        top1 = top_predictions[0]
        top2_conf = top_predictions[1]["confidence"] if len(top_predictions) > 1 else 0.0
        margin = top1["confidence"] - top2_conf

        is_confident = (
            top1["confidence"] >= self.confidence_threshold
            and margin >= self.min_margin
        )

        if is_confident:
            status = "recognized"
            predicted_class = top1["class_key"]
            predicted_name_vi = top1["name_vi"]
            message = f"Nhận diện thành công: {predicted_name_vi} ({top1['confidence']*100:.1f}%)."
        else:
            status = "uncertain"
            predicted_class = "unknown"
            predicted_name_vi = "Không xác định"
            message = (
                "Mô hình chưa đủ tự tin hoặc ảnh không thuộc danh sách các loại rau đã huấn luyện. "
                "Vui lòng chụp rõ lá/thân rau với ánh sáng tốt hơn."
            )

        return {
            "status": status,
            "is_confident": is_confident,
            "message": message,
            "predicted_class": predicted_class,
            "predicted_name_vi": predicted_name_vi,
            "confidence": top1["confidence"],
            "confidence_threshold": self.confidence_threshold,
            "top_predictions": top_predictions,
            "model_name": self.model_name or "unknown",
            "inference_time_ms": round(inference_ms, 2),
        }
