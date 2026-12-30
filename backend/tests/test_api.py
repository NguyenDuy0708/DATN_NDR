"""Kiểm thử End-to-End các API FastAPI, Frontend static và kết nối MySQL."""

from pathlib import Path
import unittest

from fastapi.testclient import TestClient

from backend.app.core.config import PROJECT_ROOT, get_settings
from backend.app.main import app


class TestBackendEndToEnd(unittest.TestCase):
    """Kiểm thử luồng FastAPI + ModelInferenceService + MySQL + Frontend."""

    def test_frontend_health_predict_and_history_flow(self) -> None:
        settings = get_settings()
        sample_images = sorted((PROJECT_ROOT / "data" / "processed" / "test").rglob("*.jpg"))
        self.assertTrue(len(sample_images) > 0, "Cần có ít nhất 1 ảnh trong data/processed/test để kiểm thử.")
        sample_img_path = sample_images[0]

        with TestClient(app) as client:
            # 1. Trang chủ Frontend
            res_home = client.get("/")
            self.assertEqual(res_home.status_code, 200)
            self.assertIn("Nhận Diện Rau", res_home.text)

            # 2. Health check
            res_health = client.get("/api/v1/health")
            self.assertEqual(res_health.status_code, 200)
            health = res_health.json()
            self.assertTrue(health["model_loaded"])
            self.assertTrue(health["database_connected"], "MySQL (Laragon) phải đang chạy và kết nối được.")

            # 3. Danh mục 15 loại rau
            res_veg = client.get("/api/v1/vegetables")
            self.assertEqual(res_veg.status_code, 200)
            vegetables = res_veg.json()
            self.assertEqual(len(vegetables), 15)

            # 4. Kiểm tra từ chối file sai định dạng
            res_bad = client.post(
                "/api/v1/predict",
                files={"file": ("not_image.txt", b"hello world", "text/plain")},
                data={"source_type": "upload"},
            )
            self.assertEqual(res_bad.status_code, 400)

            # 5. Kiểm tra nhận diện ảnh thật & lưu lịch sử MySQL
            with sample_img_path.open("rb") as f:
                res_pred = client.post(
                    "/api/v1/predict",
                    files={"file": (sample_img_path.name, f, "image/jpeg")},
                    data={"source_type": "upload"},
                )
            self.assertEqual(res_pred.status_code, 200)
            pred = res_pred.json()
            self.assertIn(pred["status"], ("recognized", "uncertain"))
            self.assertEqual(len(pred["top_predictions"]), 3)
            self.assertIsNotNone(pred["history_id"])

            # 6. Kiểm tra file ảnh đã lưu phục vụ qua /uploads/...
            res_img = client.get(pred["image_url"])
            self.assertEqual(res_img.status_code, 200)

            # 7. Kiểm tra lịch sử và dọn dẹp bản ghi kiểm thử
            res_hist = client.get("/api/v1/history?limit=10")
            self.assertEqual(res_hist.status_code, 200)
            hist_ids = [item["id"] for item in res_hist.json()]
            self.assertIn(pred["history_id"], hist_ids)

            res_del = client.delete(f"/api/v1/history/{pred['history_id']}")
            self.assertEqual(res_del.status_code, 200)

            uploaded_file = Path(settings.upload_dir) / Path(pred["image_url"]).name
            if uploaded_file.exists():
                uploaded_file.unlink()

            # 8. Thông tin so sánh mô hình
            res_info = client.get("/api/v1/model-info")
            self.assertEqual(res_info.status_code, 200)
            info = res_info.json()
            self.assertTrue(bool(info["inference_config"]))
            self.assertTrue(len(info["comparison"]) >= 1)


if __name__ == "__main__":
    unittest.main()
