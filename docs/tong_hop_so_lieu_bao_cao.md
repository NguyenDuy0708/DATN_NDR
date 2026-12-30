# Tổng hợp Kết quả & Số liệu cho Báo cáo Đồ án Tốt nghiệp (DATN_NDR)

> **Lưu ý trung thực dữ liệu:** Các số liệu dưới đây được ghi nhận từ lần chạy kiểm thử kỹ thuật trên **tập ảnh khởi đầu hiện có trong workspace** (`10/15` lớp rau, tổng `46` ảnh sạch: `28` Train / `9` Val / `9` Test, `0` ảnh OOD). Khi bạn bổ sung đủ dữ liệu `300–500` ảnh/lớp cho đủ **15 lớp** và `50–100` ảnh OOD rồi chạy lại toàn bộ pipeline, bảng số liệu cuối cùng sẽ được cập nhật tự động trong `artifacts/comparison/model_comparison.csv`.

---

## 1. Kiến trúc & Phương pháp đã triển khai
- **Làm sạch & Chống rò rỉ dữ liệu:** Lọc ảnh lỗi định dạng/kích thước nhỏ (`< 64x64`), loại trùng chính xác bằng **MD5**, gom cụm ảnh chụp gần giống bằng **dHash 64-bit (Hamming <= 4)** với **Union-Find**, chia tập theo cụm (`70% Train / 15% Val / 15% Test`) và xác minh `0` trùng lặp giữa Train và Test.
- **Tiền xử lý & Data Augmentation:** Chuẩn hóa hướng EXIF, chuyển RGB `224x224`, chuẩn hóa ImageNet; tập Train áp dụng `RandomResizedCrop`, lật ngang/dọc, xoay `±25°`, `ColorJitter` (`hue=0.05`).
- **Chiến lược huấn luyện:**
  - **Baseline CNN:** Mạng 4 khối tích chập (`3→32→64→128→256`, `BatchNorm2d`, `Dropout2d`, `AdaptiveAvgPool2d`) làm mô hình đối chứng (`1,207,402` tham số cho 10 lớp).
  - **Transfer Learning 2 pha:**
    - *Pha 1 (Warm-up):* Đóng băng Backbone, huấn luyện Classifier Head (`lr=1e-3`).
    - *Pha 2 (Fine-tuning):* Mở khóa ~35% các tầng sâu của Backbone (`lr=1e-4` cho backbone, `3e-4` cho head), kết hợp `AdamW`, `Label Smoothing = 0.05`, `ReduceLROnPlateau`, `AMP` và `Early Stopping`.

---

## 2. Kết quả thực nghiệm trên tập dữ liệu khởi đầu (10 lớp, 9 ảnh Test)

*(Chạy trên GPU NVIDIA GeForce MX350 2GB VRAM, PyTorch 2.6.0+cu124, AMP=True; Baseline CNN 3 epoch, Transfer Learning 3 epoch warm-up + 6 epoch fine-tune)*

| Mô hình | Test Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Latency (ms/ảnh) | Kích thước (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `efficientnet_b0` | **33.33%** | **25.00%** | **33.33%** | **26.67%** | **6.03 ms** | 15.62 MB |
| `mobilenet_v2` | 33.33% | 20.37% | 33.33% | 24.07% | 6.17 ms | 8.77 MB |
| `resnet50` | 33.33% | 12.04% | 33.33% | 17.41% | 19.05 ms | 90.06 MB |
| `baseline_cnn` | 11.11% | 1.39% | 11.11% | 2.47% | 24.93 ms | 4.63 MB |

- **Mô hình được chọn tự động vào `artifacts/best_model/`:** `efficientnet_b0` (F1-Macro cao nhất và tốc độ suy luận nhanh nhất trong lần chạy thử nghiệm).
- **Ngưỡng tin cậy mặc định an toàn:** `confidence_threshold = 0.65`, `min_top1_top2_margin = 0.10` *(cần bổ sung ảnh vào `data/ood_samples/` và chạy lại `ai.compare_and_export` để hiệu chỉnh ngưỡng theo dữ liệu thực tế)*.

---

## 3. Các biểu đồ & file số liệu phục vụ chèn vào báo cáo
- Phân bố dữ liệu & kích thước ảnh (sau khi chạy `eda_report`): `artifacts/eda/class_distribution.png`, `artifacts/eda/image_resolution_distribution.png`.
- Minh họa Data Augmentation: `artifacts/baseline_cnn/augmentation_preview.png`.
- Đường cong học tập (Learning Curves) của 4 mô hình: `artifacts/<ten_mo_hinh>/learning_curves.png`.
- Ma trận nhầm lẫn (Confusion Matrix) của 4 mô hình: `artifacts/<ten_mo_hinh>/confusion_matrix_test.png`.
- Biểu đồ & bảng so sánh tổng hợp: `artifacts/comparison/model_comparison.png`, `artifacts/comparison/model_comparison.csv`.
