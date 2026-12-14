# AGENTS.md — Hướng dẫn & Nguyên tắc Dự án Đồ án Tốt nghiệp (DATN_NDR)

## 1. Thông tin đề tài
- **Tên đề tài:** Xây dựng mô hình học sâu hỗ trợ phân biệt các loại rau phổ biến tại Việt Nam.
- **Mục tiêu:** Xây dựng hệ thống hoàn chỉnh từ thu thập/xử lý dữ liệu, huấn luyện & so sánh mô hình Deep Learning đến triển khai REST API (FastAPI), lưu trữ MySQL và giao diện Web (HTML/CSS/JS) hỗ trợ tải ảnh & chụp ảnh qua camera.
- **Phạm vi nhận diện (10–15 lớp dự kiến):** Rau muống, Rau cải xanh, Rau cải ngọt, Rau ngót, Rau mồng tơi, Rau dền, Rau xà lách, Bắp cải, Súp lơ, Rau cần, Rau đay, Rau diếp cá, Hành lá, Rau húng quế, Rau kinh giới *(có thể điều chỉnh theo dữ liệu thực tế ở Giai đoạn 2)*.

## 2. Kiến trúc & Công nghệ đã chốt
- **AI / Deep Learning:** Python 3.11+, **PyTorch** (CUDA hỗ trợ GPU NVIDIA GeForce MX350 2GB VRAM hoặc CPU/Colab), `torchvision`, OpenCV, Pillow, NumPy, Pandas, Matplotlib, Scikit-learn.
- **Mô hình cần huấn luyện & so sánh:**
  1. Baseline CNN (tự thiết kế làm mô hình đối chứng).
  2. MobileNetV2 hoặc MobileNetV3.
  3. EfficientNetB0.
  4. ResNet50.
  - Ưu tiên Transfer Learning + Fine-tuning, tối ưu chống Overfitting và tối ưu `batch_size`/AMP cho VRAM 2GB.
- **Backend:** Python + FastAPI + Uvicorn.
- **Database:** MySQL (Laragon) — bảng thông tin các loại rau `vegetables` và bảng lịch sử nhận diện `prediction_history`.
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (Upload file + Camera WebRTC + hiển thị kết quả, độ tin cậy, Top-3, thông tin rau & lịch sử).

## 3. Cấu trúc thư mục dự án
```text
DATN_NDR/
├── AGENTS.md                    # Quy tắc và bối cảnh dự án cho AI Agent
├── .gitignore                   # Loại trừ dữ liệu nặng, venv, model weights lớn, cache
├── data/
│   ├── raw/                     # Ảnh thô theo từng thư mục lớp
│   ├── processed/               # Tập train / val / test đã làm sạch
│   └── ood_samples/             # Ảnh ngoài phạm vi để kiểm thử ngưỡng từ chối
├── ai/
│   ├── configs/                 # Siêu tham số, đường dẫn, ngưỡng tin cậy
│   ├── datasets/                # Kiểm tra ảnh hỏng, loại trùng, chia tập dữ liệu
│   ├── models/                  # Định nghĩa Baseline CNN & Transfer Learning
│   └── notebooks/               # Notebook EDA, vẽ biểu đồ cho báo cáo
├── artifacts/                   # Trọng số mô hình tốt nhất, class_names.json, biểu đồ đánh giá
├── backend/
│   ├── app/
│   │   ├── api/                 # Endpoints (/predict, /vegetables, /history, /health)
│   │   ├── core/                # Cấu hình, kết nối DB, hằng số
│   │   ├── db/                  # ORM/SQL queries & seed data
│   │   ├── schemas/             # Pydantic schemas
│   │   └── services/            # Tiền xử lý, suy luận mô hình, lưu lịch sử
│   ├── sql/                     # schema.sql và seed_vegetables.sql
│   └── uploads/                 # Ảnh người dùng gửi lên phục vụ lịch sử
├── frontend/
│   ├── css/
│   └── js/
└── docs/                        # Tài liệu cài đặt, sử dụng, số liệu báo cáo
```

## 4. Nguyên tắc bắt buộc khi hỗ trợ lập trình
1. **Theo từng giai đoạn:** Chỉ triển khai **một giai đoạn tại một thời điểm**. Chỉ chuyển sang giai đoạn tiếp theo khi người dùng xác nhận đã hoàn thành giai đoạn hiện tại.
2. **Giải thích trước khi viết code:** Nêu rõ mục đích từng công việc trước khi tạo/sửa file; giải thích chức năng các đoạn code quan trọng.
3. **Code hoàn chỉnh & dễ hiểu:** Cung cấp code đầy đủ cho từng file khi triển khai, ưu tiên cấu trúc sạch, rõ ràng, phù hợp sinh viên làm đồ án tốt nghiệp.
4. **Hướng dẫn môi trường & kiểm thử:** Luôn kèm hướng dẫn cài đặt thư viện, lệnh chạy cụ thể và cách kiểm thử sau mỗi chức năng. Khi có lỗi, phân tích nguyên nhân và hướng dẫn sửa.
5. **Trung thực dữ liệu & kỹ thuật:**
   - **KHÔNG** tạo code giả (mock/fake model) hoặc dùng dữ liệu giả để tuyên bố mô hình đã hoạt động.
   - **KHÔNG** bỏ qua bước tiền xử lý dữ liệu, Data Augmentation, đánh giá (Accuracy, Precision, Recall, F1-score, Confusion Matrix) hay chống trùng lặp giữa Train và Test.
   - **KHÔNG** tự ý thay đổi công nghệ hoặc cấu trúc thư mục khi chưa trao đổi và giải thích với người dùng.
   - Phải có cơ chế kiểm tra định dạng/kích thước ảnh đầu vào và xử lý ảnh ngoài phạm vi / độ tin cậy thấp (Confidence Threshold).

## 5. Lộ trình 7 giai đoạn
- **Giai đoạn 1 (Đã hoàn thành thiết kế khung):** Phân tích yêu cầu, xác định phạm vi và thiết kế kiến trúc tổng thể.
- **Giai đoạn 2:** Thiết lập môi trường Python, chốt Framework/danh sách rau, xây dựng & chuẩn hóa pipeline dữ liệu (`train/val/test`, loại trùng lặp, EDA).
- **Giai đoạn 3:** Tiền xử lý, Data Augmentation & huấn luyện mô hình đối chứng (Baseline CNN).
- **Giai đoạn 4:** Huấn luyện Transfer Learning & Fine-tuning (MobileNet, EfficientNetB0, ResNet50), so sánh mô hình, đánh giá chi tiết, hiệu chỉnh ngưỡng tin cậy và xuất mô hình tốt nhất.
- **Giai đoạn 5:** Thiết kế & khởi tạo MySQL + xây dựng Backend REST API với FastAPI.
- **Giai đoạn 6:** Xây dựng Frontend Web (Upload + Camera + Kết quả + Lịch sử) và tích hợp End-to-End.
- **Giai đoạn 7:** Kiểm thử tổng thể, viết tài liệu hướng dẫn cài đặt/sử dụng và tổng hợp số liệu cho báo cáo đồ án tốt nghiệp.
