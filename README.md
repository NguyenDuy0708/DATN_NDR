# Nhận Diện Các Loại Rau Phổ Biến Tại Việt Nam Bằng Deep Learning (DATN_NDR)

Hệ thống End-to-End từ thu thập/làm sạch dữ liệu, huấn luyện và so sánh các mô hình Deep Learning (**Baseline CNN, MobileNetV2, EfficientNetB0, ResNet50**) bằng **PyTorch**, đến triển khai **REST API (FastAPI)**, lưu trữ **MySQL (Laragon)** và giao diện Web (**HTML/CSS/JS** hỗ trợ Upload & Camera WebRTC).

## 1. Phạm vi 15 loại rau hỗ trợ
`rau_muong` (Rau muống), `rau_cai_xanh` (Rau cải xanh), `rau_cai_ngot` (Rau cải ngọt), `rau_ngot` (Rau ngót), `rau_mong_toi` (Rau mồng tơi), `rau_den` (Rau dền), `rau_xa_lach` (Rau xà lách), `bap_cai` (Bắp cải), `sup_lo` (Súp lơ), `rau_can` (Rau cần), `rau_day` (Rau đay), `rau_diep_ca` (Rau diếp cá), `hanh_la` (Hành lá), `rau_hung_que` (Rau húng quế), `rau_kinh_gioi` (Rau kinh giới).

## 2. Cấu trúc dự án
```text
DATN_NDR/
├── ai/
│   ├── configs/             # Cấu hình dataset (15 lớp) & siêu tham số train
│   ├── datasets/            # Làm sạch, loại trùng MD5/dHash, chia train/val/test, EDA, PyTorch Dataset
│   ├── models/              # BaselineCNN & Transfer Learning (MobileNetV2, EfficientNetB0, ResNet50)
│   ├── train_baseline.py    # Huấn luyện mô hình đối chứng Baseline CNN
│   ├── train_transfer.py    # Huấn luyện Transfer Learning 2 pha (Warm-up + Fine-tuning)
│   ├── evaluate.py          # Đánh giá Accuracy, Precision, Recall, F1, Confusion Matrix
│   └── compare_and_export.py # So sánh mô hình, hiệu chỉnh ngưỡng tin cậy & xuất artifacts/best_model
├── artifacts/               # Kết quả train, biểu đồ EDA, bảng so sánh và best_model
├── backend/
│   ├── app/                 # FastAPI app, SQLAlchemy MySQL models, services, API routes
│   ├── sql/                 # schema.sql và seed_vegetables.sql
│   ├── tests/               # Kiểm thử End-to-End FastAPI
│   └── uploads/             # Ảnh lưu từ người dùng phục vụ lịch sử
├── data/
│   ├── raw/                 # Ảnh thô theo 15 thư mục lớp
│   ├── processed/           # Tập train / val / test đã làm sạch
│   └── ood_samples/         # Ảnh ngoài phạm vi kiểm thử ngưỡng từ chối
├── docs/                    # Tài liệu thu thập dữ liệu, cài đặt/sử dụng & số liệu báo cáo
└── frontend/                # Giao diện Web (index.html, css/style.css, js/app.js)
```

## 3. Chạy nhanh hệ thống

Xem hướng dẫn đầy đủ tại [docs/huong_dan_cai_dat_va_su_dung.md](docs/huong_dan_cai_dat_va_su_dung.md).

```powershell
# Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1

# 1. Pipeline dữ liệu (Giai đoạn 2)
python -m ai.datasets.validate_and_dedup
python -m ai.datasets.split_dataset
python -m ai.datasets.eda_report

# 2. Huấn luyện & so sánh các mô hình (Giai đoạn 3 & 4)
python -m ai.train_baseline --epochs 30 --num-workers 0
python -m ai.train_transfer --model all --warmup-epochs 5 --finetune-epochs 20 --num-workers 0
python -m ai.compare_and_export

# 3. Khởi tạo MySQL & chạy Web Server (Giai đoạn 5 & 6)
python -m backend.app.db.init_db
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
Truy cập ứng dụng tại `http://127.0.0.1:8000` và tài liệu Swagger API tại `http://127.0.0.1:8000/docs`.
