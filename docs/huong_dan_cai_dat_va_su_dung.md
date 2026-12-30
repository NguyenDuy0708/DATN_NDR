# Tài liệu Hướng dẫn Cài đặt & Sử dụng Hệ thống (DATN_NDR)

## 1. Yêu cầu môi trường
- **Hệ điều hành:** Windows 10/11 (hoặc Linux).
- **Python:** 3.11+.
- **GPU (khuyến nghị):** NVIDIA CUDA (đã cấu hình tối ưu cho NVIDIA GeForce MX350 2GB VRAM với `AMP` và `batch_size` 8–16). Vẫn chạy được trên CPU.
- **Database:** MySQL (Laragon).

---

## 2. Cài đặt môi trường Python

Tại thư mục gốc `C:\Users\84836\Documents\Laptrinh\DATN_NDR`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Cài PyTorch hỗ trợ CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Cài các thư viện còn lại
pip install -r requirements.txt
```

Kiểm tra nhanh PyTorch & CUDA:
```powershell
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

---

## 3. Quy trình chuẩn bị dữ liệu & Huấn luyện AI

1. **Thu thập ảnh:** Làm theo [docs/huong_dan_thu_thap_du_lieu.md](huong_dan_thu_thap_du_lieu.md), chép ảnh gốc vào 15 thư mục trong `data/raw/` và ảnh ngoài phạm vi vào `data/ood_samples/`.
2. **Làm sạch, loại trùng & chia tập:**
   ```powershell
   python -m ai.datasets.validate_and_dedup
   python -m ai.datasets.split_dataset
   python -m ai.datasets.eda_report
   ```
3. **Huấn luyện Baseline CNN (Giai đoạn 3):**
   ```powershell
   python -m ai.train_baseline --epochs 30 --batch-size 16 --num-workers 0
   ```
4. **Huấn luyện 3 mô hình Transfer Learning & Fine-tuning (Giai đoạn 4):**
   ```powershell
   python -m ai.train_transfer --model all --warmup-epochs 5 --finetune-epochs 20 --num-workers 0
   ```
5. **So sánh mô hình, hiệu chỉnh ngưỡng tin cậy & xuất mô hình tốt nhất:**
   ```powershell
   python -m ai.compare_and_export
   ```
   Sau bước này, mô hình tốt nhất được xuất vào `artifacts/best_model/` (`model.pth`, `class_names.json`, `inference_config.json`) và bảng/biểu đồ so sánh nằm tại `artifacts/comparison/`.

---

## 4. Cấu hình MySQL (Laragon) & Khởi tạo Database

1. Mở **Laragon** và nhấn **Start All** (đảm bảo dịch vụ MySQL chạy ở cổng `3306`).
2. Tạo file `backend/.env` từ mẫu `backend/.env.example`:
   ```powershell
   Copy-Item backend\.env.example backend\.env
   ```
3. Mở `backend/.env` và điền đúng mật khẩu MySQL (nếu `root` có đặt mật khẩu, điền vào `DB_PASSWORD=...`; nếu để trống mật khẩu mặc định của Laragon thì giữ `DB_PASSWORD=`).
4. Khởi tạo database `datn_ndr`, tạo bảng và nạp dữ liệu 15 loại rau:
   ```powershell
   python -m backend.app.db.init_db
   ```
   *(Hoặc có thể chạy trực tiếp 2 file `backend/sql/schema.sql` và `backend/sql/seed_vegetables.sql` trong HeidiSQL / phpMyAdmin).*

---

## 5. Chạy Web Server & Sử dụng Giao diện

1. Khởi động Backend + Frontend:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
   ```
2. Mở trình duyệt truy cập:
   - **Ứng dụng Web:** `http://127.0.0.1:8000`
   - **Tài liệu API (Swagger UI):** `http://127.0.0.1:8000/docs`
3. **Sử dụng trên giao diện:**
   - **Tải ảnh từ máy:** Kéo thả hoặc chọn file `.jpg/.png/.webp`, nhấn **Nhận diện loại rau**.
   - **Chụp bằng Camera:** Chuyển sang tab **Chụp bằng Camera**, cấp quyền camera, nhấn **Chụp ảnh** rồi nhấn **Nhận diện loại rau**.
   - Xem kết quả dự đoán, độ tin cậy, Top-3, thông tin dinh dưỡng/đặc điểm nhận biết và lịch sử lưu trong MySQL.
   - Nếu đưa ảnh mờ hoặc vật thể không phải rau (độ tin cậy dưới ngưỡng hoặc chênh lệch Top-1/Top-2 thấp), hệ thống sẽ hiển thị cảnh báo **"Không đủ tự tin / Ngoài phạm vi"**.

---

## 6. Xử lý lỗi thường gặp

- **`Access denied for user 'root'@'localhost'`:** Kiểm tra lại `DB_PASSWORD` trong `backend/.env` cho khớp mật khẩu MySQL trong Laragon.
- **`Can't connect to MySQL server`:** Đảm bảo dịch vụ MySQL trong Laragon đã được bật (`Start All`).
- **Camera không bật được trên trình duyệt:** Đảm bảo truy cập qua `http://127.0.0.1:8000` hoặc `http://localhost:8000` (trình duyệt chặn WebRTC trên HTTP không phải localhost) và đã cấp quyền Camera.
- **Tràn VRAM khi train trên MX350:** Giảm `--batch-size 8` hoặc dùng `--no-amp` / giảm số worker (`--num-workers 0`).
