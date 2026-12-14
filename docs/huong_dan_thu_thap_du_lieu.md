# Hướng dẫn Quy trình Thu thập & Chụp ảnh Dữ liệu Rau Việt Nam (Giai đoạn 2)

Tài liệu này hướng dẫn cách thu thập, đặt tên, sắp xếp và kiểm soát chất lượng ảnh cho **15 lớp rau** để mô hình Deep Learning học được đặc trưng thực sự và đạt kết quả trung thực khi bảo vệ đồ án tốt nghiệp.

---

## 1. Cấu trúc thư mục chứa ảnh thu thập

Đặt toàn bộ ảnh gốc vào đúng thư mục con tương ứng trong `data/raw/`:

| STT | Tên thư mục (`class_key`) | Tên loại rau | Điểm đặc trưng cần chụp rõ |
| :--- | :--- | :--- | :--- |
| 1 | `rau_muong` | Rau muống | Thân rỗng/ống, lá thon dài hình mũi tên/tim |
| 2 | `rau_cai_xanh` | Rau cải xanh | Lá xanh đậm, mép có răng cưa/khía nhăn, cuống lá |
| 3 | `rau_cai_ngot` | Rau cải ngọt | Lá xanh mướt, trơn/ít răng cưa, cuống tròn |
| 4 | `rau_ngot` | Rau ngót | Cành nhỏ dài có nhiều lá bầu dục mọc so le 2 bên |
| 5 | `rau_mong_toi` | Rau mồng tơi | Lá dày bóng, hình tim tròn, thân mập màu xanh/tím |
| 6 | `rau_den` | Rau dền | Lá bầu dục đầu hơi nhọn, dền đỏ (tím hồng) & dền xanh |
| 7 | `rau_xa_lach` | Rau xà lách | Lá xoăn/mềm, xanh non, xếp tán hoặc cuộn |
| 8 | `bap_cai` | Bắp cải | Nguyên búp tròn/dẹt, lá cuộn chặt, hoặc bắp cải cắt đôi |
| 9 | `sup_lo` | Súp lơ | Súp lơ trắng & xanh (bông cải), chụp rõ phần hoa/cụm |
| 10 | `rau_can` | Rau cần | Cần ta (thân đốt rỗng, lá xẻ) / cần tây (bẹ to, lá răng cưa) |
| 11 | `rau_day` | Rau đay | Lá thuôn dài nhọn đầu, mép răng cưa mịn, có nhớt khi vò |
| 12 | `rau_diep_ca` | Rau diếp cá | Lá hình tim đầu nhọn, mặt dưới hơi tía, thân bò |
| 13 | `hanh_la` | Hành lá | Lá ống dài màu xanh, gốc trắng có rễ |
| 14 | `rau_hung_que` | Rau húng quế | Lá trơn bóng, xanh đậm, ngọn hoa nhỏ, thân hơi tím |
| 15 | `rau_kinh_gioi` | Rau kinh giới | Lá nhám có lông mịn, mép răng cưa rõ, mặt dưới nhạt hơn |

> **Lưu ý đặc biệt với các cặp dễ nhầm:**  
> - `rau_cai_xanh` vs `rau_cai_ngot`  
> - `rau_hung_que` vs `rau_kinh_gioi`  
> - `rau_day` vs `rau_mong_toi` / `rau_den`  
> Hãy ưu tiên chụp thêm **ảnh cận cảnh bề mặt lá, mép lá và cuống lá** cho các cặp này!

---

## 2. Mục tiêu số lượng & Đa dạng hóa ảnh

- **Mục tiêu tối thiểu:** **300–500 ảnh gốc / lớp** (tổng ~4.500–7.500 ảnh cho 15 lớp).  
  *(Nếu giai đoạn thử nghiệm ban đầu chưa đủ, có thể bắt đầu test pipeline từ 100–150 ảnh/lớp nhưng cần bổ sung đủ trước khi chốt mô hình báo cáo).*
- **Tỷ lệ nguồn ảnh khuyến nghị:**
  - **60–70% ảnh tự chụp thực tế** (ở chợ, siêu thị, nhà bếp, vườn) — giúp mô hình chạy tốt khi người dùng chụp bằng camera WebRTC trên web.
  - **30–40% ảnh thu thập chọn lọc từ nguồn công khai** (lọc bỏ ảnh có watermark, chữ quảng cáo lớn, ảnh món ăn đã nấu chín hoặc ảnh ghép nhiều loại rau).

---

## 3. Quy tắc chụp ảnh thực tế để tránh Overfitting & Background Bias

Mỗi bó rau hoặc mẫu rau nên chụp **tối đa 5–8 góc khác nhau** với các biến thể sau:

1. **Khoảng cách & bố cục:**
   - Toàn cảnh (nguyên bó rau hoặc cả rổ rau).
   - Trung cảnh (vài cọng/lá đặt trên bàn/rổ/thớt).
   - Cận cảnh (chụp rõ gân lá, mép lá, cuống lá).
2. **Nền (Background) đa dạng:**
   - Không chỉ chụp trên 1 chiếc bàn trắng duy nhất! Thay đổi nền: bàn gỗ, mặt đá bếp, rổ nhựa, túi nilon/khay siêu thị, nền gạch, nền tự nhiên.
3. **Ánh sáng:**
   - Ánh sáng ban ngày tự nhiên, ánh sáng đèn bếp vàng/trắng, góc hơi ngược sáng nhẹ hoặc có bóng đổ tự nhiên.
4. **Trạng thái rau:**
   - Rau tươi mới mua, rau hơi héo nhẹ, rau còn dính nước sau khi rửa, rau bó dây hoặc trải rời.
5. **Định dạng & Chất lượng:**
   - Chụp ở chế độ ảnh thường (tỷ lệ `4:3` hoặc `1:1`), giữ ảnh rõ nét, không rung nhòe quá mức.
   - Lưu dưới dạng `.jpg` / `.jpeg` / `.png` / `.webp`.

---

## 4. Quy tắc chống rò rỉ dữ liệu (Data Leakage Prevention)

1. **Không chụp liên thanh (Burst Mode) hàng chục tấm giống hệt nhau** rồi để lẫn vào tập Test. Nếu chụp nhiều góc từ cùng 1 bó rau, giữ tối đa 5–8 góc khác biệt rõ ràng.
2. **Tuyệt đối không tự xoay/cắt/lật ảnh trước rồi bỏ vào `data/raw/`** — việc Data Augmentation sẽ được thực hiện tự động **chỉ trên tập Train** ở Giai đoạn 3.
3. Pipeline ở `ai/datasets/validate_and_dedup.py` và `ai/datasets/split_dataset.py` sẽ tự động:
   - Loại bỏ ảnh trùng lặp chính xác (MD5 hash).
   - Gom nhóm ảnh gần giống (dHash) để đảm bảo ảnh cùng chuỗi chụp **nằm trọn trong cùng 1 tập** (`train` hoặc `val` hoặc `test`), tuyệt đối không bị xé lẻ giữa Train và Test.

---

## 5. Thu thập ảnh ngoài phạm vi (`data/ood_samples/`)

Để kiểm thử **Ngưỡng tin cậy (Confidence Threshold)** cho yêu cầu *"xử lý khi hình ảnh không thuộc các lớp rau đã huấn luyện"*, hãy thu thập thêm **50–100 ảnh** bỏ vào `data/ood_samples/`, bao gồm:
- Các loại rau/củ/quả **không nằm trong 15 lớp** (ví dụ: rau má, cà chua, cà rốt, khoai tây, mướp đắng, ớt...).
- Đồ vật bất kỳ (bàn phím, cốc nước, nền trống, tay người, thú cưng).

---

## 6. Quy trình kiểm tra sau khi chép ảnh vào `data/raw/`

Sau khi đã cho ảnh vào `data/raw/<ten_lop>/`, chạy lần lượt 3 lệnh sau ở thư mục gốc `DATN_NDR`:

```powershell
# 1. Kiểm tra ảnh hỏng, trùng lặp và tạo clean_manifest.csv
python -m ai.datasets.validate_and_dedup

# 2. Chia tập train / val / test (chống rò rỉ dữ liệu)
python -m ai.datasets.split_dataset

# 3. Tạo báo cáo & biểu đồ EDA vào artifacts/eda/
python -m ai.datasets.eda_report
```
