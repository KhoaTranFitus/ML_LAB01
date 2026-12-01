# Thiết kế ứng dụng so sánh tiêu hao nhiên liệu

Tài liệu cho người làm app (task R17–R19 trong `docs/phan_cong_lab01.xlsx`). Đáp ứng mục 3.4 của đề.

## 1. Mục tiêu

Người dùng chọn **2 xe**, xem mức tiêu hao dự đoán (L/100 km) của từng xe, biết **xe nào tốn hơn** và **vì sao**.

| Yêu cầu của đề (mục 3.4) | Phần đáp ứng trong app |
|---|---|
| Nhập dữ liệu mới hoặc chỉnh thông số để dự đoán | Khung chọn xe và mục "Chỉnh thông số" (mục 3) |
| Hiển thị kết quả rõ ràng | Biểu đồ ① so sánh theo tên xe (mục 4.1) |
| Biểu đồ giúp hiểu feature ảnh hưởng dự đoán thế nào | Biểu đồ ② xu hướng theo dung tích (mục 4.2); tab phân khúc (mục 4.3, tùy chọn) |
| (Tùy chọn) Chỉ số hiệu năng của model | Dòng sai số trung bình và mục "Thông tin model" (mục 4.4) |

## 2. Bố cục

Streamlit, `st.columns([1, 2, 1])`.

```
┌──────────────┬────────────────────────────────────┬──────────────┐
│   XE A       │  ① So sánh theo tên xe              │   XE B       │
│              │     B tốn hơn A 2,3 L/100 km (+26%)  │              │
│ [Hãng   ▼]   │     [biểu đồ cột: A, B nổi bật,      │ [Hãng   ▼]   │
│ [Model  ▼]   │      các xe cùng phân khúc làm nền]  │ [Model  ▼]   │
│ [Năm    ▼]   │                                    │ [Năm    ▼]   │
│              │  ② Xu hướng theo dung tích           │              │
│ Phiên bản:   │     [2 đường A, B + 2 chấm]          │ Phiên bản:   │
│ 2.0L·4·AS8   │     (tab phụ: theo phân khúc)        │ 5.3L·8·A8    │
│              │                                    │              │
│ ▸ Chỉnh      │  Sai số trung bình của model:        │ ▸ Chỉnh      │
│   thông số   │  ±0,x L/100 km                       │   thông số   │
│              │  ▸ Thông tin model                   │              │
└──────────────┴────────────────────────────────────┴──────────────┘
```

Hai cột bên là **khung chọn xe giống hệt nhau**: viết một hàm, gọi hai lần với `key` khác nhau. Cột giữa là kết quả và biểu đồ.

Màu cố định cho cả app: **xe A một màu, xe B một màu**, dùng thống nhất ở khung chọn xe, biểu đồ ① và biểu đồ ②.

## 3. Khung chọn xe

### 3.1 Ba ô bắt buộc

| # | Ô | Kiểu | Lấy từ |
|---|---|---|---|
| 1 | Hãng | `st.selectbox` (gõ để tìm) | `make` |
| 2 | Model | Chỉ model của hãng đã chọn | `model` |
| 3 | Năm | Chỉ các năm có model đó; chỉ có 1 năm thì tự chọn | `model_year` |

Chọn xong 3 ô là có kết quả. Mọi thông số kỹ thuật lấy từ `data/processed/fuel_clean.csv`.

### 3.2 Phiên bản mặc định

21% bộ (hãng, model, năm) có nhiều phiên bản (vd: Chevrolet Silverado 4WD 2021 có 7 bản, tiêu hao thực đo 10,0–14,1 L/100 km). Dữ liệu **không có số xe bán ra**, nên không xác định được bản "phổ biến nhất". App chọn **phiên bản mặc định** theo quy tắc, bước trước hòa thì sang bước sau:

1. Bản (cùng `engine_size_l`, `cylinders`, `transmission`, `fuel_type`, `vehicle_class`) **có mặt ở nhiều năm nhất** của model đó.
2. Bản có **dung tích nhỏ nhất**.
3. Bản đứng đầu danh sách.

Ghi dưới khung chọn xe: *"Model này có 7 phiên bản. Đang dùng bản 2.7L · 4 xi-lanh · A8. Đổi trong Chỉnh thông số."* Không dùng chữ "phổ biến nhất".

### 3.3 Chỉnh thông số (`st.expander`, gập sẵn)

| Thông số | Mặc định | Ghi chú |
|---|---|---|
| Phiên bản | Theo mục 3.2 | Chỉ hiện khi có > 1 bản; xếp theo dung tích tăng dần; nhãn `2.7L · 4 xi-lanh · A8 · Xăng thường` |
| Dung tích (L) | Theo phiên bản | Thanh trượt 1,0–8,0, bước 0,1 |
| Số xi-lanh | Theo phiên bản | Chỉ các giá trị có trong dữ liệu |
| Loại hộp số, số cấp | Theo phiên bản | Tên dễ hiểu: Tự động (A), Tự động có chọn số (AS), Tự động hóa số sàn (AM), Vô cấp – CVT (AV), Số sàn (M) |
| Nhiên liệu | Theo phiên bản | Xăng thường (X), Xăng cao cấp (Z), Dầu diesel (D), E85 (E) |
| Phân khúc | Theo phiên bản | Xe nhỏ, Sedan lớn, Wagon, SUV nhỏ, SUV lớn, Bán tải, Van |

Khi người dùng **sửa bất kỳ thông số nào** (trừ chọn phiên bản), nhãn xe đổi thành *"Xe tùy chỉnh (dựa trên …)"* và không hiện giá trị thực đo nữa.

## 4. Cột giữa

### 4.1 Biểu đồ ① – So sánh theo tên xe (hiển thị kết quả)

Biểu đồ cột ngang, mỗi xe một hàng, trục là L/100 km.

- **Xe A và xe B:** cột **dự đoán**, tô đậm theo màu của xe; thêm một dấu (◆) ở vị trí **thực đo** nếu là xe có thật và chưa chỉnh thông số. Ghi số trên cột (vd `8,9`).
- **Xe nền:** với mỗi xe A, B lấy **3 xe khác cùng `vehicle_group`**, năm mới nhất có trong dữ liệu, dung tích gần nhất với xe đó (dùng phiên bản mặc định của mỗi model). Hiển thị giá trị **thực đo**, tô xám nhạt. Không trùng model với A, B.
- Nhãn mỗi hàng: tên xe kèm dung tích, vd `Honda CR-V (1.5L)`.
- Xếp các hàng theo L/100 km tăng dần.
- Chú thích ngắn: *"Cột đậm: dự đoán của model. ◆: thực đo. Cột xám: thực đo của xe cùng phân khúc."*

Phía trên biểu đồ là câu so sánh: *"B tốn hơn A 2,3 L/100 km (+26%)"* (tính từ dự đoán).

Nếu xe là xe có thật và chưa chỉnh thông số, ghi nhỏ dưới biểu đồ: *"Xe này có trong dữ liệu huấn luyện, nên dự đoán thường sát thực đo; độ chính xác chung của model xem ở mục Thông tin model."*

### 4.2 Biểu đồ ② – Xu hướng theo dung tích (feature ảnh hưởng dự đoán)

- **Trục ngang:** dung tích động cơ 1,0–8,0 L. **Trục dọc:** tiêu hao dự đoán (L/100 km).
- **Đường A:** giữ mọi thông số của xe A, chỉ thay dung tích, gọi `model.predict()` cho từng giá trị (bước 0,1 L). **Đường B:** tương tự với xe B.
- **Hai chấm:** vị trí thật của xe A, xe B trên đường của mình.
- **Nét liền / nét đứt:** đoạn dung tích nằm trong khoảng [min, max] của các xe cùng số xi-lanh trong dữ liệu vẽ nét liền; ngoài khoảng đó vẽ nét đứt (tổ hợp dung tích – số xi-lanh không có trong dữ liệu). Nếu model chính không dùng `cylinders` (M3), dùng khoảng [min, max] dung tích của cùng `vehicle_group`.
- Chú thích dưới biểu đồ:
  *"Độ dốc của đường: dung tích ảnh hưởng đến tiêu hao thế nào. Khoảng cách dọc giữa hai đường: phần chênh do phân khúc, nhiên liệu, hộp số. Khoảng cách ngang giữa hai chấm: phần chênh do dung tích."*

Không đọc hệ số model; chỉ gọi `predict()`, nên dùng được cho mọi model chính (M1–M5).

### 4.3 Tab phụ – Dự đoán theo phân khúc (tùy chọn)

Đặt cạnh biểu đồ ② bằng `st.tabs(["Theo dung tích", "Theo phân khúc"])`.

- Biểu đồ cột, 7 cột cho 7 `vehicle_group`. Mỗi cột: dự đoán khi giữ mọi thông số của **xe A**, chỉ đổi phân khúc.
- Cột phân khúc thật của xe A tô đậm.
- Cho thấy ảnh hưởng của một feature phân loại, bổ sung cho biểu đồ ② (feature dạng số).

### 4.4 Sai số và thông tin model

- Dòng chính: *"Sai số trung bình của model: ±{MAE} L/100 km"*, MAE trên tập test.
- `st.expander("Thông tin model")`, gập sẵn: tên model chính (vd `M2 – Đầy đủ thông số`), R², RMSE, MAE trên tập test, và RMSE của GroupKFold nếu `comparison.csv` có.
- Đọc từ `results/comparison.csv`, không gõ tay.

## 5. Dữ liệu và file dùng

| File | Dùng để |
|---|---|
| `data/processed/fuel_clean.csv` | Danh sách hãng, model, năm, phiên bản; giá trị thực đo; xe nền ở biểu đồ ①; khoảng dung tích ở biểu đồ ② |
| `models/best_model.pkl` | Dự đoán |
| `results/comparison.csv` | Sai số và chỉ số model |

**Yêu cầu với `best_model.pkl` (thống nhất với task R16):**
- Là một `sklearn.pipeline.Pipeline` (ColumnTransformer one-hot + LinearRegression), nhận vào DataFrame có đúng tên cột như lúc train và trả ra L/100 km.
- Nếu model chính là **M4 (log target)**: lưu bằng `TransformedTargetRegressor(func=np.log, inverse_func=np.exp)` để `predict()` trả thẳng L/100 km; app không phải tự `exp`.
- Nếu model chính là **M5**: phần tương tác nằm trong pipeline, app chỉ đưa vào các feature gốc.

Feature đưa vào model lấy qua `src/features.py` và `get_feature_lists()` như lúc train, không viết lại logic. Danh sách xe tự cập nhật nếu cuộc họp R08 đổi quy tắc lọc hybrid, vì app đọc từ `fuel_clean.csv`.

## 6. Mức ưu tiên và phân task

| Mức | Phần | Task | Giờ |
|---|---|---|---|
| Bắt buộc | Khung chọn xe (3.1, 3.2), Chỉnh thông số (3.3), câu so sánh | R17 | 5 |
| Bắt buộc | Biểu đồ ① (4.1) | R17 | 2 |
| Bắt buộc | Biểu đồ ② (4.2) | R18 | 3 |
| Bắt buộc | Dòng sai số và Thông tin model (4.4) | R19 | 1 |
| Tùy chọn | Tab theo phân khúc (4.3) | R18 | 1 |
| Tùy chọn | Nét đứt ngoài vùng dữ liệu ở biểu đồ ② | R18 | 1 |

Phần bắt buộc khoảng **11 giờ**. Làm hết phần bắt buộc, chạy thử, rồi mới làm tùy chọn.

## 7. Kiểm tra trước khi bàn giao

- Chọn 2 xe bất kỳ: có dự đoán, câu so sánh, đủ 2 biểu đồ, không lỗi.
- Model chỉ có 1 năm hoặc 1 phiên bản: ô Năm và Phiên bản tự chọn, không lỗi.
- Chỉnh thông số: nhãn đổi thành "Xe tùy chỉnh", dấu thực đo biến mất.
- Chấm của xe A, B ở biểu đồ ② nằm đúng trên đường và đúng bằng dự đoán ở biểu đồ ①.
- Số MAE trên app khớp `results/comparison.csv`.
- Chạy `streamlit run app/app.py` trên máy sạch sau khi cài `requirements.txt` (task R20).

## 8. Ngoài phạm vi

- Lượng nhiên liệu cộng dồn theo năm, chi phí nhiên liệu, giá xe.
- Dự đoán theo năm dương lịch tương lai: `model_year` gần như không ảnh hưởng (p = 0,75) và dữ liệu chỉ có 2021–2025.
- Chế độ tự nhập xe không có trong danh sách (dùng "Chỉnh thông số" trên một xe gần giống).
- Xe hybrid, xe điện.