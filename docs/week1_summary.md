# Tổng kết tuần 1 và đề xuất mô hình

Số liệu lấy từ code đã chạy (`results/cleaning_log.csv`, `notebooks/02_eda.ipynb`). Biểu đồ nằm trong `results/figures/`.

**Tuần này chưa train model chính thức.** Các hệ số và R² dưới đây là hồi quy khám phá trên toàn bộ dữ liệu.

## 1. Tóm tắt dữ liệu

### 1.1 Các bước làm sạch

| Bước | Dòng trước | Dòng sau | Bị bỏ |
|---|---:|---:|---:|
| Đọc và ghép 2021–2025 | – | 4.355 | – |
| 1. Bỏ dòng trống / chú thích | 4.355 | 4.355 | 0 |
| 2. Ép kiểu số, bỏ dòng thiếu target | 4.355 | 4.355 | 0 |
| 3. Giá trị thiếu ở feature | 4.355 | 4.355 | 0 |
| 4. Xóa dòng trùng hoàn toàn | 4.355 | 4.355 | 0 |
| 5. Bỏ xe hybrid | 4.355 | 4.228 | 127 |
| 6. Lọc nhiên liệu E / N (E = 1,25% → giữ) | 4.228 | 4.228 | 0 |
| 7. Tách hộp số, gom phân khúc | 4.228 | 4.228 | 0 |
| 8. Bỏ 6 cột rò rỉ | 4.228 | 4.228 | 0 |

Kết quả: `data/processed/fuel_clean.csv`, 4.228 dòng, 13 cột. `split()` chia 3.382 train / 846 test.

### 1.2 Feature

| Feature | Kiểu | Số giá trị khác nhau | Giá trị |
|---|---|---:|---|
| `engine_size_l` | số thực | 40 | 1,0–8,0 L |
| `cylinders` | số nguyên | 8 | 3, 4, 5, 6, 8, 10, 12, 16 |
| `gears` | số nguyên | 8 | 0, 1, 5–10 (0 = AV không ghi số cấp) |
| `model_year` | số nguyên | 5 | 2021–2025 |
| `fuel_type` | phân loại | 4 | X (1.808), Z (2.259), D (108), E (53) |
| `trans_type` | phân loại | 5 | AS (1.729), A (1.167), AM (569), AV (394), M (369) |
| `vehicle_group` | phân loại | 7 | small_car (1.134), suv_small (932), large_car (727), suv_standard (710), pickup (541), wagon (115), van (69) |
| `is_cvt` | nhị phân | 2 | 1 ở 394 dòng |

`make`, `model`, `vehicle_class`, `transmission` được giữ trong file để tra cứu, không đưa vào model.

### 1.3 Target `comb_l100` (L/100 km)

| Min | Max | Trung bình | Trung vị | Skewness | Skewness sau log |
|---:|---:|---:|---:|---:|---:|
| 4,0 | 26,1 | 11,22 | 11,0 | 0,749 | −0,158 |

## 2. Phát hiện chính từ EDA

- **Dung tích động cơ liên quan mạnh với tiêu hao:** r = 0,806; một biến cho R² khám phá 0,650 (`02_engine_vs_target.png`). `cylinders` có tương quan gần bằng (0,81) và trung vị tăng qua mọi mức xi-lanh, từ 7,8 (3) đến 26,1 (16); mức 5 chỉ có 2 xe, mức 16 có 10 xe (`03_cyl_vs_target.png`).
- **Đa cộng tuyến:** r(`engine_size_l`, `cylinders`) = 0,918; VIF lần lượt 6,43 và 6,36, trong khi `gears` 1,10 và `model_year` 1,00 (`08_engine_vs_cyl.png`, `09_corr_heatmap.png`).
- **Phân khúc khác nhau rõ:** trung vị từ 9,1 (`wagon`) đến 13,0 (`suv_standard`), chênh 3,9 L/100 km (`04_class_vs_target.png`).
- **Độ dốc theo dung tích khác nhau giữa phân khúc:** từ 1,17 (`pickup`) đến 1,94 (`small_car`) L/100 km cho mỗi L; `van` là 1,01 nhưng khoảng tin cậy 95% rộng (0,19–1,84) (`10_engine_by_class.png`).
- **Loại nhiên liệu tách mức:** ở cùng dung tích, phần dư trung bình quanh đường chung là X −0,40, Z +0,26, D −0,75, E +4,10 (`02_engine_vs_target.png`); trung vị thô của E là 18,1 (`05_fuel_vs_target.png`). D chỉ có dung tích 2,8–3,0 L.
- **Target lệch phải, log làm giảm độ lệch:** skewness 0,749 → −0,158 (`01_target_hist.png`).
- **Độ cong nhỏ khi xét một biến:** thêm `engine_size_l²` đổi R² 0,6498 → 0,6560 (+0,0062), hệ số bậc hai −0,109 (notebook 02, mục 12.2).
- **Hộp số và năm:** trung vị AV là 7,7 so với 10,9–11,9 ở các loại khác, số cấp không cho xu hướng tăng đều (`06_trans_vs_target.png`); trung bình theo năm chỉ dao động 11,09–11,32, hệ số khám phá −0,010/năm với p = 0,75 (`07_year_trend.png`).

## 3. Năm mô hình đã chốt

Tất cả là Linear Regression (OLS), dùng chung `load_raw()`, `preprocess()`, `split()`, `evaluate()`.

Quy ước chung:
- One-hot nằm trong pipeline của từng model, bỏ một mức tham chiếu. Đề nghị cả nhóm dùng: `fuel_type = X`, `trans_type = A`, `vehicle_group = small_car`.
- Không dùng `is_cvt` cùng với one-hot `trans_type` (`is_cvt` trùng hoàn toàn với cột `trans_type = AV`).
- Cross-validation: đề nghị `KFold(n_splits=5, shuffle=True, random_state=42)` trên tập train cho mọi model.
- Số cột ghi dưới đây gồm cả hệ số chặn; đã kiểm tra ma trận thiết kế M1, M2, M3, M5 trên tập train đủ hạng.

Ký hiệu **BASE** = `engine_size_l + cylinders + gears + model_year + C(fuel_type) + C(trans_type) + C(vehicle_group)`.

### M1 – Baseline đơn biến

| Mục | Nội dung |
|---|---|
| Tên | M1 |
| Công thức | `comb_l100 ~ engine_size_l` |
| Feature | `engine_size_l` (2 cột) |
| Biến đổi | Không |
| Căn cứ từ EDA | r = 0,806; R² khám phá 0,650 (`02_engine_vs_target.png`) |
| Câu hỏi model trả lời | Chỉ biết dung tích thì dự đoán được đến mức nào? |
| Rủi ro | Bỏ qua nhiên liệu và phân khúc; phần dư của E trung bình +4,10 |

### M2 – Đầy đủ thông số

| Mục | Nội dung |
|---|---|
| Tên | M2 |
| Công thức | `comb_l100 ~ BASE` |
| Feature | 4 biến số + `fuel_type`, `trans_type`, `vehicle_group` (18 cột) |
| Biến đổi | Không |
| Căn cứ từ EDA | Chênh lệch phân khúc 3,9 (`04_class_vs_target.png`); phần dư theo nhiên liệu từ −0,75 đến +4,10 (`02_engine_vs_target.png`); AV thấp hơn (`06_trans_vs_target.png`) |
| Câu hỏi model trả lời | Các thông số ngoài dung tích giảm sai số bao nhiêu so với baseline? |
| Rủi ro | VIF của dung tích và xi-lanh trên 6; `gears = 0` ở 149 xe AV nên hệ số `gears` và AV phải đọc cùng nhau; D, E ít mẫu |

### M3 – Bỏ số xi-lanh

| Mục | Nội dung |
|---|---|
| Tên | M3 |
| Công thức | `comb_l100 ~ BASE − cylinders` |
| Feature | M2 bỏ `cylinders` (17 cột) |
| Biến đổi | Không |
| Căn cứ từ EDA | r = 0,918; VIF 6,43 và 6,36 (`08_engine_vs_cyl.png`) |
| Câu hỏi model trả lời | `cylinders` có thêm thông tin dự đoán khi đã có dung tích? Hệ số dung tích đổi bao nhiêu? |
| Rủi ro | Có thể mất độ chính xác vì cùng một số xi-lanh trải trên nhiều mức dung tích; hệ số dung tích gánh cả phần của xi-lanh |

### M4 – Log target

| Mục | Nội dung |
|---|---|
| Tên | M4 |
| Công thức | `log(comb_l100) ~ BASE` |
| Feature | Như M2 (18 cột) |
| Biến đổi | Log target. **Phải `np.exp` dự đoán về L/100 km trước khi gọi `evaluate()`** |
| Căn cứ từ EDA | Skewness 0,749 → −0,158 (`01_target_hist.png`) |
| Câu hỏi model trả lời | Quan hệ nhân tính (theo %) có khớp hơn quan hệ cộng không? |
| Rủi ro | Hệ số diễn giải theo %; không so R² trên thang log với R² của model khác; target gần đối xứng hơn chưa chắc làm phần dư tốt hơn, cần xem biểu đồ residual |

### M5 – Tương tác dung tích × phân khúc

| Mục | Nội dung |
|---|---|
| Tên | M5 |
| Công thức | `comb_l100 ~ BASE + engine_size_l:C(vehicle_group)` |
| Feature | M2 + 6 cột tương tác (24 cột) |
| Biến đổi | Tương tác |
| Căn cứ từ EDA | Độ dốc 1,01–1,94 giữa các nhóm (`10_engine_by_class.png`) |
| Câu hỏi model trả lời | Tác động của dung tích có khác giữa các phân khúc khi đã tính các biến khác? |
| Rủi ro | Nhiều hệ số, đa cộng tuyến tăng; `van` (n=69) ước lượng kém chắc chắn; độ dốc đơn biến có thể thu hẹp khi thêm biến khác |

### Các cặp so sánh trực tiếp

| Cặp | Khác nhau duy nhất ở |
|---|---|
| M1 ↔ M2 | Thêm thông số ngoài dung tích |
| M2 ↔ M3 | Có / không có `cylinders` |
| M2 ↔ M4 | Biến đổi target (cùng feature; so trên L/100 km) |
| M2 ↔ M5 | Tương tác |

### Không làm, chỉ nhắc trong báo cáo

- **Bậc hai theo dung tích:** EDA cho R² chỉ tăng 0,0062 (mục 12.2), không đủ lý do thành một model riêng.
- **Ridge / Lasso:** hướng mở rộng cho đa cộng tuyến của M5, thêm nếu còn thời gian (chỉ cần đổi `LinearRegression` trong pipeline).

### Phân công

| Thành viên | Model |
|---|---|
| Trần Đình Khoa | M1, so sánh và chọn model chính |
| Nguyễn Trung Hiếu | M2 |
| Trịnh Tấn Phát | M3 |
| Lê Minh Đức | M4 |
| Lại Minh Thông | M5 |

### Mỗi notebook model phải có

1. **Thiết kế và lý do:** công thức, feature, số liệu hoặc biểu đồ EDA làm căn cứ.
2. **Dữ liệu chung:** `preprocess(load_raw(), save=False)` và `split()` từ `src/common.py`; không tự chia lại dữ liệu.
3. **Mã hóa chung:** one-hot bỏ nhóm tham chiếu `fuel_type = X`, `trans_type = A`, `vehicle_group = small_car`; không dùng `is_cvt` cùng `trans_type`.
4. **Đánh giá trên tập test:** `evaluate()` (MAE, MSE, RMSE, R²), trên đơn vị L/100 km.
5. **Cross-validation trên tập train:** `KFold(n_splits=5, shuffle=True, random_state=42)`, RMSE trung bình ± độ lệch chuẩn.
6. **Hệ số:** bảng hệ số (`statsmodels`: p-value, khoảng tin cậy 95%) và diễn giải các hệ số chính.
7. **Biểu đồ residual:** lưu `results/figures/<model>_residuals.png`.
8. **Nhận xét:** trả lời câu hỏi của model, so với M1 (M3–M5 so thêm với M2), điểm mạnh, điểm yếu; chỉ dựa trên kết quả model và dữ liệu.
9. **Bàn giao:** notebook chạy hết không lỗi; gửi một dòng kết quả cho người làm bảng so sánh (Khoa); thêm model vào `build_models()` trong `src/train.py`.

## 4. Quyết định họp nhóm (R08)

| Mã | Câu hỏi | Quyết định | Ảnh hưởng |
|---|---|---|---|
| Q1 | Có bỏ thêm xe nghi là hybrid (Prius, Niro, Insight, Venza, Sienna, Lexus …h/…h+; khoảng 75 dòng) không? | Không. Chỉ bỏ xe có chữ "Hybrid"/"HEV" trong tên (127 dòng) | Giữ nguyên dữ liệu 4.228 dòng; không chạy lại |
| Q2 | Cấu hình xe lặp giữa các năm (57,7% dòng test có cấu hình đã có trong train) làm điểm test lạc quan | Giữ `split()` chung; báo cáo thêm `GroupKFold` theo (`make`, `model`) trong bảng so sánh | Chỉ thêm ở notebook 08; không đổi notebook model |
| Q3 | `AV1` (28 dòng) tính `gears = 1` hay `0`? | Giữ `gears = 1` (lấy số đi kèm mã hộp số) | Không sửa code; chỉ ảnh hưởng M2–M5 |
