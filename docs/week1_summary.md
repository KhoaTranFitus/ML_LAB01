# Tổng kết tuần 1 và đề xuất mô hình

Số liệu lấy từ code đã chạy (`results/cleaning_log.csv`, `notebooks/02_eda.ipynb`). Biểu đồ nằm trong `results/figures/`. Chi tiết quyết định: `docs/decisions_week1.md`.

**Tuần này chưa train model chính thức.** Các hệ số và R² dưới đây là hồi quy khám phá trên toàn bộ dữ liệu.

## 1. Tóm tắt dữ liệu

### 1.1 Các bước làm sạch

| Bước | Mã | Dòng trước | Dòng sau | Bị bỏ |
|---|---|---:|---:|---:|
| Đọc và ghép 2021–2025 | D1, D2, N2, N3 | – | 4.355 | – |
| 1. Bỏ dòng trống / chú thích | – | 4.355 | 4.355 | 0 |
| 2. Ép kiểu số, bỏ dòng thiếu target | – | 4.355 | 4.355 | 0 |
| 3. Giá trị thiếu ở feature | D11 | 4.355 | 4.355 | 0 |
| 4. Xóa dòng trùng hoàn toàn | D5 | 4.355 | 4.355 | 0 |
| 5. Bỏ xe hybrid | D3, N9 | 4.355 | 4.228 | 127 |
| 6. Lọc nhiên liệu E / N (E = 1,25% → giữ) | D4 | 4.228 | 4.228 | 0 |
| 7. Tách hộp số, gom phân khúc | D9, D10, N4, N8 | 4.228 | 4.228 | 0 |
| 8. Bỏ 6 cột rò rỉ | – | 4.228 | 4.228 | 0 |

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

## 3. Đề xuất mô hình (D7)

Tất cả là Linear Regression (OLS), dùng chung `load_raw()`, `preprocess()`, `split()`, `evaluate()`.

Quy ước chung:
- One-hot nằm trong pipeline của từng model, bỏ một mức tham chiếu. Đề nghị cả nhóm dùng: `fuel_type = X`, `trans_type = A`, `vehicle_group = small_car`.
- Không dùng `is_cvt` cùng với one-hot `trans_type` (N6).
- Cross-validation: đề nghị `KFold(n_splits=5, shuffle=True, random_state=42)` trên tập train cho mọi model.
- Số cột ghi dưới đây gồm cả hệ số chặn; đã kiểm tra ma trận thiết kế M1, M2, M3, M5, M6 trên tập train đủ hạng.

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

### M6 (dự phòng) – Bậc hai theo dung tích

| Mục | Nội dung |
|---|---|
| Tên | M6 |
| Công thức | `comb_l100 ~ BASE + engine_size_l²` |
| Feature | M2 + `engine_size_l²` (19 cột) |
| Biến đổi | Bình phương |
| Căn cứ từ EDA | R² đơn biến +0,0062, hệ số bậc hai −0,109; phần dư trung bình của đường thẳng đổi dấu theo khoảng dung tích (mục 12.2) |
| Câu hỏi model trả lời | Độ cong còn ý nghĩa khi đã có các biến khác không? |
| Rủi ro | `engine_size_l` và bình phương cộng tuyến cao (có thể center trước khi bình phương); mức cải thiện đơn biến nhỏ |

### M7 (dự phòng) – Log target + tương tác

| Mục | Nội dung |
|---|---|
| Tên | M7 |
| Công thức | `log(comb_l100) ~ BASE + engine_size_l:C(vehicle_group)` |
| Feature | Như M5 (24 cột) |
| Biến đổi | Log target + tương tác (`np.exp` trước khi tính chỉ số) |
| Căn cứ từ EDA | Kết hợp `01_target_hist.png` và `10_engine_by_class.png` |
| Câu hỏi model trả lời | Sau khi lấy log, độ dốc theo phân khúc có còn khác nhau không? |
| Rủi ro | Khó diễn giải nhất; chỉ nên dùng nếu M4 và M5 đều cải thiện so với M2 |

### Các cặp so sánh trực tiếp

| Cặp | Khác nhau duy nhất ở |
|---|---|
| M1 ↔ M2 | Thêm thông số ngoài dung tích |
| M2 ↔ M3 | Có / không có `cylinders` |
| M2 ↔ M4 | Biến đổi target (cùng feature; so trên L/100 km) |
| M2 ↔ M5 | Tương tác |
| M2 ↔ M6 | Bậc hai |
| M4 ↔ M7 | Tương tác, trên thang log |
| M5 ↔ M7 | Biến đổi target, cùng feature có tương tác |

### Gợi ý phân công

| Thành viên | Model chính | Dự phòng (nếu kịp) |
|---|---|---|
| Thành viên 1 | M1 | – |
| Thành viên 2 | M2 | – |
| Thành viên 3 | M3 | – |
| Thành viên 4 | M4 | M7 |
| Thành viên 5 | M5 | M6 |

## 4. Câu hỏi còn mở

**Cần nhóm xem sớm (ảnh hưởng kết quả tuần 2):**

1. **Còn xe nghi là hybrid trong dữ liệu (N9).** Quy tắc D3 chỉ bắt từ "Hybrid"/"HEV". Còn 75 dòng có tên nghi vấn (Prius, Niro, Insight, Venza, Sienna, Lexus …h/…h+) và 70 dòng có tiêu hao thành phố ≤ cao tốc (notebook 02, mục 15). Dấu hiệu sau gồm cả một số xe không có vẻ là hybrid theo tên, nên chưa đủ để kết luận. Nhóm quyết định có mở rộng quy tắc D3 không; nếu có thì phải chạy lại toàn bộ.
2. **Cấu hình lặp giữa các năm (D5).** 57,7% dòng test có cùng hãng, mẫu, thông số và target với một dòng train; 33,5% dòng test trùng toàn bộ feature (kể cả năm) và target với dòng train. Chỉ số test vì vậy có thể lạc quan đối với xe hoàn toàn mới. Gợi ý: giữ `split()` chung, báo cáo thêm `GroupKFold` theo (`make`, `model`) để đối chiếu.
3. **Ít tổ hợp feature:** bỏ `model_year`, 4.228 dòng chỉ có 393 tổ hợp feature khác nhau; nhiều xe giống hệt nhau về đầu vào, sai số giữa chúng là phần model không giải thích được.

**Các quyết định tự chọn cần xác nhận:**

- N1: commit trên nhánh `data_EDA`; remote `origin` có sẵn, chưa push; `TASK_WEEK1.md` chưa commit.
- N2: file 2025 đã có cột năm.
- N3: chuẩn hóa tên "Coupe".
- N4: đổi "Sport utility vehicle" thành "SUV".
- N5: chữ ký `preprocess(df, save, return_log)`.
- N6: không dùng `is_cvt` cùng one-hot `trans_type`.
- N7: `AV1` → `gears = 1` (28 dòng). Nhóm xem có nên coi AV nào cũng là `gears = 0` không.
- N8: mã hộp số không hợp lệ sẽ bị bỏ (hiện không có).
- N9: không mở rộng quy tắc hybrid (câu 1).
- N10, N11: `pytest.ini`, `.gitignore`, môi trường Python 3.13.
- N12: cách trình bày biểu đồ 02 và 10.
- N13: file CSV được commit vào git.
- Ghi chú trong `src/train.py` vẫn mô tả M5 là "bậc hai + tương tác"; nếu chốt đề xuất trên thì cập nhật (bậc hai chuyển sang M6).

## 5. Việc người dùng cần làm

1. Upload `data_raw.zip` (ở thư mục gốc dự án) lên Google Drive → Chia sẻ → **Bất kỳ ai có đường liên kết** → **Người xem** → dán link vào `data/DATA_SOURCE.md` → mở thử bằng cửa sổ ẩn danh.
2. Kiểm tra `git config user.name` / `user.email` (đã có sẵn từ trước, Claude Code không đổi).
3. Đưa code lên GitHub (D8): remote `origin` đã tồn tại, xem lại rồi `git push -u origin data_EDA`.
4. Điền tên nhóm, tên thành viên và người phụ trách vào `README.md`, `docs/phan_cong.md`, đầu các notebook.
