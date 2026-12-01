# Phân công và tiến độ

## Thành viên

| MSSV | Họ tên | Model |
|---|---|---|
| 24127426 | Trần Đình Khoa | M1, so sánh và chọn model chính |
| 24127370 | Nguyễn Trung Hiếu | M2 |
| 24127485 | Trịnh Tấn Phát | M3 |
| 24127025 | Lê Minh Đức | M4 |
| 24127127 | Lại Minh Thông | M5 |

## Tuần 1 – Dữ liệu và EDA

| # | Việc | Phụ trách | Trạng thái |
|---|---|---|---|
| 1.1 | Khởi tạo repo | Trần Đình Khoa | ☑ |
| 1.2 | Đọc và ghép dữ liệu 2021–2025 | Trần Đình Khoa | ☑ |
| 1.3 | Ghi nguồn dữ liệu và cách nộp (nộp kèm thư mục `data/`) | Trần Đình Khoa | ☑ |
| 1.4 | Mô tả dữ liệu (notebook 01) | Trần Đình Khoa | ☑ |
| 1.5 | EDA (notebook 02) | Trần Đình Khoa | ☑ |
| 1.6 | `src/common.py`, `src/features.py` | Trần Đình Khoa | ☑ |
| 1.7 | Họp chốt 5 model và các câu hỏi mở (`week1_summary.md` mục 4) | Cả nhóm | ☐ |

## Tuần 2 – Xây dựng và đánh giá model

Thiết kế chi tiết: `week1_summary.md` mục 3. BASE = `engine_size_l`, `cylinders`, `gears`, `model_year` + one-hot `fuel_type`, `trans_type`, `vehicle_group`.

| # | Việc | Phụ trách | Notebook | Hạn | Trạng thái |
|---|---|---|---|---|---|
| 2.1 | M1 – Baseline: `comb_l100 ~ engine_size_l` | Trần Đình Khoa | `03_model_M1` | [ngày] | ☐ |
| 2.2 | M2 – Đầy đủ: `comb_l100 ~ BASE` | Nguyễn Trung Hiếu | `04_model_M2` | [ngày] | ☐ |
| 2.3 | M3 – Bỏ xi-lanh: BASE bỏ `cylinders` | Trịnh Tấn Phát | `05_model_M3` | [ngày] | ☐ |
| 2.4 | M4 – Log target: `log(comb_l100) ~ BASE` | Lê Minh Đức | `06_model_M4` | [ngày] | ☐ |
| 2.5 | M5 – Tương tác: BASE + `engine_size_l × vehicle_group` | Lại Minh Thông | `07_model_M5` | [ngày] | ☐ |
| 2.6 | Bảng so sánh, chọn và lưu model chính | Trần Đình Khoa | `08_comparison_interpretation` | [ngày] | ☐ |

**Lưu model chính (2.6):** lưu `models/best_model.pkl` dạng sklearn `Pipeline` (ColumnTransformer one-hot + LinearRegression) để `predict()` nhận DataFrame feature gốc và trả thẳng L/100 km. Nếu model chính là M4, bọc bằng `TransformedTargetRegressor(func=np.log, inverse_func=np.exp)`. App dùng file này trực tiếp (`docs/app_design.md` mục 5).

**Thứ tự:** M1 làm trước để thống nhất cấu trúc notebook → M2 dựng pipeline BASE → M3, M4, M5 dùng lại pipeline của M2, làm song song.

### Mỗi notebook model phải có

1. **Thiết kế và lý do:** công thức, feature, số liệu hoặc biểu đồ EDA làm căn cứ.
2. **Dữ liệu chung:** `preprocess(load_raw(), save=False)` và `split()` từ `src/common.py`; không tự chia lại dữ liệu.
3. **Mã hóa chung:** one-hot bỏ nhóm tham chiếu `fuel_type = X`, `trans_type = A`, `vehicle_group = small_car`; không dùng `is_cvt` cùng `trans_type`.
4. **Đánh giá trên tập test:** `evaluate()` (MAE, MSE, RMSE, R²), trên đơn vị L/100 km.
5. **Cross-validation trên tập train:** `KFold(n_splits=5, shuffle=True, random_state=42)`, RMSE trung bình ± độ lệch chuẩn.
6. **Hệ số:** bảng hệ số (nên dùng `statsmodels` để có p-value, khoảng tin cậy 95%) và diễn giải các hệ số chính.
7. **Biểu đồ residual:** lưu `results/figures/<model>_residuals.png`.
8. **Nhận xét:** trả lời câu hỏi của model, so với M1 (M3–M5 so thêm với M2), điểm mạnh, điểm yếu; chỉ dựa trên kết quả model và dữ liệu.
9. **Bàn giao:** notebook chạy hết không lỗi; gửi một dòng kết quả cho người làm việc 2.6; thêm model vào `build_models()` trong `src/train.py`.

## Tuần 3–4 – Ứng dụng, báo cáo, nộp bài (chưa phân công)

Thiết kế app: `docs/app_design.md`. Làm hết phần bắt buộc (khoảng 11 giờ), chạy thử, rồi mới làm phần tùy chọn.

| # | Việc | Phụ trách | Giờ | Trạng thái |
|---|---|---|---|---|
| 3.1 | Khung chọn xe A/B (3 ô, phiên bản mặc định, Chỉnh thông số), câu so sánh, biểu đồ ① so sánh theo tên xe (mục 3, 4.1) | | 7 | ☐ |
| 3.2 | Biểu đồ ② xu hướng theo dung tích (mục 4.2). Tùy chọn +2 giờ: tab theo phân khúc, nét đứt ngoài vùng dữ liệu (mục 4.2–4.3) | | 3 | ☐ |
| 3.3 | Dòng sai số ±MAE và mục Thông tin model từ `comparison.csv` (mục 4.4) | | 1 | ☐ |
| 3.4 | `requirements.txt`, test cài đặt trên máy sạch | | 2 | ☐ |
| 4.1 | Ghép báo cáo PDF | | 4 | ☐ |
| 4.2 | Video demo 2–3 phút: chọn 2 xe, chỉnh thông số, đọc 2 biểu đồ, sai số model | | 3 | ☐ |
| 4.3 | Đọc chéo báo cáo | Cả nhóm | 3 | ☐ |
| 4.4 | Nén `Group [Group-ID].zip` (dữ liệu, code, `requirements.txt`, video, báo cáo PDF) và nộp | | 1 | ☐ |