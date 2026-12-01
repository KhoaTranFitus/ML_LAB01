# Quyết định tuần 1

Số liệu lấy từ `results/cleaning_log.csv` và hai notebook `01_data_description.ipynb`, `02_eda.ipynb` (chạy ngày 2026-12-01).

## 1. Quyết định đã chốt (D1–D11)

| Mã | Quyết định | Lý do | Số dòng / cột bị ảnh hưởng |
|---|---|---|---|
| D1 | Dùng các năm 2021–2025 | Nhóm đã chốt | File gộp có 10.060 dòng, giữ 3.654 dòng (2021: 970, 2022: 976, 2023: 919, 2024: 789); file 2025 có 701 dòng; tổng 4.355 |
| D2 | Dùng 2 file bản English đã tải tay trong `data/raw/`, không tải thêm | Nhóm đã chốt | 2 file, 15 cột mỗi file |
| D3 | Bỏ xe hybrid (tên mẫu có từ `hybrid` hoặc `HEV`) | Nhóm đã chốt | Bỏ 127 dòng (45 tên hãng + mẫu): 2021: 16, 2022: 21, 2023: 25, 2024: 30, 2025: 35. Còn 4.228 dòng. Xem thêm N9 |
| D4 | E, N: loại nào < 1% thì bỏ, ≥ 1% thì giữ (tính sau D3) | Nhóm đã chốt | E: 53 dòng = 1,25% → **giữ**. N: 0 dòng → không có gì để bỏ. 0 dòng bị bỏ |
| D5 | Chỉ xóa dòng trùng hoàn toàn; giữ cấu hình lặp giữa các năm | Nhóm đã chốt | 0 dòng trùng hoàn toàn. Sau làm sạch: 1.061 cấu hình xuất hiện ở ≥ 2 năm, chiếm 2.820 / 4.228 dòng (66,7%), được giữ |
| D6 | Giữ ngoại lai, chỉ báo cáo | Nhóm đã chốt | 36 dòng (0,85%) có \|residual chuẩn hóa\| > 3 trong hồi quy khám phá theo dung tích (34 cao hơn, 2 thấp hơn); 0 dòng bị bỏ |
| D7 | Chốt 5 model Linear Regression (M1–M5), không làm model dự phòng | Đề yêu cầu số model ≥ số thành viên (5); mỗi model kiểm tra một giả thuyết từ EDA | Xem `week1_summary.md` mục 3 |
| D8 | Chỉ git local, không tạo repo mới, không push | Nhóm đã chốt | Claude Code không push; sau đó người dùng đã push nhánh `data_EDA` lên remote `origin` có sẵn. Xem thêm N1 |
| D9 | AV → `trans_type="AV"`, `is_cvt=1`, `gears` = số đi kèm hoặc 0 | Nhóm đã chốt | 394 dòng AV: 149 dòng không có số (`gears=0`), 245 dòng có số (AV1: 28, AV6: 39, AV7: 38, AV8: 105, AV10: 35) |
| D10 | Phân khúc ngoài bảng ánh xạ → luật từ khóa | Nhóm đã chốt | Sau khi áp dụng N4, cả 15 phân khúc khớp bảng chính; 0 dòng phải dùng luật từ khóa |
| D11 | Thiếu ở feature < 1% → bỏ dòng; ≥ 1% → điền trung vị / mode | Nhóm đã chốt | Không có giá trị thiếu ở feature; 0 dòng bị ảnh hưởng. (Chỉ `co2_rating`, `smog_rating` có giá trị thiếu trong các năm cũ của file gộp, và đều là cột bị loại) |

Ngoài ra: loại 6 cột rò rỉ target (`city_l100`, `hwy_l100`, `comb_mpg`, `co2_gkm`, `co2_rating`, `smog_rating`). File `fuel_clean.csv` có 4.228 dòng, 13 cột.

## 2. Quyết định tự chọn (N…)

| Mã | Quyết định | Lý do | Số dòng / cột bị ảnh hưởng |
|---|---|---|---|
| N1 | Dự án đã là repo git, đang ở nhánh `data_EDA` và đã có remote `origin`. Commit trên nhánh này; không sửa remote, không push. Git đã có sẵn `user.name`/`user.email` nên không đặt lại. `TASK_WEEK1.md` để ngoài commit | Tôn trọng cấu hình có sẵn và D8 | 0 |
| N2 | File 2025 **đã có** cột `Model year` (khác mô tả "không có cột năm"); dùng cột này. Code vẫn tự thêm 2025 nếu cột vắng hoặc trống | Theo dữ liệu thực tế | 701 dòng |
| N3 | File 2025 đọc bằng `cp1252`. Chuẩn hóa tên mẫu: gộp khoảng trắng thừa, `é` → `e`, `Coup` → `Coupe` | File 2025 ghi "Coupé", file gộp ghi "Coup " (mất chữ é); thống nhất để so cấu hình giữa các năm | Cột `model`; 227 dòng sau ghép có chữ "Coupe" |
| N4 | Đổi "Sport utility vehicle" thành "SUV" trước khi ánh xạ phân khúc | Dữ liệu ghi đầy đủ, bảng ánh xạ ghi "SUV"; nếu không đổi thì code báo lỗi | 1.642 dòng sau làm sạch (`suv_small` 932, `suv_standard` 710) |
| N5 | `preprocess(df)` trả về DataFrame; thêm `return_log=True` để lấy bảng log và `save=False` để test không ghi đè file | Giữ `src/train.py` hiện có chạy được | 0 |
| N6 | `get_feature_lists()` trả về tuple `(numeric, categorical, binary)`. Giữ `is_cvt` trong dữ liệu nhưng model one-hot `trans_type` **không dùng thêm** `is_cvt` | `is_cvt` trùng hoàn toàn với cột `trans_type = AV` (ma trận 19 cột chỉ có hạng 18) | 1 cột khi thiết kế model |
| N7 | `AV1` được giữ đúng theo D9 là `gears=1` | D9: lấy số đi kèm | 28 dòng |
| N8 | Mã hộp số không hợp lệ → `trans_type`, `gears` là NA và bỏ dòng | Phương án đơn giản, có ghi log | 0 dòng (mọi mã đều hợp lệ) |
| N9 | Áp dụng đúng quy tắc D3, **không** tự mở rộng. Xe nghi là hybrid nhưng tên không có "Hybrid"/"HEV" được giữ và chỉ báo cáo | D3 là quyết định đã chốt | Còn lại: 75 dòng khớp mẫu tên nghi vấn (Prius, Niro, Insight, Venza, Sienna, Lexus …h/…h+); 70 dòng có city ≤ highway (hai tập có thể giao nhau) |
| N10 | Thêm `pytest.ini` (để `pytest -q` import được `src`) và `.pytest_cache/` vào `.gitignore` | Chạy test từ thư mục gốc | 0 |
| N11 | Môi trường `.venv` dùng Python 3.13; `requirements.txt` giữ ràng buộc dạng `>=` | Theo file có sẵn | 0 |
| N12 | Biểu đồ 02 và 10 chia ô theo nhóm (nền xám là toàn bộ dữ liệu) thay vì chồng nhiều màu; ô thứ 8 của biểu đồ 10 vẽ độ dốc kèm khoảng tin cậy 95% | Chồng 4–7 màu trên scatter khó phân biệt | 0 |
| N13 | Commit 2 file CSV gốc và `fuel_clean.csv` vào git; bỏ `fuel_merged.csv` vì chỉ là 2 file gốc ghép lại, không code nào dùng, `load_raw()` tạo lại được | `.gitignore` có sẵn không chặn; file gốc khoảng 0,9 MB | 6 cột rò rỉ chỉ còn trong file gốc |
| N14 | Nộp kèm trực tiếp thư mục `data/` trong `Group [Group-ID].zip`, **không** dùng link Google Drive | Đề (mục 4) cho phép nộp thư mục dữ liệu; Drive chỉ dành cho dữ liệu quá lớn, còn dữ liệu ở đây < 1 MB. Link không truy cập được bị trừ 50% điểm | 0 |
