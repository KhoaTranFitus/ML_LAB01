# Nguồn dữ liệu

**Tên:** Fuel consumption ratings
**Cơ quan công bố:** Natural Resources Canada (NRCan), Government of Canada
**Trang dữ liệu:** https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64
**Giấy phép:** Open Government Licence – Canada

## Các file đã dùng (đặt trong `data/raw/`, bản English)
| Năm sử dụng | Tên file | Ngày tải |
|---|---|---|
| 2021–2024 (file gộp 2015–2024, chỉ lấy 4 năm này) | my2015-2024-fuel-consumption-ratings.csv | người dùng tải; xử lý ngày 2026-12-01 |
| 2025 | my2025-fuel-consumption-ratings.csv | người dùng tải; xử lý ngày 2026-12-01 |

File 2015–2024 đọc được bằng `utf-8`; file 2025 dùng `cp1252`.

## Cách nộp dữ liệu
Dữ liệu gốc chưa tới 1 MB, nên **nộp kèm trực tiếp** thư mục `data/` trong file `Group [Group-ID].zip` (đề, mục 4: "a folder containing the dataset or a link to the dataset"). Không dùng link Google Drive, vì đề chỉ gợi ý Drive khi dữ liệu quá lớn và sẽ trừ 50% điểm nếu link không truy cập được.

- `data/raw/`: 2 file CSV gốc, giữ nguyên như khi tải.
- `data/processed/fuel_clean.csv`: dữ liệu đã ghép và làm sạch, tạo lại bằng `preprocess(load_raw())` trong `src/common.py`.

## Ghi chú
- Số liệu đo theo quy trình thử nghiệm chuẩn của Canada, không phải mức tiêu hao thực tế trên đường.
- Các cột KHÔNG dùng làm feature (rò rỉ thông tin từ target): City, Highway, Combined (mpg), CO2 emissions, CO2 rating, Smog rating.
