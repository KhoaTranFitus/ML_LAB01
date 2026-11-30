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

## Link Google Drive (công khai, giữ ít nhất 2 năm)
[dán link vào đây — kiểm tra bằng trình duyệt ẩn danh trước khi nộp]

## Ghi chú
- Số liệu đo theo quy trình thử nghiệm chuẩn của Canada, không phải mức tiêu hao thực tế trên đường.
- Các cột KHÔNG dùng làm feature (rò rỉ thông tin từ target): City, Highway, Combined (mpg), CO2 emissions, CO2 rating, Smog rating.
