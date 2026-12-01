# Lab 01 – Dự đoán mức tiêu hao nhiên liệu ô tô bằng Linear Regression

**Nhóm:** [Group ID] — Trần Đình Khoa (24127426), Nguyễn Trung Hiếu (24127370), Trịnh Tấn Phát (24127485), Lê Minh Đức (24127025), Lại Minh Thông (24127127)

## Bài toán
Dự đoán mức tiêu hao nhiên liệu kết hợp (`Combined (L/100 km)`) của ô tô từ các thông số kỹ thuật:
dung tích động cơ, số xi-lanh, hộp số, loại nhiên liệu, phân khúc xe, năm sản xuất.

## Dữ liệu
Fuel Consumption Ratings – Natural Resources Canada (Open Government Portal).
Chi tiết nguồn và link tải: xem `data/DATA_SOURCE.md`.

## Cấu trúc thư mục
```
Group_ID/
├── README.md                 # File này
├── requirements.txt          # Thư viện cần cài
├── .gitignore
├── data/
│   ├── DATA_SOURCE.md        # Nguồn dữ liệu và cách nộp dữ liệu
│   ├── raw/                  # File CSV gốc tải từ open.canada.ca (không sửa)
│   └── processed/            # Dữ liệu đã ghép và làm sạch
├── notebooks/
│   ├── 01_data_description.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_model_M1.ipynb … 07_model_M5.ipynb   # Mỗi người một notebook
│   └── 08_comparison_interpretation.ipynb
├── src/
│   ├── config.py             # Đường dẫn, hằng số, tên cột
│   ├── features.py           # Xử lý cột Transmission, Vehicle class, ...
│   ├── common.py             # load / preprocess / split / evaluate dùng chung
│   └── train.py              # Train toàn bộ model, lưu bảng so sánh và model tốt nhất
├── models/                   # Model đã train (.pkl)
├── results/
│   ├── comparison.csv        # Bảng chỉ số các model (sinh ra từ train.py)
│   └── figures/              # Biểu đồ xuất từ notebook
├── app/
│   ├── app.py                # Ứng dụng Streamlit
│   └── assets/
├── report/
│   ├── report_outline.md     # Dàn ý báo cáo
│   └── figures/              # Hình dùng trong báo cáo
├── video/                    # Video demo app
└── docs/
    ├── phan_cong.md          # Bảng phân công và tiến độ
    └── meeting_notes.md      # Biên bản họp nhóm
```

## Cách chạy
```bash
pip install -r requirements.txt

# 1. Đặt các file CSV gốc vào data/raw/
# 2. Train và so sánh các model
python -m src.train

# 3. Chạy app
streamlit run app/app.py
```

## Phân công
Xem `docs/phan_cong.md`.
