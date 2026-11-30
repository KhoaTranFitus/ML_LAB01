"""Các hàm tạo / biến đổi feature.

Người phụ trách: [Tên]
"""
import pandas as pd


def parse_transmission(df: pd.DataFrame, col: str = "Transmission") -> pd.DataFrame:
    """Tách mã hộp số (vd: 'AS8', 'M6', 'AV') thành 2 cột:
    - trans_type : A, AS, AM, AV, M
    - gears      : số cấp số (AV không có số cấp -> nhóm tự quyết định cách xử lý)

    TODO: viết code tách bằng regex, ghi lại cách xử lý AV trong báo cáo.
    """
    raise NotImplementedError


def group_vehicle_class(df: pd.DataFrame, col: str = "Vehicle class") -> pd.DataFrame:
    """Gom các phân khúc chi tiết thành 5–6 nhóm lớn
    (vd: sedan nhỏ, sedan lớn, SUV nhỏ, SUV tiêu chuẩn, bán tải, van).

    TODO: xem df[col].value_counts() trong notebook EDA rồi viết bảng ánh xạ.
    """
    raise NotImplementedError


def add_model_specific_features(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Feature riêng cho từng model (vd: engine_size² cho M5, tương tác cho M5).

    TODO: mỗi người bổ sung nhánh cho model của mình.
    """
    return df
