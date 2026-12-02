"""Train toàn bộ model, lưu bảng so sánh và model tốt nhất.

Chạy:  python -m src.train
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from src import config
from src.common import load_raw, preprocess, split, evaluate


def build_models() -> dict:
    """Trả về dict {tên model: (danh sách feature, pipeline sklearn)}.

    TODO: mỗi người thêm model của mình (thiết kế: docs/week1_summary.md mục 3).
      BASE = engine_size_l, cylinders, gears, model_year
             + one-hot fuel_type, trans_type, vehicle_group
      M1 – Trần Đình Khoa:    comb_l100 ~ engine_size_l (baseline)
      M2 – Nguyễn Trung Hiếu: comb_l100 ~ BASE
      M3 – Trịnh Tấn Phát:    comb_l100 ~ BASE bỏ cylinders (kiểm tra đa cộng tuyến)
      M4 – Lê Minh Đức:       log(comb_l100) ~ BASE (np.exp trước khi evaluate)
      M5 – Lại Minh Thông:    comb_l100 ~ BASE + engine_size_l × vehicle_group
    """
    models = {}

    # M1 – baseline: chỉ dung tích động cơ (notebooks/03_model_M1.ipynb)
    m1_features = ["engine_size_l"]
    models["M1"] = (m1_features, Pipeline([
        ("pre", ColumnTransformer([("num", "passthrough", m1_features)])),
        ("lr", LinearRegression()),
    ]))

    return models


def main():
    df = preprocess(load_raw())
    X_train, X_test, y_train, y_test = split(df)

    rows = []
    for name, model in build_models().items():
        # TODO: fit, predict, đổi về L/100 km nếu là model log, rồi evaluate
        pass

    config.RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(config.RESULTS_DIR / "comparison.csv", index=False)
    # TODO: lưu model tốt nhất: joblib.dump(model, config.MODELS_DIR / "best_model.pkl")


if __name__ == "__main__":
    main()