"""Train toàn bộ model, lưu bảng so sánh và model tốt nhất.

Chạy:  python -m src.train
"""
import pandas as pd

from src import config
from src.common import load_raw, preprocess, split, evaluate


def build_models() -> dict:
    """Trả về dict {tên model: (danh sách feature, pipeline sklearn)}.

    TODO: mỗi người thêm model của mình (thiết kế đã chốt trong notebook 03–07).
      M1 – [Tên]: tiêu hao ~ engine size
      M2 – [Tên]: M1 + cylinders, fuel type, trans_type, gears, vehicle group
      M3 – [Tên]: M2 bỏ cylinders (kiểm tra đa cộng tuyến)
      M4 – [Tên]: log(tiêu hao) ~ biến của M2
      M5 – [Tên]: M2 + engine size² + tương tác
    """
    return {}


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
