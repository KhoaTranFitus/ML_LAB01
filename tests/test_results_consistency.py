import pandas as pd

from src import config


def test_comparison_and_model_selection_agree():
    a = pd.read_csv(config.RESULTS_DIR / "comparison.csv").set_index("model")
    b = pd.read_csv(config.RESULTS_DIR / "model_selection.csv").set_index("model")
    cols = ["MAE", "RMSE", "R2", "CV_RMSE_mean", "CV_RMSE_std",
            "Group_RMSE_mean", "Group_RMSE_std", "columns"]
    pd.testing.assert_frame_equal(a[cols], b[cols], atol=1e-4, check_dtype=False)
    assert a.index[a["selected"]].tolist() == b.index[b["selected"]].tolist()
