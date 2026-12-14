import math
import numpy as np
import pandas as pd

from src.modeling.train_evaluate import compute_threshold_metrics


def transform_features_pandas(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Hour"] = np.floor(out["Time"] / 3600.0)
    out["HourOfDay"] = out["Hour"] % 24
    out["IsNightTx"] = np.where((out["HourOfDay"] >= 0) & (out["HourOfDay"] <= 5), 1.0, 0.0)
    out["LogAmount"] = np.log1p(out["Amount"])
    return out


def test_temporal_and_log_features():
    raw = pd.DataFrame({
        "Time": [0.0, 7200.0, 43200.0],
        "Amount": [0.0, 99.0, 250.0],
    })
    res = transform_features_pandas(raw)

    assert list(res["HourOfDay"]) == [0.0, 2.0, 12.0]
    assert list(res["IsNightTx"]) == [1.0, 1.0, 0.0]
    assert math.isclose(res.loc[0, "LogAmount"], 0.0, rel_tol=1e-6)
    assert math.isclose(res.loc[1, "LogAmount"], math.log1p(99.0), rel_tol=1e-6)


def test_threshold_calibration_reduces_false_positives():
    y_true = np.array([0, 0, 0, 1, 1])
    p_fraud = np.array([0.12, 0.58, 0.74, 0.85, 0.94])

    metrics_05 = compute_threshold_metrics(y_true, p_fraud, threshold=0.50)
    metrics_08 = compute_threshold_metrics(y_true, p_fraud, threshold=0.80)

    assert metrics_05["FP"] == 2
    assert metrics_08["FP"] == 0
    assert metrics_08["TP"] == 2
    assert metrics_08["F1"] == 1.0