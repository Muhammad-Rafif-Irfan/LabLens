import numpy as np
import pandas as pd

from core.finance import forecast_daily_trend, prepare_transactions, transaction_features


def test_prepare_transactions_parses_and_drops_invalid_rows():
    frame = pd.DataFrame({
        "when": ["2026-01-01", "2026-01-02", "not-a-date"],
        "value": [100.0, -25.0, 50.0],
    })
    result = prepare_transactions(frame, "when", "value")
    assert len(result) == 2
    assert result["_amount"].tolist() == [100.0, -25.0]


def test_transaction_features_are_finite_and_have_expected_columns():
    frame = pd.DataFrame({
        "_date": pd.to_datetime(["2026-01-01 09:00", "2026-01-02 18:00"]),
        "_amount": [100.0, -50.0],
    })
    features = transaction_features(frame)
    assert list(features.columns) == ["amount", "log_amount", "hour", "day_of_week", "day_of_month"]
    assert np.isfinite(features.to_numpy()).all()


def test_forecast_returns_requested_horizon_and_validation_metrics():
    dates = pd.date_range("2026-01-01", periods=70, freq="D")
    values = 1000 + np.arange(70) * 3 + 80 * np.sin(np.arange(70) * 2 * np.pi / 7)
    series = pd.DataFrame({"_date": dates, "amount": values})
    result = forecast_daily_trend(series, horizon=12)
    assert len(result["future"]) == 12
    assert len(result["actual"]) == len(result["predicted"])
    assert set(["trend_mae", "naive_mae", "seasonal_mae", "trend_rmse"]).issubset(result["metrics"])
    assert np.isfinite(result["future"]["predicted_amount"]).all()
