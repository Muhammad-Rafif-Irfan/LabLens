"""Financial transaction preparation and conservative trend forecasting."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error


def prepare_transactions(frame: pd.DataFrame, date_col: str, amount_col: str) -> pd.DataFrame:
    data = frame.copy()
    data["_date"] = pd.to_datetime(data[date_col], errors="coerce")
    data["_amount"] = pd.to_numeric(data[amount_col], errors="coerce")
    data = data.dropna(subset=["_date", "_amount"]).copy()
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["_amount"])
    data["_date"] = data["_date"].dt.tz_localize(None)
    return data.sort_values("_date").reset_index(drop=True)


def daily_financial_series(data: pd.DataFrame) -> pd.DataFrame:
    daily = data.set_index("_date")["_amount"].resample("D").sum().asfreq("D", fill_value=0)
    return daily.rename("amount").reset_index()


def _features(dates: pd.Series, origin: pd.Timestamp) -> np.ndarray:
    t = (dates - origin).dt.days.to_numpy(dtype=float)
    weekday = pd.get_dummies(dates.dt.dayofweek).reindex(columns=range(7), fill_value=0).to_numpy(dtype=float)
    return np.column_stack([t, weekday[:, 1:]])


def forecast_daily_trend(series: pd.DataFrame, horizon: int = 14) -> dict:
    values = series["amount"].to_numpy(dtype=float)
    dates = pd.to_datetime(series["_date"])
    n = len(values)
    if n < 35:
        raise ValueError("Need at least 35 daily observations for a meaningful trend evaluation.")

    split = max(28, int(n * 0.8))
    if n - split < 5:
        split = n - 5
    origin = dates.iloc[0]
    x = _features(dates, origin)
    predictions = []
    actual = values[split:]
    for idx in range(split, n):
        model = Ridge(alpha=10.0)
        model.fit(x[:idx], values[:idx])
        predictions.append(float(model.predict(x[idx:idx + 1])[0]))

    predictions = np.asarray(predictions)
    naive = np.asarray([values[i - 1] for i in range(split, n)])
    seasonal = np.asarray([values[i - 7] if i >= 7 else values[i - 1] for i in range(split, n)])
    metrics = {
        "trend_mae": float(mean_absolute_error(actual, predictions)),
        "naive_mae": float(mean_absolute_error(actual, naive)),
        "seasonal_mae": float(mean_absolute_error(actual, seasonal)),
        "trend_rmse": float(np.sqrt(mean_squared_error(actual, predictions))),
    }
    model = Ridge(alpha=10.0).fit(x, values)
    future_dates = pd.date_range(dates.iloc[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    future_x = _features(pd.Series(future_dates), origin)
    future_values = model.predict(future_x)
    future = pd.DataFrame({"date": future_dates, "predicted_amount": future_values})
    return {
        "future": future,
        "history": series.copy(),
        "holdout_dates": dates.iloc[split:].reset_index(drop=True),
        "actual": actual,
        "predicted": predictions,
        "naive": naive,
        "seasonal": seasonal,
        "metrics": metrics,
        "selected_model": "Ridge trend + day-of-week effects",
    }


def transaction_features(data: pd.DataFrame) -> pd.DataFrame:
    amount = data["_amount"].astype(float)
    dates = data["_date"]
    features = pd.DataFrame(index=data.index)
    features["amount"] = amount
    features["log_amount"] = np.sign(amount) * np.log1p(np.abs(amount))
    features["hour"] = dates.dt.hour
    features["day_of_week"] = dates.dt.dayofweek
    features["day_of_month"] = dates.dt.day
    return features.replace([np.inf, -np.inf], np.nan).fillna(0)
