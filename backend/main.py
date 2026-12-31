from io import BytesIO
import os

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sklearn.ensemble import IsolationForest

from core.finance import forecast_daily_trend, prepare_transactions, transaction_features

app = FastAPI(title="LabLens API", version="0.1.0")
origins = os.getenv("FRONTEND_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def read_csv(contents: bytes) -> pd.DataFrame:
    try:
        frame = pd.read_csv(BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}")
    if frame.empty:
        raise HTTPException(status_code=400, detail="The CSV is empty.")
    return frame


def prepare(frame: pd.DataFrame, date_col: str, amount_col: str) -> pd.DataFrame:
    if date_col not in frame.columns or amount_col not in frame.columns:
        raise HTTPException(status_code=400, detail="Selected date or amount column was not found.")
    data = prepare_transactions(frame, date_col, amount_col)
    if len(data) < 10:
        raise HTTPException(status_code=400, detail="At least 10 valid dated transactions are required.")
    return data


@app.get("/health")
def health():
    return {"status": "ok", "service": "lablens-api"}


@app.post("/api/inspect")
async def inspect_csv(
    file: UploadFile = File(...),
    date_col: str = Form(""),
    amount_col: str = Form(""),
):
    frame = read_csv(await file.read())
    date_candidates = []
    for col in frame.columns:
        parsed = pd.to_datetime(frame[col], errors="coerce")
        if parsed.notna().mean() >= 0.7 and parsed.nunique() >= 3:
            date_candidates.append(str(col))
    numeric_candidates = frame.select_dtypes(include=np.number).columns.tolist()
    if not date_col and date_candidates:
        date_col = date_candidates[0]
    if not amount_col and numeric_candidates:
        amount_col = str(next((c for c in numeric_candidates if any(k in str(c).lower() for k in ("amount", "value", "total", "nominal", "transaction"))), numeric_candidates[0]))
    return {
        "columns": [str(c) for c in frame.columns],
        "date_candidates": date_candidates,
        "numeric_candidates": [str(c) for c in numeric_candidates],
        "date_col": date_col,
        "amount_col": amount_col,
        "rows": int(len(frame)),
    }


@app.post("/api/overview")
async def overview(
    file: UploadFile = File(...),
    date_col: str = Form(...),
    amount_col: str = Form(...),
):
    frame = read_csv(await file.read())
    data = prepare(frame, date_col, amount_col)
    income = float(data.loc[data["_amount"] > 0, "_amount"].sum())
    expenses = float(abs(data.loc[data["_amount"] < 0, "_amount"].sum()))
    daily = data.set_index("_date")["_amount"].resample("D").sum()
    activity = data.assign(day=data["_date"].dt.floor("D")).groupby("day").size()
    return {
        "source": file.filename,
        "valid_transactions": int(len(data)),
        "start_date": data["_date"].min().isoformat(),
        "end_date": data["_date"].max().isoformat(),
        "income": income,
        "expenses": expenses,
        "net_cash_flow": income - expenses,
        "daily_cashflow": [{"date": d.strftime("%Y-%m-%d"), "amount": float(v)} for d, v in daily.items()],
        "activity": [{"date": d.strftime("%Y-%m-%d"), "transactions": int(v)} for d, v in activity.items()],
    }


@app.post("/api/anomalies")
async def anomalies(
    file: UploadFile = File(...),
    date_col: str = Form(...),
    amount_col: str = Form(...),
    contamination: float = Form(0.02),
):
    if not 0.005 <= contamination <= 0.10:
        raise HTTPException(status_code=400, detail="Contamination must be between 0.005 and 0.10.")
    data = prepare(read_csv(await file.read()), date_col, amount_col)
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1)
    labels = model.fit_predict(transaction_features(data))
    scores = model.decision_function(transaction_features(data))
    result = data.copy()
    result["status"] = np.where(labels == -1, "Review", "Typical")
    result["anomaly_score"] = scores
    result["date"] = result["_date"].dt.strftime("%Y-%m-%d %H:%M")
    result["amount"] = result["_amount"]
    rows = result[result["status"] == "Review"].sort_values("anomaly_score").head(100)
    return {
        "flagged_count": int((labels == -1).sum()),
        "total_count": int(len(data)),
        "review": rows.drop(columns=["_date", "_amount"], errors="ignore").replace({np.nan: None}).to_dict(orient="records"),
    }


@app.post("/api/scenario")
async def scenario(
    file: UploadFile = File(...),
    date_col: str = Form(...),
    amount_col: str = Form(...),
    horizon: int = Form(14),
    income_change: float = Form(0.0),
    expense_change: float = Form(0.0),
):
    if not 7 <= horizon <= 30:
        raise HTTPException(status_code=400, detail="Horizon must be between 7 and 30 days.")
    if not -100 <= income_change <= 100:
        raise HTTPException(status_code=400, detail="Income change must be between -100% and 100%.")
    if not -100 <= expense_change <= 100:
        raise HTTPException(status_code=400, detail="Expense change must be between -100% and 100%.")

    data = prepare(read_csv(await file.read()), date_col, amount_col)
    calendar = pd.date_range(
        data["_date"].min().floor("D"),
        data["_date"].max().floor("D"),
        freq="D",
    )
    if len(calendar) < 35:
        raise HTTPException(
            status_code=400,
            detail=f"Scenario analysis requires at least 35 calendar days. This dataset contains {len(calendar)} days.",
        )

    positive = data[data["_amount"] > 0]
    negative = data[data["_amount"] < 0]
    income = positive.groupby(positive["_date"].dt.floor("D"))["_amount"].sum().reindex(calendar, fill_value=0.0)
    expenses = -negative.groupby(negative["_date"].dt.floor("D"))["_amount"].sum().reindex(calendar, fill_value=0.0)
    income_series = income.rename("amount").rename_axis("_date").reset_index()
    expense_series = expenses.rename("amount").rename_axis("_date").reset_index()

    try:
        income_result = forecast_daily_trend(income_series, horizon)
        expense_result = forecast_daily_trend(expense_series, horizon)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    income_base = np.maximum(income_result["future"]["predicted_amount"].to_numpy(dtype=float), 0.0)
    expense_base = np.maximum(expense_result["future"]["predicted_amount"].to_numpy(dtype=float), 0.0)
    income_factor = 1.0 + income_change / 100.0
    expense_factor = 1.0 + expense_change / 100.0
    income_scenario = income_base * income_factor
    expense_scenario = expense_base * expense_factor
    dates = income_result["future"]["date"]

    return {
        "horizon": horizon,
        "income_change": income_change,
        "expense_change": expense_change,
        "baseline": {
            "income": float(income_base.sum()),
            "expenses": float(expense_base.sum()),
            "net_cash_flow": float(income_base.sum() - expense_base.sum()),
        },
        "scenario": {
            "income": float(income_scenario.sum()),
            "expenses": float(expense_scenario.sum()),
            "net_cash_flow": float(income_scenario.sum() - expense_scenario.sum()),
        },
        "daily": [
            {
                "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                "baseline_net": float(inc - exp),
                "scenario_net": float(inc_s - exp_s),
            }
            for date, inc, exp, inc_s, exp_s in zip(dates, income_base, expense_base, income_scenario, expense_scenario)
        ],
    }


@app.post("/api/forecast")
async def forecast(
    file: UploadFile = File(...),
    date_col: str = Form(...),
    amount_col: str = Form(...),
    metric: str = Form("Net cash flow"),
    horizon: int = Form(14),
):
    if metric not in {"Net cash flow", "Income", "Expenses"}:
        raise HTTPException(status_code=400, detail="Unsupported forecast metric.")
    if not 7 <= horizon <= 30:
        raise HTTPException(status_code=400, detail="Horizon must be between 7 and 30 days.")
    data = prepare(read_csv(await file.read()), date_col, amount_col)
    # Keep the same calendar window for every metric. Otherwise, income or
    # expense series can start/end later than the transaction dataset when
    # the first/last days contain no transactions of that sign.
    calendar = pd.date_range(
        data["_date"].min().floor("D"),
        data["_date"].max().floor("D"),
        freq="D",
    )
    if metric == "Net cash flow":
        values = data.groupby(data["_date"].dt.floor("D"))["_amount"].sum()
    elif metric == "Income":
        positive = data[data["_amount"] > 0]
        values = positive.groupby(positive["_date"].dt.floor("D"))["_amount"].sum()
    else:
        negative = data[data["_amount"] < 0]
        values = -negative.groupby(negative["_date"].dt.floor("D"))["_amount"].sum()

    values = values.reindex(calendar, fill_value=0.0)
    series = values.rename("amount").rename_axis("_date").reset_index()
    if len(series) < 35:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Forecasting requires at least 35 calendar days of transaction history. "
                f"This dataset contains {len(series)} days. Upload a dataset covering a longer period."
            ),
        )
    try:
        result = forecast_daily_trend(series, horizon)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "metric": metric,
        "future": [{"date": row.date.strftime("%Y-%m-%d"), "predicted_amount": float(row.predicted_amount)} for row in result["future"].itertuples()],
        "metrics": result["metrics"],
        "holdout": [
            {"date": pd.Timestamp(d).strftime("%Y-%m-%d"), "actual": float(a), "trend": float(p), "last_day": float(n), "weekly": float(s)}
            for d, a, p, n, s in zip(result["holdout_dates"], result["actual"], result["predicted"], result["naive"], result["seasonal"])
        ],
    }
