from io import BytesIO
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
# Build Matplotlib's font lookup cache during application import, before
# the first PDF request can compete with Render's health checks.
font_manager.findfont("DejaVu Sans")
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sklearn.ensemble import IsolationForest

from core.finance import forecast_daily_trend, prepare_transactions, transaction_features

app = FastAPI(title="LabLens API", version="0.1.0")
# Render frontend origin(s), comma-separated. Wildcard is supported for
# this public, stateless API; browser requests do not use cookie credentials.
origins = [origin.strip().rstrip("/") for origin in os.getenv("FRONTEND_ORIGINS", "*").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=False,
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


def prepare(frame: pd.DataFrame, date_col: str, amount_col: str, amount_mappings: str = "") -> pd.DataFrame:
    import json
    if date_col not in frame.columns:
        raise HTTPException(status_code=400, detail="Selected date column was not found.")
    try:
        mappings = json.loads(amount_mappings) if amount_mappings else []
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Amount column mappings must be valid JSON.")
    if mappings:
        if not isinstance(mappings, list) or len(mappings) > 30:
            raise HTTPException(status_code=400, detail="Select between 1 and 30 monetary columns.")
        parts = []
        for item in mappings:
            if not isinstance(item, dict) or item.get("column") not in frame.columns or item.get("kind") not in {"signed", "income", "expense"}:
                raise HTTPException(status_code=400, detail="Each monetary column needs a valid column and category.")
            part = pd.DataFrame({"_date": pd.to_datetime(frame[date_col], errors="coerce"), "_amount": pd.to_numeric(frame[item["column"]], errors="coerce")})
            part = part.dropna(subset=["_date", "_amount"])
            if item["kind"] == "income": part["_amount"] = part["_amount"].abs()
            elif item["kind"] == "expense": part["_amount"] = -part["_amount"].abs()
            part["category"] = str(item["column"])
            parts.append(part)
        data = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["_date", "_amount", "category"])
        data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["_amount"])
        data["_date"] = pd.to_datetime(data["_date"]).dt.tz_localize(None)
        data = data.sort_values("_date").reset_index(drop=True)
    else:
        if amount_col not in frame.columns: raise HTTPException(status_code=400, detail="Selected amount column was not found.")
        data = prepare_transactions(frame, date_col, amount_col)
        data["category"] = "Uncategorized"
    if len(data) < 10: raise HTTPException(status_code=400, detail="At least 10 valid dated transactions are required.")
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
    date_values = pd.to_datetime(frame[date_col], errors="coerce") if date_col in frame.columns else pd.Series(dtype="datetime64[ns]")
    valid_dates = date_values.dropna()
    return {
        "columns": [str(c) for c in frame.columns],
        "date_candidates": date_candidates,
        "numeric_candidates": [str(c) for c in numeric_candidates],
        "date_col": date_col,
        "amount_col": amount_col,
        "rows": int(len(frame)),
        "start_date": valid_dates.min().strftime("%Y-%m-%d") if len(valid_dates) else None,
        "end_date": valid_dates.max().strftime("%Y-%m-%d") if len(valid_dates) else None,
    }


@app.post("/api/overview")
async def overview(
    file: UploadFile = File(...),
    date_col: str = Form(...),
    amount_col: str = Form(...),
    amount_mappings: str = Form(""),
):
    frame = read_csv(await file.read())
    data = prepare(frame, date_col, amount_col, amount_mappings)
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


@app.post("/api/correlation")
async def correlation(
    file: UploadFile = File(...),
    date_col: str = Form(...),
    amount_col: str = Form(""),
    amount_mappings: str = Form(""),
):
    import json
    frame = read_csv(await file.read())
    if date_col not in frame.columns:
        raise HTTPException(status_code=400, detail="Selected date column was not found.")
    try:
        mappings = json.loads(amount_mappings) if amount_mappings else []
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Amount column mappings must be valid JSON.")
    if not isinstance(mappings, list) or len(mappings) < 2:
        raise HTTPException(status_code=400, detail="Select at least two monetary columns to calculate correlation.")
    if len(mappings) > 20:
        raise HTTPException(status_code=400, detail="Correlation supports up to 20 monetary columns at a time.")
    daily = pd.DataFrame({"_date": pd.to_datetime(frame[date_col], errors="coerce")})
    selected = []
    for item in mappings:
        if not isinstance(item, dict) or item.get("column") not in frame.columns or item.get("kind") not in {"signed", "income", "expense"}:
            raise HTTPException(status_code=400, detail="Each monetary column needs a valid column and classification.")
        column = str(item["column"])
        values = pd.to_numeric(frame[column], errors="coerce")
        if item["kind"] == "income": values = values.abs()
        elif item["kind"] == "expense": values = -values.abs()
        daily[column] = values
        selected.append(column)
    daily = daily.dropna(subset=["_date"])
    daily["_date"] = daily["_date"].dt.floor("D")
    aggregated = daily.groupby("_date")[selected].sum(min_count=1).fillna(0.0)
    if len(aggregated) < 3:
        raise HTTPException(status_code=400, detail="At least three distinct dates are required for correlation analysis.")
    pearson = aggregated.corr(method="pearson")
    spearman = aggregated.corr(method="spearman")
    def matrix_payload(matrix):
        return [{"column": str(row), "values": [None if pd.isna(matrix.loc[row, col]) else float(matrix.loc[row, col]) for col in selected]} for row in selected]
    pairs = []
    for i, first in enumerate(selected):
        for second in selected[i + 1:]:
            value = pearson.loc[first, second]
            rank = spearman.loc[first, second]
            strength = "Unavailable" if pd.isna(value) else ("Strong" if abs(value) >= .7 else ("Moderate" if abs(value) >= .4 else "Weak"))
            pairs.append({"first": first, "second": second, "pearson": None if pd.isna(value) else float(value), "spearman": None if pd.isna(rank) else float(rank), "strength": strength})
    pairs.sort(key=lambda item: abs(item["pearson"]) if item["pearson"] is not None else -1, reverse=True)
    return {"columns": selected, "observations": int(len(aggregated)), "period_start": aggregated.index.min().strftime("%Y-%m-%d"), "period_end": aggregated.index.max().strftime("%Y-%m-%d"), "pearson": matrix_payload(pearson), "spearman": matrix_payload(spearman), "pairs": pairs}

@app.post("/api/anomalies")
async def anomalies(
    file: UploadFile = File(...),
    date_col: str = Form(...),
    amount_col: str = Form(...),
    amount_mappings: str = Form(""),
    contamination: float = Form(0.02),
):
    if not 0.005 <= contamination <= 0.10:
        raise HTTPException(status_code=400, detail="Contamination must be between 0.005 and 0.10.")
    data = prepare(read_csv(await file.read()), date_col, amount_col, amount_mappings)
    result = data.copy()
    result["status"] = "Typical"
    result["anomaly_score"] = np.nan
    methods = []
    for category, indices in result.groupby("category").groups.items():
        group = result.loc[indices]
        features = transaction_features(group)
        if len(group) < 10:
            methods.append({"category": str(category), "method": "insufficient_samples", "count": int(len(group))})
            continue
        model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1)
        labels = model.fit_predict(features)
        scores = model.decision_function(features)
        result.loc[indices, "status"] = np.where(labels == -1, "Review", "Typical")
        result.loc[indices, "anomaly_score"] = scores
        methods.append({"category": str(category), "method": "category_isolation_forest", "count": int(len(group))})
    result["date"] = result["_date"].dt.strftime("%Y-%m-%d %H:%M")
    result["amount"] = result["_amount"]
    flagged = result[result["status"] == "Review"].copy()
    category_summary = []
    for category, group in result.groupby("category", dropna=False):
        category_flagged = group[group["status"] == "Review"]
        category_summary.append({
            "category": str(category), "total_count": int(len(group)),
            "flagged_count": int(len(category_flagged)),
            "flagged_share": float(len(category_flagged) / len(group) * 100) if len(group) else 0.0,
            "average_score": float(category_flagged["anomaly_score"].mean()) if len(category_flagged) else None,
        })
    category_summary.sort(key=lambda item: item["flagged_count"], reverse=True)
    timeline = flagged.assign(day=flagged["_date"].dt.strftime("%Y-%m-%d")).groupby(["day", "category"]).size().reset_index(name="count")
    rows = flagged.sort_values("anomaly_score").head(500)
    return {
        "flagged_count": int(len(flagged)), "total_count": int(len(data)),
        "contamination": float(contamination), "category_summary": category_summary,
        "category_timeline": [{"date": row.day, "category": str(row.category), "count": int(row.count)} for row in timeline.itertuples()],
        "category_methods": methods,
        "review": rows.drop(columns=["_date", "_amount"], errors="ignore").replace({np.nan: None}).to_dict(orient="records"),
    }


@app.post("/api/scenario")
async def scenario(
    file: UploadFile = File(...),
    date_col: str = Form(...),
    amount_col: str = Form(...),
    amount_mappings: str = Form(""),
    horizon: int = Form(14),
    scenario_events: str = Form("[]"),
):
    import json
    from datetime import date

    if not 7 <= horizon <= 30:
        raise HTTPException(status_code=400, detail="Horizon must be between 7 and 30 days.")
    try:
        events = json.loads(scenario_events or "[]")
        mappings = json.loads(amount_mappings or "[]")
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Scenario events and amount mappings must be valid JSON.")
    if not isinstance(events, list) or len(events) > 30:
        raise HTTPException(status_code=400, detail="Provide between 0 and 30 scenario events.")
    data = prepare(read_csv(await file.read()), date_col, amount_col, amount_mappings)
    if not mappings:
        mappings = [{"column": "Uncategorized", "kind": "signed"}]
    category_kind = {}
    for item in mappings:
        col, kind = str(item.get("column")), item.get("kind")
        if kind not in {"income", "expense", "signed"}:
            raise HTTPException(status_code=400, detail="Invalid monetary category mapping.")
        category_kind[col] = kind
    # A signed amount column can contain both inflows and outflows. Split it
    # into independent forecast series so an income event never adjusts expenses.
    signed_categories = {name for name, kind in category_kind.items() if kind == "signed"}
    for name in signed_categories:
        income_name, expense_name = f"{name} (income)", f"{name} (expense)"
        data.loc[(data["category"] == name) & (data["_amount"] > 0), "category"] = income_name
        data.loc[(data["category"] == name) & (data["_amount"] < 0), "category"] = expense_name
        category_kind[income_name] = "income"
        category_kind[expense_name] = "expense"
    if any(not isinstance(event, dict) or event.get("factor") not in {"income_pct", "expense_pct", "one_time_income", "one_time_expense"} for event in events):
        raise HTTPException(status_code=400, detail="Each scenario event needs a supported financial factor.")
    for index, event in enumerate(events):
        category = event.get("category")
        if category not in category_kind:
            raise HTTPException(status_code=400, detail=f"Scenario event {index + 1} must target a mapped monetary category.")
        expected = "income" if event["factor"] in {"income_pct", "one_time_income"} else "expense"
        if category_kind[category] == "signed":
            category = f"{category} ({expected})"
            event["category"] = category
        kind = category_kind.get(category)
        if kind != expected:
            raise HTTPException(status_code=400, detail=f"Scenario event {index + 1} targets a category with the wrong financial type.")
        try:
            start_day = date.fromisoformat(event.get("start_date", ""))
            end_day = date.fromisoformat(event.get("end_date") or event.get("start_date", ""))
            value = float(event.get("value"))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail=f"Scenario event {index + 1} has an invalid date or value.")
        if end_day < start_day:
            raise HTTPException(status_code=400, detail=f"Scenario event {index + 1} ends before it starts.")
        if event["factor"].endswith("_pct") and not -100 <= value <= 300:
            raise HTTPException(status_code=400, detail="Percentage changes must be between -100% and 300%.")
        if event["factor"].startswith("one_time") and (not 0 <= value <= 1_000_000_000_000 or start_day != end_day):
            raise HTTPException(status_code=400, detail="One-time amounts must be non-negative and use a single date.")

    calendar = pd.date_range(data["_date"].min().floor("D"), data["_date"].max().floor("D"), freq="D")
    if len(calendar) < 35:
        raise HTTPException(status_code=400, detail=f"Scenario analysis requires at least 35 calendar days. This dataset contains {len(calendar)} days.")
    dates = None
    category_results = {}
    applied_events = []
    for category, group in data.groupby("category"):
        kind = category_kind.get(str(category), "signed")
        daily_raw = group.assign(day=group["_date"].dt.floor("D")).groupby("day")["_amount"].sum().reindex(calendar, fill_value=0.0)
        effective_kind = kind
        if kind == "signed":
            effective_kind = "income" if daily_raw.sum() >= 0 else "expense"
        values = daily_raw if effective_kind == "income" else -daily_raw
        values = values.clip(lower=0)
        series = values.rename("amount").rename_axis("_date").reset_index()
        try:
            predicted = forecast_daily_trend(series, horizon)["future"]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Category {category}: {exc}")
        base = np.maximum(predicted["predicted_amount"].to_numpy(dtype=float), 0.0)
        if dates is None:
            dates = pd.DatetimeIndex(pd.to_datetime(predicted["date"])).normalize()
        category_results[str(category)] = {"kind": effective_kind, "baseline": base, "scenario": base.copy()}
    for index, event in enumerate(events):
        category = event["category"]
        if category not in category_results:
            raise HTTPException(status_code=400, detail=f"Scenario event {index + 1} refers to an unavailable category.")
        start_day = pd.Timestamp(event["start_date"])
        end_day = pd.Timestamp(event.get("end_date") or event["start_date"])
        mask = (dates >= start_day) & (dates <= end_day)
        if not mask.any():
            raise HTTPException(status_code=400, detail=f"Scenario event {index + 1} is outside the forecast period.")
        target = category_results[category]["scenario"]
        factor, value = event["factor"], float(event["value"])
        if factor.endswith("_pct"):
            target[mask] *= 1.0 + value / 100.0
        else:
            target[mask] += value
        applied_events.append({"label": str(event.get("label") or factor.replace("_", " ").title())[:80], "category": category, "factor": factor, "start_date": start_day.strftime("%Y-%m-%d"), "end_date": end_day.strftime("%Y-%m-%d"), "value": value})
    daily = []
    category_daily = []
    total_income_base = np.zeros(len(dates)); total_expense_base = np.zeros(len(dates))
    total_income_scenario = np.zeros(len(dates)); total_expense_scenario = np.zeros(len(dates))
    for category, item in category_results.items():
        sign = 1 if item["kind"] == "income" else -1
        if sign == 1:
            total_income_base += item["baseline"]; total_income_scenario += item["scenario"]
        else:
            total_expense_base += item["baseline"]; total_expense_scenario += item["scenario"]
        for i, day in enumerate(dates):
            category_daily.append({"date": day.strftime("%Y-%m-%d"), "category": category, "kind": item["kind"], "baseline": float(item["baseline"][i]), "scenario": float(item["scenario"][i])})
    for i, day in enumerate(dates):
        daily.append({"date": day.strftime("%Y-%m-%d"), "baseline_income": float(total_income_base[i]), "baseline_expenses": float(total_expense_base[i]), "baseline_net": float(total_income_base[i]-total_expense_base[i]), "scenario_income": float(total_income_scenario[i]), "scenario_expenses": float(total_expense_scenario[i]), "scenario_net": float(total_income_scenario[i]-total_expense_scenario[i]), "difference": float((total_income_scenario[i]-total_expense_scenario[i])-(total_income_base[i]-total_expense_base[i]))})
    return {
        "horizon": horizon, "events": applied_events, "category_daily": category_daily,
        "category_totals": [{"category": category, "kind": item["kind"], "baseline": float(item["baseline"].sum()), "scenario": float(item["scenario"].sum()), "impact": float(item["scenario"].sum()-item["baseline"].sum())} for category,item in category_results.items()],
        "baseline": {"income": float(total_income_base.sum()), "expenses": float(total_expense_base.sum()), "net_cash_flow": float(total_income_base.sum()-total_expense_base.sum())},
        "scenario": {"income": float(total_income_scenario.sum()), "expenses": float(total_expense_scenario.sum()), "net_cash_flow": float(total_income_scenario.sum()-total_expense_scenario.sum())},
        "daily": daily,
    }


@app.post("/api/report")
async def generate_report(
    file: UploadFile = File(...),
    date_col: str = Form(...),
    amount_col: str = Form(...),
    amount_mappings: str = Form(""),
    report_sections: str = Form("{}"),
    contamination: float = Form(0.02),
    metric: str = Form("Net cash flow"),
    horizon: int = Form(14),
    scenario_horizon: int = Form(14),
    scenario_events: str = Form("[]"),
):
    import json
    from datetime import datetime, timezone
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

    try:
        sections = json.loads(report_sections or "{}")
        events = json.loads(scenario_events or "[]")
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Report configuration is invalid.")
    if not isinstance(sections, dict):
        raise HTTPException(status_code=400, detail="Report sections must be an object.")
    selected = {key: bool(sections.get(key)) for key in ("overview", "anomalies", "forecast", "scenario", "correlation")}
    if not any(selected.values()):
        raise HTTPException(status_code=400, detail="Run at least one analysis before generating a report.")

    data = prepare(read_csv(await file.read()), date_col, amount_col, amount_mappings)
    results = {}
    if selected["overview"]:
        income_total = float(data.loc[data["_amount"] > 0, "_amount"].sum())
        expenses_total = float(abs(data.loc[data["_amount"] < 0, "_amount"].sum()))
        daily = data.set_index("_date")["_amount"].resample("D").sum()
        results["overview"] = {
            "income": income_total, "expenses": expenses_total, "net": income_total - expenses_total,
            "transactions": int(len(data)), "start": data["_date"].min(), "end": data["_date"].max(),
            "daily": daily,
        }
    if selected["anomalies"]:
        if not 0.005 <= contamination <= 0.10:
            raise HTTPException(status_code=400, detail="Contamination must be between 0.005 and 0.10.")
        anomaly_data = data.copy()
        anomaly_data["status"] = "Typical"
        anomaly_data["score"] = np.nan
        methods = []
        for category, indices in anomaly_data.groupby("category").groups.items():
            group = anomaly_data.loc[indices]
            if len(group) < 10:
                methods.append({"category": str(category), "method": "insufficient_samples", "count": int(len(group))})
                continue
            model = IsolationForest(n_estimators=200, contamination=contamination, random_state=42, n_jobs=-1)
            labels = model.fit_predict(transaction_features(group))
            scores = model.decision_function(transaction_features(group))
            anomaly_data.loc[indices, "status"] = np.where(labels == -1, "Review", "Typical")
            anomaly_data.loc[indices, "score"] = scores
            methods.append({"category": str(category), "method": "category_isolation_forest", "count": int(len(group))})
        flagged = anomaly_data[anomaly_data["status"] == "Review"].copy()
        summary = []
        for category, group in anomaly_data.groupby("category", dropna=False):
            count = int((group["status"] == "Review").sum())
            summary.append({"category": str(category), "total": int(len(group)), "flagged": count})
        results["anomalies"] = {
            "count": int(len(flagged)), "total": len(data),
            "rows": flagged.sort_values("score").head(12), "summary": summary, "methods": methods,
        }
    if selected["forecast"]:
        if metric not in {"Net cash flow", "Income", "Expenses"} or not 7 <= horizon <= 30:
            raise HTTPException(status_code=400, detail="Forecast settings are invalid.")
        calendar = pd.date_range(data["_date"].min().floor("D"), data["_date"].max().floor("D"), freq="D")
        if metric == "Net cash flow":
            values = data.groupby(data["_date"].dt.floor("D"))["_amount"].sum()
        elif metric == "Income":
            subset = data[data["_amount"] > 0]
            values = subset.groupby(subset["_date"].dt.floor("D"))["_amount"].sum()
        else:
            subset = data[data["_amount"] < 0]
            values = -subset.groupby(subset["_date"].dt.floor("D"))["_amount"].sum()
        series = values.reindex(calendar, fill_value=0.0).rename("amount").rename_axis("_date").reset_index()
        try:
            results["forecast"] = {"metric": metric, **forecast_daily_trend(series, horizon)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    if selected["scenario"]:
        if not isinstance(events, list) or not events or not 7 <= scenario_horizon <= 30:
            raise HTTPException(status_code=400, detail="A completed scenario with valid events is required.")
        mappings = json.loads(amount_mappings or "[]")
        if not mappings:
            mappings = [{"column": "Uncategorized", "kind": "signed"}]
        category_kind = {str(item["column"]): item["kind"] for item in mappings}
        signed_categories = {name for name, kind in category_kind.items() if kind == "signed"}
        scenario_data = data.copy()
        for name in signed_categories:
            income_name, expense_name = f"{name} (income)", f"{name} (expense)"
            scenario_data.loc[(scenario_data["category"] == name) & (scenario_data["_amount"] > 0), "category"] = income_name
            scenario_data.loc[(scenario_data["category"] == name) & (scenario_data["_amount"] < 0), "category"] = expense_name
            category_kind[income_name] = "income"
            category_kind[expense_name] = "expense"
        for event in events:
            if not isinstance(event, dict) or event.get("factor") not in {"income_pct", "expense_pct", "one_time_income", "one_time_expense"}:
                raise HTTPException(status_code=400, detail="Scenario event factor is invalid.")
            category = str(event.get("category", ""))
            expected = "income" if event["factor"] in {"income_pct", "one_time_income"} else "expense"
            if category_kind.get(category) == "signed":
                category = f"{category} ({expected})"
                event["category"] = category
            if category_kind.get(category) != expected:
                raise HTTPException(status_code=400, detail="Scenario event category does not match its financial factor.")
        calendar = pd.date_range(data["_date"].min().floor("D"), data["_date"].max().floor("D"), freq="D")
        if len(calendar) < 35:
            raise HTTPException(status_code=400, detail="Scenario analysis requires at least 35 calendar days.")
        category_results = {}
        dates = None
        for category, group in scenario_data.groupby("category"):
            kind = category_kind.get(str(category), "signed")
            daily_raw = group.assign(day=group["_date"].dt.floor("D")).groupby("day")["_amount"].sum().reindex(calendar, fill_value=0.0)
            effective_kind = kind if kind != "signed" else ("income" if daily_raw.sum() >= 0 else "expense")
            values = daily_raw if effective_kind == "income" else -daily_raw
            series = values.clip(lower=0).rename("amount").rename_axis("_date").reset_index()
            try:
                future = forecast_daily_trend(series, scenario_horizon)["future"]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Category {category}: {exc}")
            baseline = np.maximum(future["predicted_amount"].to_numpy(dtype=float), 0.0)
            if dates is None:
                dates = pd.DatetimeIndex(pd.to_datetime(future["date"])).normalize()
            category_results[str(category)] = {"kind": effective_kind, "baseline": baseline, "scenario": baseline.copy()}
        for event in events:
            category = event["category"]
            if category not in category_results:
                raise HTTPException(status_code=400, detail=f"Scenario category not found: {category}.")
            try:
                start_day = pd.Timestamp(event["start_date"])
                end_day = pd.Timestamp(event.get("end_date") or event["start_date"])
                value = float(event["value"])
            except (KeyError, TypeError, ValueError):
                raise HTTPException(status_code=400, detail="Scenario event data is invalid.")
            mask = (dates >= start_day) & (dates <= end_day)
            if not mask.any():
                raise HTTPException(status_code=400, detail="A scenario event is outside the forecast period.")
            target = category_results[category]["scenario"]
            if event["factor"].endswith("_pct"):
                target[mask] *= 1 + value / 100
            else:
                target[mask] += value
        base_income = sum(item["baseline"].sum() for item in category_results.values() if item["kind"] == "income")
        base_expenses = sum(item["baseline"].sum() for item in category_results.values() if item["kind"] == "expense")
        scenario_income = sum(item["scenario"].sum() for item in category_results.values() if item["kind"] == "income")
        scenario_expenses = sum(item["scenario"].sum() for item in category_results.values() if item["kind"] == "expense")
        baseline_daily = np.zeros(len(dates))
        scenario_daily = np.zeros(len(dates))
        for item in category_results.values():
            sign = 1 if item["kind"] == "income" else -1
            baseline_daily += sign * item["baseline"]
            scenario_daily += sign * item["scenario"]
        results["scenario"] = {
            "dates": dates, "baseline": baseline_daily, "scenario": scenario_daily,
            "base_income": float(base_income), "base_expenses": float(base_expenses),
            "income": float(scenario_income), "expenses": float(scenario_expenses),
            "base_net": float(base_income - base_expenses), "net": float(scenario_income - scenario_expenses),
            "events": events,
            "category_totals": [{"category": category, "kind": item["kind"], "baseline": float(item["baseline"].sum()), "scenario": float(item["scenario"].sum()), "impact": float(item["scenario"].sum() - item["baseline"].sum())} for category, item in category_results.items()],
        }


    if selected["correlation"]:
        mappings = json.loads(amount_mappings or "[]")
        if not isinstance(mappings, list) or len(mappings) < 2 or len(mappings) > 20:
            raise HTTPException(status_code=400, detail="Correlation report requires between 2 and 20 mapped monetary columns.")
        selected_columns = []
        calendar = pd.date_range(data["_date"].min().floor("D"), data["_date"].max().floor("D"), freq="D")
        daily = pd.DataFrame(index=calendar)
        for mapping in mappings:
            if not isinstance(mapping, dict) or mapping.get("column") not in data["category"].unique() or mapping.get("kind") not in {"signed", "income", "expense"}:
                raise HTTPException(status_code=400, detail="Correlation report contains an invalid monetary column mapping.")
            column = str(mapping["column"])
            subset = data[data["category"] == column]
            if mapping["kind"] == "income":
                subset = subset[subset["_amount"] > 0]
                values = subset.groupby(subset["_date"].dt.floor("D"))["_amount"].sum()
            elif mapping["kind"] == "expense":
                subset = subset[subset["_amount"] < 0]
                values = -subset.groupby(subset["_date"].dt.floor("D"))["_amount"].sum()
            else:
                values = subset.groupby(subset["_date"].dt.floor("D"))["_amount"].sum()
            daily[column] = values.reindex(calendar, fill_value=0.0)
            selected_columns.append(column)
        aggregated = daily[selected_columns].fillna(0.0)
        if len(aggregated) < 3:
            raise HTTPException(status_code=400, detail="Correlation report requires at least three distinct dates.")
        pearson = aggregated.corr(method="pearson")
        spearman = aggregated.corr(method="spearman")
        pairs = []
        for index, first in enumerate(selected_columns):
            for second in selected_columns[index + 1:]:
                p_value = pearson.loc[first, second]
                s_value = spearman.loc[first, second]
                pairs.append({
                    "first": first, "second": second,
                    "pearson": None if pd.isna(p_value) else float(p_value),
                    "spearman": None if pd.isna(s_value) else float(s_value),
                })
        pairs.sort(key=lambda pair: abs(pair["pearson"]) if pair["pearson"] is not None else -1, reverse=True)
        results["correlation"] = {
            "columns": selected_columns, "observations": int(len(aggregated)),
            "start": aggregated.index.min(), "end": aggregated.index.max(),
            "pearson": pearson, "spearman": spearman, "pairs": pairs[:5],
        }

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=17*mm, leftMargin=17*mm, topMargin=17*mm, bottomMargin=17*mm, title="LabLens Financial Review")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="LabTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=23, leading=27, textColor=colors.HexColor("#17243a"), alignment=TA_LEFT, spaceAfter=5))
    styles.add(ParagraphStyle(name="Subtle", parent=styles["Normal"], fontSize=8.5, leading=12, textColor=colors.HexColor("#718096")))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], fontSize=13, leading=16, textColor=colors.HexColor("#203454"), spaceBefore=12, spaceAfter=7))
    styles.add(ParagraphStyle(name="BodySmall", parent=styles["BodyText"], fontSize=8.5, leading=12, textColor=colors.HexColor("#46556b")))
    story = [
        Paragraph("LabLens", styles["LabTitle"]),
        Paragraph("FINANCIAL REVIEW REPORT", styles["Subtle"]),
        Spacer(1, 5*mm),
        Paragraph(f"Dataset: {file.filename or 'Uploaded transactions'}", styles["BodySmall"]),
        Paragraph(f"Generated: {datetime.now(timezone.utc).strftime('%d %b %Y, %H:%M UTC')}", styles["BodySmall"]),
        Spacer(1, 5*mm),
    ]
    def chart_image(fig, max_width=170*mm, max_height=76*mm):
        # Preserve each chart's aspect ratio so multi-panel figures are not
        # compressed into a short strip in the PDF.
        fig_width, fig_height = fig.get_size_inches()
        aspect = fig_height / max(fig_width, 0.1)
        width = min(max_width, max_height / max(aspect, 0.01))
        height = width * aspect
        img_buffer = BytesIO()
        fig.savefig(img_buffer, format="png", dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        img_buffer.seek(0)
        return Image(img_buffer, width=width, height=height)
    def money_fmt(value):
        return "$" + f"{value:,.2f}"
    def dollar_axis(axis):
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "$" + format(value, ",.0f")))
    if "overview" in results:
        item = results["overview"]
        story.append(Paragraph("Financial overview", styles["Section"]))
        table = Table([
            ["Valid transactions", f"{item['transactions']:,}", "Total income", money_fmt(item["income"])],
            ["Total expenses", money_fmt(item["expenses"]), "Net cash flow", money_fmt(item["net"])],
            ["Period", f"{item['start']:%d %b %Y} – {item['end']:%d %b %Y}", "", ""],
        ], colWidths=[34*mm, 48*mm, 32*mm, 56*mm])
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,-1),colors.HexColor("#f5f7fb")),("TEXTCOLOR",(0,0),(-1,-1),colors.HexColor("#34445d")),("FONTNAME",(0,0),(-1,-1),"Helvetica"),("FONTSIZE",(0,0),(-1,-1),8),("GRID",(0,0),(-1,-1),.35,colors.HexColor("#e1e7ef")),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),("TOPPADDING",(0,0),(-1,-1),8),("BOTTOMPADDING",(0,0),(-1,-1),8)]))
        story.extend([table, Spacer(1, 4*mm)])
        fig, ax = plt.subplots(figsize=(9,3.5))
        daily_values = np.asarray(item["daily"].values, dtype=float)
        ax.fill_between(item["daily"].index, daily_values, 0, color="#315ee8", alpha=.16)
        ax.plot(item["daily"].index, daily_values, linewidth=2.0, color="#315ee8")
        ax.axhline(0, color="#9aa6b6", linewidth=.8)
        dollar_axis(ax)
        ax.set_title("Daily net cash flow", loc="left", fontsize=11, color="#203454")
        ax.grid(axis="y", color="#e8edf3", linewidth=.7); ax.tick_params(axis="x", labelrotation=25, labelsize=7); ax.tick_params(axis="y", labelsize=7)
        for spine in ax.spines.values(): spine.set_visible(False)
        story.append(chart_image(fig))
    if "anomalies" in results:
        item = results["anomalies"]
        story.append(Paragraph("Anomaly investigation", styles["Section"]))
        story.append(Paragraph(f"{item['count']} of {item['total']} transactions were flagged for human review ({item['count']/item['total']*100:.1f}%). Flags are review leads, not proof of fraud.", styles["BodySmall"]))
        if item["summary"]:
            rows = [["Category", "Transactions", "Flagged", "Flagged share"]]
            for summary in item["summary"]:
                share = summary["flagged"] / summary["total"] * 100 if summary["total"] else 0
                rows.append([str(summary["category"])[:28], f'{summary["total"]:,}', f'{summary["flagged"]:,}', f"{share:.1f}%"])
            table = Table(rows, colWidths=[55*mm, 35*mm, 30*mm, 35*mm], repeatRows=1)
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#eaf0fa")),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),7.5),("GRID",(0,0),(-1,-1),.35,colors.HexColor("#e1e7ef")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f8fafd")]),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
            story.append(table)
        if len(item["rows"]):
            fig, ax = plt.subplots(figsize=(9,3.3))
            ax.scatter(item["rows"]["_date"], item["rows"]["_amount"], s=20, color="#d97757", alpha=.8)
            ax.set_title("Highest-priority flagged transactions", loc="left", fontsize=11, color="#203454")
            dollar_axis(ax)
            ax.grid(axis="y", color="#e8edf3", linewidth=.7); ax.tick_params(axis="x", labelrotation=25, labelsize=7); ax.tick_params(axis="y", labelsize=7)
            for spine in ax.spines.values(): spine.set_visible(False)
            story.append(chart_image(fig))
            rows = [["Date", "Category", "Amount", "Review score"]]
            for _, row in item["rows"].head(8).iterrows():
                rows.append([row["_date"].strftime("%Y-%m-%d"), str(row["category"])[:20], money_fmt(row["_amount"]), f"{row['score']:.3f}"])
            table = Table(rows, colWidths=[36*mm, 42*mm, 48*mm, 35*mm], repeatRows=1)
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#eaf0fa")),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),7.5),("GRID",(0,0),(-1,-1),.35,colors.HexColor("#e1e7ef")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f8fafd")]),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
            story.extend([table, Paragraph("Only a sample of flagged transactions is shown.", styles["Subtle"])])
        # A single horizontal chart is more legible in a document than
        # stacking one histogram panel for every category.
        flagged_by_category = [entry for entry in item["summary"] if entry["flagged"] > 0]
        if flagged_by_category:
            flagged_by_category.sort(key=lambda entry: entry["flagged"])
            fig, ax = plt.subplots(figsize=(9, max(2.4, 0.42 * len(flagged_by_category) + 1.0)))
            labels = [str(entry["category"])[:30] for entry in flagged_by_category]
            counts = [entry["flagged"] for entry in flagged_by_category]
            bars = ax.barh(labels, counts, color="#5478df", height=.58)
            ax.bar_label(bars, padding=3, fontsize=7, color="#46556b")
            ax.set_title("Flagged transactions by category", loc="left", fontsize=11, color="#203454")
            ax.set_xlabel("Transactions flagged for review", fontsize=8, color="#718096")
            ax.grid(axis="x", color="#e8edf3", linewidth=.7)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=8, length=0)
            for spine in ax.spines.values(): spine.set_visible(False)
            fig.tight_layout()
            story.append(chart_image(fig, max_height=90*mm))
    if "forecast" in results:
        item = results["forecast"]
        story.append(Paragraph("Financial trend forecast", styles["Section"]))
        future = item["future"]
        fig, ax = plt.subplots(figsize=(9,3.5))
        palette = ["#315ee8", "#16a37c", "#d68a32", "#8a69d6", "#d45d79", "#4e9bb8", "#7b8798", "#b19a42"]
        mappings = json.loads(amount_mappings or "[]")
        if mappings:
            plotted = 0
            for mapping in mappings:
                column = str(mapping.get("column", ""))
                kind = mapping.get("kind")
                subset = data[data["category"] == column]
                if subset.empty:
                    continue
                calendar = pd.date_range(data["_date"].min().floor("D"), data["_date"].max().floor("D"), freq="D")
                if kind == "income":
                    subset = subset[subset["_amount"] > 0]
                    values = subset.groupby(subset["_date"].dt.floor("D"))["_amount"].sum()
                elif kind == "expense":
                    subset = subset[subset["_amount"] < 0]
                    values = -subset.groupby(subset["_date"].dt.floor("D"))["_amount"].sum()
                else:
                    values = subset.groupby(subset["_date"].dt.floor("D"))["_amount"].sum()
                series = values.reindex(calendar, fill_value=0.0).rename("amount").rename_axis("_date").reset_index()
                try:
                    category_future = forecast_daily_trend(series, horizon)["future"]
                except ValueError:
                    continue
                ax.plot(category_future["date"], category_future["predicted_amount"], linewidth=1.8, color=palette[plotted % len(palette)], label=column)
                plotted += 1
            if plotted:
                ax.legend(frameon=False, fontsize=7, ncol=2)
            else:
                ax.plot(future["date"], future["predicted_amount"], linewidth=1.8, color="#315ee8", label=item["metric"])
        else:
            ax.plot(future["date"], future["predicted_amount"], linewidth=1.8, color="#315ee8", label=item["metric"])
        ax.set_title(f"{item['metric']} · {len(future)}-day forecast", loc="left", fontsize=11, color="#203454")
        dollar_axis(ax)
        ax.grid(axis="y", color="#e8edf3", linewidth=.7); ax.tick_params(axis="x", labelrotation=25, labelsize=7); ax.tick_params(axis="y", labelsize=7)
        for spine in ax.spines.values(): spine.set_visible(False)
        story.append(chart_image(fig))
        metrics = item["metrics"]
        story.append(Paragraph(f"Holdout MAE: trend {money_fmt(metrics['trend_mae'])}; last-day baseline {money_fmt(metrics['naive_mae'])}; weekly baseline {money_fmt(metrics['seasonal_mae'])}.", styles["BodySmall"]))
    if "correlation" in results:
        item = results["correlation"]
        story.append(Paragraph("Financial column correlation", styles["Section"]))
        story.append(Paragraph(
            f"Daily observations: {item['observations']:,} &nbsp;&nbsp; Period: {item['start']:%d %b %Y} – {item['end']:%d %b %Y}",
            styles["BodySmall"],
        ))
        story.append(Paragraph(
            "Pearson measures linear co-movement; Spearman compares rank patterns. Correlation describes historical association and does not establish causation.",
            styles["BodySmall"],
        ))
        def correlation_table(title, matrix):
            rows = [["Column"] + [str(column)[:16] for column in item["columns"]]]
            for column in item["columns"]:
                rows.append([str(column)[:22]] + [
                    "—" if pd.isna(matrix.loc[column, other]) else f"{matrix.loc[column, other]:.2f}"
                    for other in item["columns"]
                ])
            widths = [42*mm] + [128*mm / max(len(item["columns"]), 1)] * len(item["columns"])
            table = Table(rows, colWidths=widths, repeatRows=1)
            table.setStyle(TableStyle([
                ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#eaf0fa")),
                ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
                ("FONTSIZE",(0,0),(-1,-1),7),
                ("GRID",(0,0),(-1,-1),.35,colors.HexColor("#e1e7ef")),
                ("ALIGN",(1,1),(-1,-1),"CENTER"),
                ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f8fafd")]),
                ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
            ]))
            return [Paragraph(title, styles["BodySmall"]), table, Spacer(1, 3*mm)]
        story.extend(correlation_table("Pearson correlation", item["pearson"]))
        story.extend(correlation_table("Spearman rank correlation", item["spearman"]))
        pair_rows = [["Category pair", "Pearson", "Spearman", "Strength"]]
        for pair in item["pairs"]:
            value = pair["pearson"]
            strength = "Unavailable" if value is None else ("Strong" if abs(value) >= .7 else ("Moderate" if abs(value) >= .4 else "Weak"))
            pair_rows.append([
                f"{pair['first']} ↔ {pair['second']}"[:48],
                "—" if value is None else f"{value:.2f}",
                "—" if pair["spearman"] is None else f"{pair['spearman']:.2f}",
                strength,
            ])
        pair_table = Table(pair_rows, colWidths=[82*mm, 25*mm, 25*mm, 38*mm], repeatRows=1)
        pair_table.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#eaf0fa")),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
            ("FONTSIZE",(0,0),(-1,-1),7),
            ("GRID",(0,0),(-1,-1),.35,colors.HexColor("#e1e7ef")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f8fafd")]),
            ("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5),
        ]))
        story.extend([Paragraph("Strongest relationships", styles["BodySmall"]), pair_table])

    if "scenario" in results:
        item = results["scenario"]
        story.append(Paragraph("What-if scenario", styles["Section"]))
        story.append(Paragraph(f"Baseline net cash flow: {money_fmt(item['base_net'])} &nbsp;&nbsp; Scenario net cash flow: {money_fmt(item['net'])} &nbsp;&nbsp; Net impact: {money_fmt(item['net']-item['base_net'])}", styles["BodySmall"]))
        fig, ax = plt.subplots(figsize=(9,3.5))
        labels = [d.strftime("%d %b") for d in item["dates"]]
        ax.step(labels, item["baseline"], where="post", label="Baseline", linewidth=1.7, color="#94a3b8")
        ax.step(labels, item["scenario"], where="post", label="Scenario", linewidth=2, color="#315ee8")
        ax.set_title("Baseline vs scenario net cash flow", loc="left", fontsize=11, color="#203454")
        dollar_axis(ax)
        ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", color="#e8edf3", linewidth=.7); ax.tick_params(axis="x", labelrotation=25, labelsize=7); ax.tick_params(axis="y", labelsize=7)
        for spine in ax.spines.values(): spine.set_visible(False)
        story.append(chart_image(fig))
        if item.get("category_totals"):
            category_rows = [["Category", "Type", "Baseline", "Scenario", "Impact"]]
            for category in item["category_totals"]:
                category_rows.append([str(category["category"])[:22], category["kind"], money_fmt(category["baseline"]), money_fmt(category["scenario"]), money_fmt(category["impact"])])
            category_table = Table(category_rows, colWidths=[43*mm, 25*mm, 36*mm, 36*mm, 30*mm], repeatRows=1)
            category_table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#eaf0fa")),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),7),("GRID",(0,0),(-1,-1),.35,colors.HexColor("#e1e7ef")),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
            story.extend([Paragraph("Category-level impact", styles["BodySmall"]), category_table, Spacer(1, 2*mm)])
        event_rows = [["Event", "Category", "Factor", "Dates", "Value"]]
        for event in item["events"]:
            event_rows.append([str(event.get("label") or event["factor"])[:20], str(event.get("category", ""))[:18], event["factor"].replace("_"," "), f"{event['start_date']} – {event.get('end_date') or event['start_date']}", str(event["value"])])
        table = Table(event_rows, colWidths=[32*mm, 34*mm, 34*mm, 48*mm, 20*mm], repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#eaf0fa")),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTSIZE",(0,0),(-1,-1),7),("GRID",(0,0),(-1,-1),.35,colors.HexColor("#e1e7ef")),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
        story.extend([table, Paragraph("Scenario values are user-defined assumptions, not causal predictions.", styles["Subtle"])])
    story.extend([Spacer(1, 5*mm), Paragraph("Prepared by LabLens · Analytical decision support · Estimates and anomaly flags require human review.", styles["Subtle"])])
    doc.build(story)
    buffer.seek(0)
    from fastapi.responses import StreamingResponse
    safe_name = (file.filename or "transactions").rsplit(".", 1)[0].replace("/", "_").replace("\\", "_")
    return StreamingResponse(buffer, media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="lablens_{safe_name}_report.pdf"'})


@app.post("/api/forecast")
async def forecast(
    file: UploadFile = File(...),
    date_col: str = Form(...),
    amount_col: str = Form(...),
    amount_mappings: str = Form(""),
    metric: str = Form("Net cash flow"),
    horizon: int = Form(14),
):
    if metric not in {"Net cash flow", "Income", "Expenses"}:
        raise HTTPException(status_code=400, detail="Unsupported forecast metric.")
    if not 7 <= horizon <= 30:
        raise HTTPException(status_code=400, detail="Horizon must be between 7 and 30 days.")
    data = prepare(read_csv(await file.read()), date_col, amount_col, amount_mappings)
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
    # Forecast each selected monetary column independently, in addition to
    # the aggregate metric above. This preserves the category-level story.
    import json
    mappings = json.loads(amount_mappings) if amount_mappings else []
    column_forecasts = []
    # The uploaded stream was consumed above, so reconstruct the raw frame from
    # the already prepared category rows (one category per mapped source column).
    if mappings:
        for item in mappings:
            column_name = str(item["column"])
            category_rows = data[data["category"] == column_name]
            column_values = category_rows.groupby(category_rows["_date"].dt.floor("D"))["_amount"].sum()
            if item["kind"] == "expense":
                column_values = -column_values
            column_values = column_values.reindex(calendar, fill_value=0.0)
            category_series = column_values.rename("amount").rename_axis("_date").reset_index()
            try:
                category_result = forecast_daily_trend(category_series, horizon)
                column_forecasts.append({
                    "column": column_name,
                    "kind": item["kind"],
                    "future": [{"date": row.date.strftime("%Y-%m-%d"), "predicted_amount": float(row.predicted_amount)} for row in category_result["future"].itertuples()],
                    "metrics": category_result["metrics"],
                })
            except ValueError as exc:
                column_forecasts.append({"column": column_name, "kind": item["kind"], "error": str(exc), "future": [], "metrics": None})
    return {
        "metric": metric,
        "future": [{"date": row.date.strftime("%Y-%m-%d"), "predicted_amount": float(row.predicted_amount)} for row in result["future"].itertuples()],
        "metrics": result["metrics"],
        "column_forecasts": column_forecasts,
        "holdout": [
            {"date": pd.Timestamp(d).strftime("%Y-%m-%d"), "actual": float(a), "trend": float(p), "last_day": float(n), "weekly": float(s)}
            for d, a, p, n, s in zip(result["holdout_dates"], result["actual"], result["predicted"], result["naive"], result["seasonal"])
        ],
    }
