from fastapi.testclient import TestClient
import pandas as pd

from backend.main import app

client = TestClient(app)


def csv_payload(days=60):
    rows = ["date,amount,category"]
    start = pd.Timestamp("2026-01-01")
    for i in range(days):
        rows.append(f"{(start + pd.Timedelta(days=i)).date()},{1000 + i * 5},Sales")
        rows.append(f"{(start + pd.Timedelta(days=i)).date()},-450,Operations")
    return "\n".join(rows).encode()


def upload(path, **fields):
    return client.post(path, files={"file": ("transactions.csv", csv_payload(), "text/csv")}, data=fields)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_inspect_detects_columns():
    body = upload("/api/inspect").json()
    assert body["date_col"] == "date"
    assert body["amount_col"] == "amount"


def test_overview_accepts_multipart_mapping():
    response = upload("/api/overview", date_col="date", amount_col="amount")
    assert response.status_code == 200
    body = response.json()
    assert body["valid_transactions"] == 120
    assert body["income"] > 0 and body["expenses"] > 0
    assert len(body["daily_cashflow"]) == 60


def test_anomalies_accepts_multipart_fields():
    response = upload("/api/anomalies", date_col="date", amount_col="amount", contamination="0.02")
    assert response.status_code == 200
    assert response.json()["total_count"] == 120


def test_forecast_accepts_multipart_fields():
    response = upload("/api/forecast", date_col="date", amount_col="amount", metric="Net cash flow", horizon="7")
    assert response.status_code == 200
    body = response.json()
    assert len(body["future"]) == 7
    assert "trend_mae" in body["metrics"]

def test_forecast_income_uses_full_transaction_date_range():
    rows = ["date,amount,category"]
    start = pd.Timestamp("2026-01-01")
    for i in range(50):
        day = (start + pd.Timedelta(days=i)).date()
        rows.append(f"{day},-450,Operations")
        if 10 <= i < 40:
            rows.append(f"{day},1000,Sales")
    response = client.post(
        "/api/forecast",
        files={"file": ("transactions.csv", "\n".join(rows).encode(), "text/csv")},
        data={"date_col": "date", "amount_col": "amount", "metric": "Income", "horizon": "7"},
    )
    assert response.status_code == 200
    assert len(response.json()["future"]) == 7


def test_forecast_rejects_short_history_with_clear_message():
    response = client.post(
        "/api/forecast",
        files={"file": ("transactions.csv", csv_payload(days=20), "text/csv")},
        data={"date_col": "date", "amount_col": "amount", "metric": "Net cash flow", "horizon": "7"},
    )
    assert response.status_code == 400
    assert "at least 35 calendar days" in response.json()["detail"]


def test_scenario_returns_baseline_and_adjusted_cashflow():
    events = [
        {"label": "Sales reduction", "factor": "income_pct", "category": "Uncategorized", "start_date": "2026-03-02", "end_date": "2026-03-08", "value": -10},
        {"label": "Operating cost increase", "factor": "expense_pct", "category": "Uncategorized", "start_date": "2026-03-02", "end_date": "2026-03-08", "value": 15},
    ]
    response = client.post(
        "/api/scenario",
        files={"file": ("transactions.csv", csv_payload(), "text/csv")},
        data={"date_col": "date", "amount_col": "amount", "horizon": "7", "scenario_events": __import__("json").dumps(events)},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["daily"]) == 7
    assert body["scenario"]["income"] < body["baseline"]["income"]
    assert body["scenario"]["expenses"] > body["baseline"]["expenses"]
    assert body["scenario"]["net_cash_flow"] < body["baseline"]["net_cash_flow"]


def test_scenario_rejects_percentage_outside_supported_range():
    events = [{"factor": "income_pct", "category": "Uncategorized", "start_date": "2026-03-02", "end_date": "2026-03-08", "value": 350}]
    response = client.post(
        "/api/scenario",
        files={"file": ("transactions.csv", csv_payload(), "text/csv")},
        data={"date_col": "date", "amount_col": "amount", "horizon": "7", "scenario_events": __import__("json").dumps(events)},
    )
    assert response.status_code == 400
    assert "between -100% and 300%" in response.json()["detail"]


def test_scenario_applies_multiple_dated_events_only_on_selected_days():
    events = [
        {"label": "Sales campaign", "factor": "income_pct", "category": "Uncategorized", "start_date": "2026-03-02", "end_date": "2026-03-03", "value": 50},
        {"label": "Equipment purchase", "factor": "one_time_expense", "category": "Uncategorized", "start_date": "2026-03-05", "end_date": "2026-03-05", "value": 2500},
    ]
    response = client.post(
        "/api/scenario",
        files={"file": ("transactions.csv", csv_payload(days=60), "text/csv")},
        data={"date_col": "date", "amount_col": "amount", "horizon": "7", "scenario_events": __import__("json").dumps(events)},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["events"]) == 2
    days = {row["date"]: row for row in body["daily"]}
    assert days["2026-03-02"]["scenario_income"] > days["2026-03-02"]["baseline_income"]
    assert days["2026-03-04"]["scenario_income"] == days["2026-03-04"]["baseline_income"]
    assert days["2026-03-05"]["scenario_expenses"] == days["2026-03-05"]["baseline_expenses"] + 2500


def test_scenario_rejects_event_outside_forecast_horizon():
    events = [{"factor": "income_pct", "category": "Uncategorized", "start_date": "2027-01-01", "end_date": "2027-01-01", "value": 20}]
    response = client.post(
        "/api/scenario",
        files={"file": ("transactions.csv", csv_payload(days=60), "text/csv")},
        data={"date_col": "date", "amount_col": "amount", "horizon": "7", "scenario_events": __import__("json").dumps(events)},
    )
    assert response.status_code == 400
    assert "outside the forecast period" in response.json()["detail"]


def test_report_generates_pdf_with_only_requested_sections():
    response = client.post(
        "/api/report",
        files={"file": ("transactions.csv", csv_payload(days=60), "text/csv")},
        data={
            "date_col": "date",
            "amount_col": "amount",
            "report_sections": __import__("json").dumps({"overview": True, "anomalies": False, "forecast": False, "scenario": False}),
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.content.startswith(b"%PDF")


def test_report_includes_correlation_section():
    rows = ["date,sales,rent,payroll"]
    start = pd.Timestamp("2026-01-01")
    for i in range(40):
        day = (start + pd.Timedelta(days=i)).date()
        rows.append(f"{day},{1000 + i * 20},{300 + i * 2},{900 - i * 8}")
    response = client.post(
        "/api/report",
        files={"file": ("correlation.csv", "\\n".join(rows).encode(), "text/csv")},
        data={
            "date_col": "date",
            "amount_col": "sales",
            "amount_mappings": __import__("json").dumps([
                {"column": "sales", "kind": "income"},
                {"column": "rent", "kind": "expense"},
                {"column": "payroll", "kind": "expense"},
            ]),
            "report_sections": __import__("json").dumps({
                "overview": False, "anomalies": False, "forecast": False,
                "scenario": False, "correlation": True,
            }),
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.content.startswith(b"%PDF")


def test_report_includes_category_aware_anomaly_and_scenario_sections():
    events = [
        {"label": "Sales reduction", "factor": "income_pct", "category": "Uncategorized", "start_date": "2026-03-02", "end_date": "2026-03-05", "value": -10},
        {"label": "Rent increase", "factor": "expense_pct", "category": "Uncategorized", "start_date": "2026-03-02", "end_date": "2026-03-05", "value": 15},
    ]
    response = client.post(
        "/api/report",
        files={"file": ("transactions.csv", csv_payload(days=60), "text/csv")},
        data={
            "date_col": "date",
            "amount_col": "amount",
            "report_sections": __import__("json").dumps({"overview": True, "anomalies": True, "forecast": True, "scenario": True}),
            "scenario_horizon": "7",
            "scenario_events": __import__("json").dumps(events),
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.content.startswith(b"%PDF")


def test_overview_accepts_multiple_categorized_money_columns():
    rows = ["date,sales,refunds,rent,payroll"]
    start = pd.Timestamp("2026-01-01")
    for i in range(40):
        day = (start + pd.Timedelta(days=i)).date()
        rows.append(f"{day},1200,50,300,400")
    response = client.post(
        "/api/overview",
        files={"file": ("transactions.csv", "\n".join(rows).encode(), "text/csv")},
        data={
            "date_col": "date",
            "amount_col": "sales",
            "amount_mappings": __import__("json").dumps([
                {"column": "sales", "kind": "income"},
                {"column": "refunds", "kind": "expense"},
                {"column": "rent", "kind": "expense"},
                {"column": "payroll", "kind": "expense"},
            ]),
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["income"] == 48000
    assert body["expenses"] == 30000
    assert body["net_cash_flow"] == 18000
    assert body["valid_transactions"] == 160

def test_correlation_returns_daily_pearson_and_spearman_matrix():
    rows = ["date,sales,rent,payroll"]
    start = pd.Timestamp("2026-01-01")
    for i in range(40):
        day = (start + pd.Timedelta(days=i)).date()
        sales = 1000 + i * 20
        rent = 300 + i * 2
        payroll = 900 - i * 8
        rows.append(f"{day},{sales},{rent},{payroll}")
    response = client.post(
        "/api/correlation",
        files={"file": ("transactions.csv", "\n".join(rows).encode(), "text/csv")},
        data={
            "date_col": "date",
            "amount_mappings": __import__("json").dumps([
                {"column": "sales", "kind": "income"},
                {"column": "rent", "kind": "expense"},
                {"column": "payroll", "kind": "expense"},
            ]),
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["observations"] == 40
    assert len(body["pearson"]) == 3
    assert body["pairs"][0]["pearson"] is not None
    assert body["pearson"][0]["values"][0] == 1.0


def test_correlation_requires_two_columns():
    response = client.post(
        "/api/correlation",
        files={"file": ("transactions.csv", csv_payload(), "text/csv")},
        data={"date_col": "date", "amount_mappings": __import__("json").dumps([{"column": "amount", "kind": "signed"}])},
    )
    assert response.status_code == 400
    assert "at least two" in response.json()["detail"]

def test_forecast_returns_independent_series_for_each_mapped_column():
    rows = ["date,sales_income,rent_expense,payroll_expense"]
    start = pd.Timestamp("2026-01-01")
    for i in range(60):
        day = (start + pd.Timedelta(days=i)).date()
        rows.append(f"{day},{1000 + i * 15},{300 + (i % 7) * 10},{500 + (i % 14) * 8}")
    response = client.post(
        "/api/forecast",
        files={"file": ("categories.csv", "\n".join(rows).encode(), "text/csv")},
        data={
            "date_col": "date",
            "amount_col": "sales_income",
            "amount_mappings": __import__("json").dumps([
                {"column": "sales_income", "kind": "income"},
                {"column": "rent_expense", "kind": "expense"},
                {"column": "payroll_expense", "kind": "expense"},
            ]),
            "metric": "Net cash flow",
            "horizon": "7",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert [item["column"] for item in body["column_forecasts"]] == [
        "sales_income", "rent_expense", "payroll_expense"
    ]
    assert all(len(item["future"]) == 7 for item in body["column_forecasts"])
    assert all(item["metrics"] is not None for item in body["column_forecasts"])

def test_report_forecast_serializes_category_series_for_pdf():
    rows = ["date,sales_income,rent_expense,payroll_expense"]
    start = pd.Timestamp("2026-01-01")
    for i in range(60):
        day = (start + pd.Timedelta(days=i)).date()
        rows.append(f"{day},{1000 + i * 15},{300 + (i % 7) * 10},{500 + (i % 14) * 8}")
    response = client.post(
        "/api/report",
        files={"file": ("categories.csv", "\n".join(rows).encode(), "text/csv")},
        data={
            "date_col": "date",
            "amount_col": "sales_income",
            "amount_mappings": __import__("json").dumps([
                {"column": "sales_income", "kind": "income"},
                {"column": "rent_expense", "kind": "expense"},
                {"column": "payroll_expense", "kind": "expense"},
            ]),
            "report_sections": __import__("json").dumps({
                "overview": False, "anomalies": False, "forecast": True, "scenario": False
            }),
            "metric": "Net cash flow",
            "horizon": "7",
        },
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.content.startswith(b"%PDF")
