import streamlit as st

from components.theme import apply_theme

st.set_page_config(page_title="LabLens | Financial Intelligence", page_icon="◈", layout="wide")
apply_theme()


def make_demo_data():
    # Heavy data libraries are loaded only when the user starts the demo.
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(17)
    dates = pd.date_range("2026-01-01", periods=150, freq="D")
    rows = []
    counter = 1
    for day in dates:
        count = int(rng.integers(5, 15))
        for _ in range(count):
            kind = rng.choice(["Income", "Expense"], p=[0.28, 0.72])
            if kind == "Income":
                amount = float(rng.lognormal(12.0, 0.48))
            else:
                amount = -float(rng.lognormal(11.1, 0.55))
            amount *= 1.0 + 0.10 * np.sin(day.dayofyear / 20)
            stamp = day + pd.Timedelta(minutes=int(rng.integers(7 * 60, 22 * 60)))
            rows.append({
                "transaction_id": f"TX-{counter:05d}",
                "date": stamp,
                "amount": round(amount, 2),
                "type": kind,
                "category": rng.choice(["Sales", "Supplies", "Operations", "Payroll", "Services"]),
                "description": "Demo transaction",
            })
            counter += 1
    # A few deliberately unusual records for demonstration, not real fraud labels.
    for amount, offset in [(12500000, 44), (-9800000, 91), (18500000, 127)]:
        rows.append({
            "transaction_id": f"TX-{counter:05d}",
            "date": dates[offset] + pd.Timedelta(hours=2),
            "amount": amount,
            "type": "Unusual demo entry",
            "category": "Other",
            "description": "Synthetic outlier for demonstration",
        })
        counter += 1
    return pd.DataFrame(rows)


def money(value):
    return f"Rp{value:,.0f}"


def landing():
    st.markdown('<div class="ll-landing">', unsafe_allow_html=True)
    left, right = st.columns([1.08, 0.92], gap="large", vertical_alignment="center")
    with left:
        st.markdown('<div class="ll-eyebrow">FINANCIAL INTELLIGENCE WORKSPACE</div>', unsafe_allow_html=True)
        st.markdown('<div class="ll-hero">See the story<br>behind every<br><span>transaction.</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="ll-hero-copy">LabLens helps small businesses and finance teams review transaction activity, spot unusual patterns, and understand where their cash flow may be heading.</div>', unsafe_allow_html=True)
        if st.button("Start demo  →", type="primary", use_container_width=False):
            # Open the workspace without generating or loading a dataset.
            st.session_state["page"] = "workspace"
            st.rerun()
        st.caption("Interactive demo · Synthetic transaction data · No bank connection required")
    with right:
        st.markdown("""
        <div class="ll-preview">
          <div class="ll-preview-top"><span class="ll-dot"></span><span>LABLENS / FINANCIAL OVERVIEW</span><span class="ll-live">DEMO</span></div>
          <div class="ll-preview-title">Your finances, in focus.</div>
          <div class="ll-preview-metrics"><div><small>Cash flow</small><b>+12.8%</b><em>vs. previous period</em></div><div><small>Transactions reviewed</small><b>1,284</b><em>across 30 days</em></div></div>
          <div class="ll-preview-chart"><div class="ll-chart-bars"><i style="height:38%"></i><i style="height:52%"></i><i style="height:44%"></i><i style="height:65%"></i><i style="height:56%"></i><i style="height:76%"></i><i style="height:68%"></i><i style="height:91%"></i><i style="height:82%"></i><i style="height:100%"></i></div><div class="ll-chart-labels"><span>W1</span><span>W2</span><span>W3</span><span>W4</span></div></div>
          <div class="ll-preview-alert"><span>◉</span><div><b>Unusual activity detected</b><small>Review transactions that differ from normal patterns.</small></div><strong>Review</strong></div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown('<div class="ll-section-head"><div class="ll-eyebrow">BUILT FOR CLARITY</div><h2>From transaction records to clearer decisions.</h2><p>One focused workspace to understand financial activity without digging through spreadsheets.</p></div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        st.markdown('<div class="ll-feature"><div class="ll-feature-icon">↗</div><h3>Monitor activity</h3><p>See income, expenses, net cash flow, and transaction patterns in one place.</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="ll-feature"><div class="ll-feature-icon">◎</div><h3>Investigate anomalies</h3><p>Surface unusual transactions and review the evidence behind each flag.</p></div>', unsafe_allow_html=True)
    with c:
        st.markdown('<div class="ll-feature"><div class="ll-feature-icon">⌁</div><h3>Explore financial trends</h3><p>Estimate short-term cash-flow direction and compare forecasts with simple baselines.</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="ll-method"><div><div class="ll-eyebrow">HOW IT WORKS</div><h2>Upload. Understand. Act.</h2></div><div class="ll-steps"><span><b>01</b> Upload a transaction CSV</span><span><b>02</b> Review patterns and unusual activity</span><span><b>03</b> Explore trends and export findings</span></div></div>', unsafe_allow_html=True)
    st.caption("LabLens is an analytical decision-support tool. An anomaly is not proof of fraud, and forecasts are estimates rather than financial advice.")


if "page" not in st.session_state:
    st.session_state["page"] = "landing"

if st.session_state["page"] == "landing":
    landing()
    st.stop()

# Defer analytics libraries until the user enters the workspace. This keeps
# the public landing page lightweight and avoids loading ML dependencies on first view.
import hashlib
import numpy as np
import pandas as pd
import plotly.express as px
from core.finance import forecast_daily_trend, prepare_transactions, transaction_features

with st.sidebar:
    st.markdown("## ◈ LabLens")
    st.caption("Financial intelligence")
    if st.button("← Back to landing", use_container_width=True):
        st.session_state["page"] = "landing"
        st.rerun()
    st.divider()
    uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
    st.caption("Expected fields: transaction date and signed transaction amount.")
    if uploaded is not None:
        try:
            st.session_state["finance_raw"] = pd.read_csv(uploaded)
            st.session_state["finance_source"] = uploaded.name
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")
    if st.button("Demo CSV dataset", use_container_width=True):
        with st.spinner("Preparing synthetic transaction data..."):
            st.session_state["finance_raw"] = make_demo_data()
            st.session_state["finance_source"] = "LabLens synthetic demo"
            st.session_state.pop("finance_signature", None)
            st.session_state.pop("finance_anomalies", None)
            st.session_state.pop("finance_forecast", None)
        st.rerun()
    st.divider()
    st.caption("Your data is not replaced unless you upload a CSV or choose Demo CSV dataset.")

raw = st.session_state.get("finance_raw")
if raw is None:
    st.title("Financial workspace")
    st.info("Upload a transaction CSV, or return to the landing page and select Start demo.")
    st.stop()

st.markdown('<div class="ll-eyebrow">FINANCIAL WORKSPACE</div>', unsafe_allow_html=True)
st.title("Transaction intelligence")
st.markdown('<div class="ll-subtitle">A clearer view of activity, irregularities, and cash-flow trends.</div>', unsafe_allow_html=True)

date_candidates = []
for col in raw.columns:
    parsed = pd.to_datetime(raw[col], errors="coerce")
    if parsed.notna().mean() >= 0.7 and parsed.nunique() >= 3:
        date_candidates.append(col)
numeric_candidates = raw.select_dtypes(include=np.number).columns.tolist()
if not date_candidates or not numeric_candidates:
    st.error("The CSV needs a date/time column and a numeric transaction amount column.")
    st.write("Available columns:", list(raw.columns))
    st.stop()

with st.expander("Dataset mapping", expanded=False):
    c1, c2 = st.columns(2)
    date_col = c1.selectbox("Transaction date", date_candidates, index=0)
    amount_default = next((i for i, col in enumerate(numeric_candidates) if any(k in str(col).lower() for k in ["amount", "value", "total", "nominal", "transaction"])), 0)
    amount_col = c2.selectbox("Signed transaction amount", numeric_candidates, index=amount_default, help="Use positive values for income and negative values for expenses.")
    st.caption("If your CSV stores income and expenses in separate columns, combine them into one signed amount column first.")

data = prepare_transactions(raw, date_col, amount_col)
if len(data) < 10:
    st.error("At least 10 valid dated transactions are needed.")
    st.stop()

signature = hashlib.sha256(pd.util.hash_pandas_object(data[["_date", "_amount"]], index=True).values.tobytes()).hexdigest()
if st.session_state.get("finance_signature") != signature:
    for key in ["finance_anomalies", "finance_forecast"]:
        st.session_state.pop(key, None)
    st.session_state["finance_signature"] = signature

positive = data.loc[data["_amount"] > 0, "_amount"].sum()
negative = abs(data.loc[data["_amount"] < 0, "_amount"].sum())
net = positive - negative
daily_net = data.set_index("_date")["_amount"].resample("D").sum()

overview, anomaly_tab, trend_tab, transactions_tab, report_tab = st.tabs(
    ["Overview", "Anomaly investigation", "Financial trends", "Transactions", "Reports"]
)

with overview:
    st.markdown("### Financial snapshot")
    st.caption(f"{st.session_state.get('finance_source', 'Uploaded dataset')} · {len(data):,} valid transactions · {data['_date'].min():%d %b %Y} – {data['_date'].max():%d %b %Y}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total income", money(positive))
    m2.metric("Total expenses", money(negative))
    m3.metric("Net cash flow", money(net), delta=f"{net / positive * 100:.1f}% of income" if positive else None)
    m4.metric("Transactions", f"{len(data):,}")
    st.markdown("#### Cash-flow activity")
    cash = daily_net.rename("Net cash flow").reset_index()
    st.plotly_chart(px.area(cash, x="_date", y="Net cash flow", title="Daily net cash flow", color_discrete_sequence=["#2563eb"]).update_layout(xaxis_title="", yaxis_title="Amount (currency units)", showlegend=False), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Income vs. expenses")
        flow = pd.DataFrame({"Type": ["Income", "Expenses"], "Amount": [positive, negative]})
        st.plotly_chart(px.bar(flow, x="Type", y="Amount", color="Type", color_discrete_map={"Income": "#0f9f78", "Expenses": "#e59a35"}).update_layout(showlegend=False, xaxis_title="", yaxis_title="Amount"), use_container_width=True)
    with right:
        st.markdown("#### Transaction activity")
        activity = data.assign(day=data["_date"].dt.floor("D")).groupby("day").size().rename("Transactions").reset_index()
        st.plotly_chart(px.line(activity, x="day", y="Transactions", markers=True, color_discrete_sequence=["#64748b"]).update_layout(xaxis_title="", yaxis_title="Transactions", showlegend=False), use_container_width=True)
    st.caption("Amounts use the currency and sign convention present in your uploaded data. LabLens does not infer currency from the values.")

with anomaly_tab:
    st.markdown("### Find transactions worth reviewing")
    st.write("Isolation Forest looks for transactions that differ from the overall pattern. A flag is a review lead, not a fraud verdict.")
    contamination = st.slider("Expected share of unusual transactions", 0.005, 0.10, 0.02, 0.005, format="%.3f")
    if st.button("Analyze transactions", type="primary"):
        from sklearn.ensemble import IsolationForest

        features = transaction_features(data)
        model = IsolationForest(n_estimators=300, contamination=contamination, random_state=42)
        labels = model.fit_predict(features)
        scores = model.decision_function(features)
        flagged = data.copy()
        flagged["Review status"] = np.where(labels == -1, "Review", "Typical")
        flagged["Anomaly score"] = scores
        flagged["Absolute amount"] = flagged["_amount"].abs()
        st.session_state["finance_anomalies"] = flagged.sort_values("Anomaly score")
    flagged = st.session_state.get("finance_anomalies")
    if flagged is not None:
        review = flagged[flagged["Review status"] == "Review"]
        a, b, c = st.columns(3)
        a.metric("Flagged for review", f"{len(review):,}")
        b.metric("Share of transactions", f"{len(review) / len(flagged) * 100:.1f}%")
        c.metric("Most unusual score", f"{flagged['Anomaly score'].min():.3f}")
        left, right = st.columns([1, 1.5])
        with left:
            st.plotly_chart(px.histogram(flagged, x="Anomaly score", color="Review status", nbins=35, color_discrete_map={"Review": "#e59a35", "Typical": "#2563eb"}, title="Anomaly score distribution"), use_container_width=True)
        with right:
            st.markdown("#### Highest-priority review queue")
            st.dataframe(review.drop(columns=["_date", "_amount"], errors="ignore").head(25), use_container_width=True, hide_index=True)
        st.caption("The model uses amount magnitude, transaction hour, weekday, and day of month. Unusual does not necessarily mean unauthorized or fraudulent.")
    else:
        st.info("Run the analysis to generate a review queue.")

with trend_tab:
    st.markdown("### Financial trend prediction")
    st.write("Aggregate transactions by day, then estimate the near-term direction of income, expenses, or net cash flow.")
    metric = st.selectbox("Trend to forecast", ["Net cash flow", "Income", "Expenses"])
    horizon = st.slider("Forecast horizon (days)", 7, 30, 14)
    if st.button("Generate financial forecast", type="primary"):
        if metric == "Net cash flow":
            values = data.groupby(data["_date"].dt.floor("D"))["_amount"].sum()
        elif metric == "Income":
            values = data.loc[data["_amount"] > 0].groupby(data.loc[data["_amount"] > 0, "_date"].dt.floor("D"))["_amount"].sum()
        else:
            values = -data.loc[data["_amount"] < 0].groupby(data.loc[data["_amount"] < 0, "_date"].dt.floor("D"))["_amount"].sum()
        series = values.rename("amount").asfreq("D", fill_value=0).rename_axis("_date").reset_index()
        try:
            st.session_state["finance_forecast"] = forecast_daily_trend(series, horizon)
            st.session_state["finance_forecast_metric"] = metric
        except ValueError as exc:
            st.error(str(exc))
    forecast = st.session_state.get("finance_forecast")
    if forecast is not None and st.session_state.get("finance_forecast_metric") == metric:
        metrics = forecast["metrics"]
        best_baseline = min(metrics["naive_mae"], metrics["seasonal_mae"])
        a, b, c = st.columns(3)
        a.metric("Trend model MAE", money(metrics["trend_mae"]))
        b.metric("Last-day baseline MAE", money(metrics["naive_mae"]))
        c.metric("Weekly baseline MAE", money(metrics["seasonal_mae"]))
        if metrics["trend_mae"] < best_baseline:
            st.success(f"The trend model improved holdout MAE by {(best_baseline - metrics['trend_mae']) / best_baseline * 100:.1f}% against the better baseline.")
        else:
            st.warning("The trend model did not outperform the best simple baseline on the holdout period. Treat the future estimate as low-confidence.")
        history = forecast["history"].tail(90).rename(columns={"_date": "Date", "amount": "Amount"})
        history["Series"] = "Historical"
        future = forecast["future"].rename(columns={"date": "Date", "predicted_amount": "Amount"})
        future["Series"] = "Forecast"
        chart = pd.concat([history, future], ignore_index=True)
        st.plotly_chart(px.line(chart, x="Date", y="Amount", color="Series", markers=True, color_discrete_map={"Historical": "#0f172a", "Forecast": "#2563eb"}, title=f"{metric}: historical data and {horizon}-day estimate"), use_container_width=True)
        st.markdown("#### Holdout validation")
        eval_frame = pd.DataFrame({"Date": forecast["holdout_dates"], "Actual": forecast["actual"], "Trend model": forecast["predicted"], "Last-day baseline": forecast["naive"], "Weekly baseline": forecast["seasonal"]})
        st.plotly_chart(px.line(eval_frame.melt(id_vars="Date", var_name="Series", value_name="Amount"), x="Date", y="Amount", color="Series", title="Out-of-sample comparison"), use_container_width=True)
        st.dataframe(forecast["future"], use_container_width=True, hide_index=True)
        st.download_button("Download forecast CSV", forecast["future"].to_csv(index=False).encode(), "lablens_financial_forecast.csv", "text/csv")
        st.caption("This is a short-horizon statistical trend estimate using time and weekday effects. It does not account for known upcoming bills, one-off events, business plans, or external economic conditions. Holdout results are historical and do not guarantee future accuracy.")
    else:
        st.info("Generate a forecast to see the estimated trend and its comparison with simple baselines.")

with transactions_tab:
    st.markdown("### Transaction register")
    search = st.text_input("Filter rows", placeholder="Search any transaction field...")
    view = data.copy()
    if search:
        mask = view.astype(str).apply(lambda col: col.str.contains(search, case=False, na=False)).any(axis=1)
        view = view[mask]
    st.caption(f"Showing {len(view):,} of {len(data):,} transactions")
    st.dataframe(view.drop(columns=["_date", "_amount"], errors="ignore").assign(**{"Parsed date": view["_date"], "Signed amount": view["_amount"]}), use_container_width=True, hide_index=True)

with report_tab:
    st.markdown("### Financial review summary")
    anomaly_result = st.session_state.get("finance_anomalies")
    anomaly_count = int((anomaly_result["Review status"] == "Review").sum()) if anomaly_result is not None else 0
    report = f"""# LabLens financial review

- Source: {st.session_state.get('finance_source', 'Uploaded dataset')}
- Valid transactions: {len(data):,}
- Period: {data['_date'].min():%Y-%m-%d} to {data['_date'].max():%Y-%m-%d}
- Total income: {money(positive)}
- Total expenses: {money(negative)}
- Net cash flow: {money(net)}
- Transactions flagged for review: {anomaly_count}

## Interpretation
Anomaly flags identify unusual patterns for human review. They do not establish fraud, unauthorized activity, or wrongdoing. Financial trend estimates are exploratory and depend on the historical data supplied.
"""
    st.code(report, language="markdown")
    st.download_button("Download review report", report, "lablens_financial_review.md", "text/markdown")
    st.download_button("Download cleaned transactions", data.to_csv(index=False).encode(), "lablens_transactions.csv", "text/csv")

st.divider()
st.caption("LabLens · Financial monitoring and investigation support. Not a fraud verdict, accounting system, or financial advice.")
