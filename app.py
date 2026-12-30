import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from components.theme import apply_theme
from core.insights import generate_insights
from core.profiling import build_quality_table, dataset_summary, numeric_columns

st.set_page_config(page_title="LabLens · Research Workspace", page_icon="🔬", layout="wide")
apply_theme()

st.markdown('<div class="ll-eyebrow">EXPERIMENTAL DATA WORKSPACE</div>', unsafe_allow_html=True)
st.title("LabLens")
st.markdown('<div class="ll-subtitle">Understand your data. Discover what matters.</div>', unsafe_allow_html=True)
with st.sidebar:
    st.markdown("## 🔬 LabLens")
    st.caption("Research analytics workspace")
    st.divider()
    st.header("Your dataset")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    contamination = st.slider("Expected anomaly proportion", 0.01, 0.20, 0.05, 0.01)
    seed = st.number_input("Random seed", 0, 9999, 42)

if uploaded is None:
    st.info("Upload a CSV file or load one of the sample datasets.")
    sample_left, sample_right = st.columns(2)
    if sample_left.button("Load experiment sample", type="primary"):
        st.session_state["df"] = pd.read_csv("data/sample_experiment.csv")
        st.session_state["source"] = "sample_experiment.csv"
    elif sample_right.button("Load time-series sample"):
        st.session_state["df"] = pd.read_csv("data/sample_timeseries.csv")
        st.session_state["source"] = "sample_timeseries.csv"
    elif "df" not in st.session_state:
        st.markdown("### What you can do")
        st.markdown(
            "- **Profile:** inspect data types, missing values, and descriptive statistics.\n"
            "- **Visualize:** explore distributions and relationships.\n"
            "- **Detect:** flag unusual observations with Isolation Forest.\n"
            "- **Correlate:** inspect linear and rank-based relationships.\n"
            "- **Forecast:** estimate future values in ordered time-series data.\n"
            "- **Report:** export an analysis summary and annotated CSV."
        )
        st.stop()
else:
    try:
        uploaded_bytes = uploaded.getvalue()
        st.session_state["df"] = pd.read_csv(pd.io.common.BytesIO(uploaded_bytes))
        st.session_state["source"] = uploaded.name
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()

df = st.session_state["df"]
source = st.session_state["source"]
if df.empty:
    st.error("The dataset is empty.")
    st.stop()

dataset_signature = hashlib.sha256(
    pd.util.hash_pandas_object(df, index=True).values.tobytes()
    + "|".join(map(str, df.columns)).encode("utf-8")
).hexdigest()
if st.session_state.get("dataset_signature") != dataset_signature:
    for key in ("result", "analysis_config", "forecast_result"):
        st.session_state.pop(key, None)
    st.session_state["dataset_signature"] = dataset_signature

numeric = numeric_columns(df)


def looks_like_identifier(column: str, values: pd.Series) -> bool:
    """Suggest excluding ID-like columns from the default feature selection."""
    name = str(column).strip().lower().replace("-", "_").replace(" ", "_")
    named_as_id = (
        name in {"id", "index", "trial", "row", "record"}
        or name.endswith(("_id", "_index", "_number", "_no"))
        or name.startswith(("id_", "index_", "trial_"))
    )
    non_missing = values.dropna()
    mostly_unique = (
        len(non_missing) >= 10
        and non_missing.nunique() / len(non_missing) >= 0.9
    )
    sequential = (
        len(non_missing) >= 10
        and pd.api.types.is_numeric_dtype(non_missing)
        and non_missing.is_monotonic_increasing
        and non_missing.nunique() == len(non_missing)
    )
    return named_as_id or (mostly_unique and sequential)


suggested_features = [
    col for col in numeric if not looks_like_identifier(col, df[col])
]
if not suggested_features:
    suggested_features = numeric.copy()

st.markdown(
    f'<div class="ll-panel"><div class="ll-eyebrow">ACTIVE DATASET</div>'
    f'<strong>{source}</strong><span style="color:#64748b"> &nbsp;·&nbsp; {len(df):,} observations'
    f' &nbsp;·&nbsp; {len(df.columns):,} variables</span></div>',
    unsafe_allow_html=True,
)
overview, visuals, detection, correlation, insights_tab, forecasting, report_tab = st.tabs(
    ["Overview", "Data explorer", "Anomaly detection", "Correlation", "Insight Engine", "Predictive analysis", "Reports"]
)

with overview:
    st.markdown("### Workspace overview")
    st.caption("A quick read of dataset size, structure, and completeness.")
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{len(df):,}")
    b.metric("Columns", f"{len(df.columns):,}")
    c.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    d.metric("Numeric columns", len(numeric))

    summary = dataset_summary(df)
    e, f, g = st.columns(3)
    e.metric("Missing data", f"{summary['missing_percent']:.1f}%")
    f.metric("Duplicate rows", f"{summary['duplicate_rows']:,}")
    g.metric("Data dimensions", f"{summary['rows']:,} × {summary['columns']:,}")
    quality = build_quality_table(df)
    st.subheader("Data health")
    health_left, health_right = st.columns([1, 1.5])
    with health_left:
        health_data = pd.DataFrame({
            "Status": ["Present", "Missing"],
            "Cells": [
                int(df.size - df.isna().sum().sum()),
                int(df.isna().sum().sum()),
            ],
        })
        st.plotly_chart(
            px.pie(
                health_data,
                names="Status",
                values="Cells",
                hole=0.68,
                title="Cell completeness",
                color="Status",
                color_discrete_map={"Present": "#2563eb", "Missing": "#f59e0b"},
            ),
            use_container_width=True,
        )
    with health_right:
        st.markdown("#### Dataset quality by variable")
        quality_chart = quality.sort_values("Missing (%)", ascending=True).tail(12)
        st.plotly_chart(
            px.bar(
                quality_chart,
                x="Missing (%)",
                y="Column",
                orientation="h",
                title="Missing values by column",
                text="Missing (%)",
                color_discrete_sequence=["#2563eb"],
            ).update_layout(showlegend=False, yaxis_title="", xaxis_title="Missing values (%)"),
            use_container_width=True,
        )
    st.subheader("Column quality")
    st.dataframe(quality, use_container_width=True, hide_index=True)
    st.subheader("Data preview")
    st.dataframe(df.head(20), use_container_width=True)
    if numeric:
        st.subheader("Descriptive statistics")
        st.dataframe(df[numeric].describe().T, use_container_width=True)

with visuals:
    st.subheader("Explore your measurements")
    st.caption("Inspect distribution, spread, and pairwise relationships in the selected variables.")
    if not numeric:
        st.warning("No numeric columns found.")
    else:
        col = st.selectbox("Measurement variable", numeric, key="explorer_variable")
        plot_data = df[[col]].replace([np.inf, -np.inf], np.nan).dropna()
        if plot_data.empty:
            st.warning("This column has no finite numeric values to visualize.")
        else:
            values = plot_data[col]
            q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Mean", f"{values.mean():.4g}")
            m2.metric("Median", f"{median:.4g}")
            m3.metric("Std. deviation", f"{values.std():.4g}")
            m4.metric("IQR", f"{(q3 - q1):.4g}")
            left, right = st.columns(2)
            left.plotly_chart(
                px.histogram(
                    plot_data, x=col, nbins=35, marginal="rug",
                    title=f"Distribution of {col}",
                    color_discrete_sequence=["#2563eb"],
                ).update_layout(yaxis_title="Observations", xaxis_title=col),
                use_container_width=True,
            )
            right.plotly_chart(
                px.violin(
                    plot_data, y=col, box=True, points="outliers",
                    title=f"Spread and density of {col}",
                    color_discrete_sequence=["#0f766e"],
                ).update_layout(yaxis_title=col, xaxis_title=""),
                use_container_width=True,
            )
        st.divider()
        st.markdown("#### Relationship explorer")
        if len(numeric) >= 2:
            x, y = st.columns(2)
            x_col = x.selectbox("Horizontal axis", numeric, index=0, key="explorer_x")
            y_default = 1 if len(numeric) > 1 else 0
            y_col = y.selectbox("Vertical axis", numeric, index=y_default, key="explorer_y")
            if x_col == y_col:
                st.info("Choose two different variables to inspect their relationship.")
            else:
                scatter_data = df[[x_col, y_col]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(scatter_data) < 2:
                    st.warning("Not enough paired finite observations for a scatter plot.")
                else:
                    st.plotly_chart(
                        px.scatter(
                            scatter_data, x=x_col, y=y_col,
                            opacity=0.72,
                            title=f"{y_col} vs {x_col}",
                            color_discrete_sequence=["#2563eb"],
                        ),
                        use_container_width=True,
                    )
                    st.caption(
                        f"{len(scatter_data):,} paired observations shown. "
                        "The fitted line is descriptive and does not establish causation."
                    )
        else:
            st.info("Add at least two numeric variables to explore relationships.")

with detection:
    st.write(
        "Isolation Forest identifies observations that are unusual relative to "
        "the selected numeric features."
    )
    if len(numeric) == 0 or len(df) < 10:
        st.warning("At least one numeric column and 10 rows are required.")
    else:
        excluded = [col for col in numeric if col not in suggested_features]
        if excluded:
            st.caption(
                "Possible identifier columns are excluded from the default selection: "
                + ", ".join(map(str, excluded))
                + ". You can still select them if they are meaningful measurements."
            )
        features = st.multiselect(
            "Measurement features",
            numeric,
            default=suggested_features,
            help="Select measured variables. Avoid row numbers or sample IDs unless they are meaningful measurements.",
        )
        if st.button("Run anomaly detection", type="primary"):
            if not features:
                st.warning("Select at least one numeric measurement feature.")
            else:
                raw_matrix = df[features].replace([np.inf, -np.inf], np.nan)
                all_missing = raw_matrix.columns[raw_matrix.isna().all()].tolist()
                usable = [col for col in features if col not in all_missing]
                if all_missing:
                    st.warning(
                        "Skipped columns with no finite values: "
                        + ", ".join(map(str, all_missing))
                    )
                if not usable:
                    st.error("None of the selected columns contains usable numeric values.")
                else:
                    matrix = raw_matrix[usable].copy()
                    matrix = matrix.fillna(matrix.median())
                    varying = [col for col in usable if matrix[col].nunique(dropna=True) > 1]
                    if not varying:
                        st.error("Selected features have no variation after missing-value handling.")
                    else:
                        matrix = matrix[varying]
                        try:
                            model = IsolationForest(
                                contamination=float(contamination),
                                random_state=int(seed),
                                n_estimators=200,
                            )
                            labels = model.fit_predict(matrix)
                            scores = model.decision_function(matrix)
                            result = df.copy()
                            result["Anomaly status"] = np.where(
                                labels == -1, "Potential anomaly", "Typical"
                            )
                            result["Anomaly score"] = scores
                            st.session_state["result"] = result
                            st.session_state["analysis_config"] = {
                                "features": varying,
                                "contamination": float(contamination),
                                "seed": int(seed),
                            }
                        except ValueError as exc:
                            st.error(f"Could not run anomaly detection: {exc}")

        result = st.session_state.get("result")
        config = st.session_state.get("analysis_config", {})
        if result is not None and len(result) == len(df):
            flagged = result[result["Anomaly status"] == "Potential anomaly"]
            m1, m2 = st.columns(2)
            m1.metric("Potential anomalies", len(flagged))
            m2.metric("Flagged proportion", f"{len(flagged) / len(result) * 100:.1f}%")
            st.caption(
                "Anomaly score interpretation: lower (more negative) scores indicate "
                "observations that are more unusual according to this fitted model."
            )
            if config:
                st.caption("Features used: " + ", ".join(map(str, config.get("features", []))))
            score_left, score_right = st.columns([1, 1.4])
            with score_left:
                st.plotly_chart(
                    px.histogram(
                        result,
                        x="Anomaly score",
                        color="Anomaly status",
                        nbins=35,
                        title="Anomaly score distribution",
                        color_discrete_map={
                            "Potential anomaly": "#f59e0b",
                            "Typical": "#2563eb",
                        },
                    ).update_layout(
                        xaxis_title="Decision-function score (lower = more unusual)",
                        yaxis_title="Observations",
                    ),
                    use_container_width=True,
                )
            with score_right:
                st.markdown("#### Most unusual observations")
                st.caption("Sorted by the lowest anomaly score. Review these rows in their experimental context.")
                flagged_view = flagged.sort_values("Anomaly score", ascending=True)
                st.dataframe(
                    flagged_view.head(20),
                    use_container_width=True,
                    hide_index=True,
                )
            with st.expander("View all classified observations"):
                st.dataframe(result, use_container_width=True, hide_index=True)
            st.caption(
                "An anomaly flag is a candidate for human review, not proof of an error "
                "or an invalid experiment. Scores are relative to the selected features "
                "and fitted Isolation Forest model."
            )

with correlation:
    st.subheader("Correlation analysis")
    st.write(
        "Explore pairwise relationships between numeric variables. Correlation describes "
        "association; it does not establish causation."
    )
    if len(numeric) < 2:
        st.warning("At least two numeric columns are needed for correlation analysis.")
    else:
        corr_features = st.multiselect(
            "Variables to compare",
            numeric,
            default=numeric,
            key="correlation_features",
        )
        method = st.radio(
            "Correlation method",
            ["Pearson", "Spearman"],
            horizontal=True,
            help=(
                "Pearson measures linear association. Spearman measures monotonic "
                "association using ranks."
            ),
            key="correlation_method",
        )
        if len(corr_features) < 2:
            st.info("Select at least two numeric variables.")
        else:
            corr_data = df[corr_features].replace([np.inf, -np.inf], np.nan)
            corr = corr_data.corr(method=method.lower(), min_periods=3)
            st.plotly_chart(
                px.imshow(
                    corr,
                    text_auto=".2f",
                    zmin=-1,
                    zmax=1,
                    color_continuous_scale="RdBu_r",
                    aspect="auto",
                    title=f"{method} correlation matrix",
                ),
                use_container_width=True,
            )
            st.dataframe(corr.style.format("{:.3f}"), use_container_width=True)
            st.caption(
                "Values near +1 indicate positive association, near -1 negative association, "
                "and near 0 weak linear (Pearson) or monotonic (Spearman) association. "
                "Pairwise missing values are excluded."
            )


with insights_tab:
    st.subheader("Insight Engine")
    st.write("Evidence-based observations generated from the current dataset. These findings are descriptive prompts for review, not scientific conclusions.")
    current_anomaly_result = st.session_state.get("result")
    if current_anomaly_result is not None and len(current_anomaly_result) != len(df):
        current_anomaly_result = None
    findings = generate_insights(df, current_anomaly_result)
    st.caption(f"{len(findings)} finding(s) generated from the active dataset.")
    for finding in findings:
        with st.container(border=True):
            label = finding["category"]
            title = finding["title"]
            if finding["level"] == "warning":
                st.warning(f"**{label} · {title}**")
            elif finding["level"] == "success":
                st.success(f"**{label} · {title}**")
            else:
                st.info(f"**{label} · {title}**")
            st.write(finding["detail"])
            st.caption(f"Evidence: {finding['evidence']}")
    st.caption("Insight generation uses deterministic data checks and descriptive statistics. It does not infer causality or replace domain expertise.")

with forecasting:
    st.subheader("Time-series forecasting")
    st.write(
        "Forecast one numeric variable from its own previous observations. "
        "Rows must represent observations in chronological order."
    )
    if len(numeric) == 0:
        st.warning("No numeric target columns were found.")
    elif len(df) < 20:
        st.warning("At least 20 rows are recommended for this forecasting MVP.")
    else:
        date_candidates = []
        for column in df.select_dtypes(include=["object", "string"]).columns:
            parsed = pd.to_datetime(df[column], errors="coerce")
            if parsed.notna().mean() >= 0.8 and parsed.nunique() >= 5:
                date_candidates.append(column)

        time_options = ["Use current row order"] + date_candidates
        time_column = st.selectbox(
            "Time column",
            time_options,
            help="Choose a date/time column when available. Otherwise, the existing row order is used.",
        )
        target = st.selectbox("Variable to forecast", numeric, key="forecast_target")
        max_lags = min(20, max(2, len(df) // 4))
        lag_count = st.slider(
            "Number of previous observations (lags)",
            min_value=2,
            max_value=max_lags,
            value=min(5, max_lags),
        )
        horizon = st.slider(
            "Forecast horizon (future observations)",
            min_value=1,
            max_value=min(30, max(1, len(df) // 2)),
            value=min(5, min(30, max(1, len(df) // 2))),
        )

        if st.button("Run forecasting", type="primary"):
            st.session_state.pop("forecast_result", None)
            work = df.copy()
            time_is_datetime = time_column != "Use current row order"
            if time_is_datetime:
                work["_LabLens_time"] = pd.to_datetime(work[time_column], errors="coerce")
                work = work.dropna(subset=["_LabLens_time"]).sort_values(
                    "_LabLens_time", kind="stable"
                )
            else:
                work["_LabLens_time"] = np.arange(len(work))

            work["_LabLens_target"] = pd.to_numeric(work[target], errors="coerce")
            work["_LabLens_target"] = work["_LabLens_target"].replace(
                [np.inf, -np.inf], np.nan
            )
            work = work.dropna(subset=["_LabLens_target"]).reset_index(drop=True)
            values = work["_LabLens_target"].to_numpy(dtype=float)

            if len(values) <= lag_count + 10:
                st.error(
                    "Not enough valid observations after removing missing values. "
                    "Choose fewer lags or use a larger dataset."
                )
            else:
                lagged = pd.DataFrame({"target": values})
                for lag in range(1, lag_count + 1):
                    lagged[f"lag_{lag}"] = lagged["target"].shift(lag)
                lagged = lagged.dropna().reset_index(drop=True)

                split = int(len(lagged) * 0.8)
                train = lagged.iloc[:split]
                test = lagged.iloc[split:]
                if len(train) < 8 or len(test) < 2:
                    st.error("The dataset is too small for a reliable chronological holdout.")
                else:
                    feature_cols = [f"lag_{lag}" for lag in range(1, lag_count + 1)]
                    model = RandomForestRegressor(
                        n_estimators=200,
                        min_samples_leaf=2,
                        random_state=int(seed),
                        n_jobs=-1,
                    )
                    model.fit(train[feature_cols], train["target"])
                    test_predictions = model.predict(test[feature_cols])
                    baseline_predictions = test[feature_cols[0]].to_numpy()
                    mae = mean_absolute_error(test["target"], test_predictions)
                    rmse = float(np.sqrt(mean_squared_error(test["target"], test_predictions)))
                    baseline_mae = mean_absolute_error(test["target"], baseline_predictions)

                    history = list(values)
                    future_values = []
                    for _ in range(horizon):
                        row = pd.DataFrame(
                            [[history[-lag] for lag in range(1, lag_count + 1)]],
                            columns=feature_cols,
                        )
                        next_value = float(model.predict(row)[0])
                        future_values.append(next_value)
                        history.append(next_value)

                    if time_is_datetime:
                        times = work["_LabLens_time"]
                        deltas = times.diff().dropna()
                        positive_deltas = deltas[deltas > pd.Timedelta(0)]
                        if positive_deltas.empty:
                            future_index = [f"Future {i + 1}" for i in range(horizon)]
                        else:
                            step = positive_deltas.median()
                            future_index = [
                                times.iloc[-1] + step * (i + 1) for i in range(horizon)
                            ]
                    else:
                        future_index = [
                            f"Future {i + 1}" for i in range(horizon)
                        ]

                    forecast_table = pd.DataFrame({
                        "Forecast step": future_index,
                        f"Predicted {target}": future_values,
                    })
                    st.session_state["forecast_result"] = {
                        "table": forecast_table,
                        "target": target,
                        "time_column": time_column,
                        "lags": lag_count,
                        "horizon": horizon,
                        "mae": float(mae),
                        "rmse": float(rmse),
                        "baseline_mae": float(baseline_mae),
                        "test_actual": test["target"].to_numpy(),
                        "test_predicted": test_predictions,
                        "test_index": test.index.to_numpy(),
                        "history": values,
                        "time_is_datetime": time_is_datetime,
                    }

        forecast = st.session_state.get("forecast_result")
        if forecast is not None:
            st.markdown("#### Holdout evaluation")
            st.caption(
                "The final 20% of lagged observations were held out in chronological order. "
                "Metrics evaluate one-step-ahead predictions on this holdout."
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Random Forest MAE", f"{forecast['mae']:.4g}")
            m2.metric("Random Forest RMSE", f"{forecast['rmse']:.4g}")
            m3.metric("Naive baseline MAE", f"{forecast['baseline_mae']:.4g}")
            if forecast["mae"] < forecast["baseline_mae"]:
                improvement = (forecast["baseline_mae"] - forecast["mae"]) / forecast["baseline_mae"] * 100 if forecast["baseline_mae"] else 0.0
                st.success(
                    f"Random Forest reduced holdout MAE by {improvement:.1f}% compared with "
                    "the last-value baseline."
                )
            else:
                st.info(
                    "The last-value baseline performed as well as or better than Random Forest. "
                    "Treat the forecast cautiously."
                )

            st.markdown("#### Actual vs predicted on holdout")
            evaluation = pd.DataFrame({
                "Holdout observation": np.arange(1, len(forecast["test_actual"]) + 1),
                "Actual": forecast["test_actual"],
                "Random Forest": forecast["test_predicted"],
                "Last-value baseline": np.r_[forecast["test_actual"][0], forecast["test_actual"][:-1]],
            })
            evaluation_long = evaluation.melt(
                id_vars="Holdout observation",
                var_name="Series",
                value_name="Value",
            )
            st.plotly_chart(
                px.line(
                    evaluation_long,
                    x="Holdout observation",
                    y="Value",
                    color="Series",
                    title="Holdout: actual values and model predictions",
                    color_discrete_map={
                        "Actual": "#0f172a",
                        "Random Forest": "#2563eb",
                        "Last-value baseline": "#f59e0b",
                    },
                ),
                use_container_width=True,
            )
            st.caption(
                "The baseline predicts each holdout point using the immediately preceding "
                "observed value. This comparison is one-step-ahead, not the recursive future forecast."
            )

            historical = forecast["history"]
            display_count = min(100, len(historical))
            historical_frame = pd.DataFrame({
                "Step": list(range(len(historical) - display_count, len(historical))),
                "Value": historical[-display_count:],
                "Series": "Historical",
            })
            future_frame = pd.DataFrame({
                "Step": list(range(len(historical), len(historical) + len(forecast["table"]))),
                "Value": forecast["table"][f"Predicted {forecast['target']}"].to_numpy(),
                "Series": "Forecast",
            })
            chart_data = pd.concat([historical_frame, future_frame], ignore_index=True)
            st.plotly_chart(
                px.line(
                    chart_data,
                    x="Step",
                    y="Value",
                    color="Series",
                    markers=True,
                    title=f"Historical data and forecast: {forecast['target']}",
                ),
                use_container_width=True,
            )
            st.markdown("#### Future observations")
            st.dataframe(forecast["table"], use_container_width=True, hide_index=True)
            st.download_button(
                "Download forecast (.csv)",
                forecast["table"].to_csv(index=False).encode("utf-8"),
                "lablens_forecast.csv",
                "text/csv",
            )
            st.caption(
                "This is a univariate baseline forecast using lagged values and a Random Forest. "
                "It does not model external variables, seasonality explicitly, or prediction intervals. "
                "Forecast quality depends on data volume, ordering, and stability."
            )

with report_tab:
    result = st.session_state.get("result")
    config = st.session_state.get("analysis_config", {})
    lines = [
        "# LabLens analysis report",
        f"- Dataset: {source}",
        f"- Rows: {len(df)}",
        f"- Columns: {len(df.columns)}",
        f"- Numeric columns: {len(numeric)}",
        f"- Missing cells: {int(df.isna().sum().sum())}",
    ]
    findings_for_report = generate_insights(
        df,
        result if result is not None and len(result) == len(df) else None,
    )
    lines.append("")
    lines.append("## Evidence-based insights")
    for finding in findings_for_report:
        lines.append(
            f"- [{finding['category']}] {finding['title']}: "
            f"{finding['detail']} Evidence: {finding['evidence']}."
        )
    if result is not None and len(result) == len(df):
        anomaly_count = int((result["Anomaly status"] == "Potential anomaly").sum())
        lines += [
            f"- Potential anomalies: {anomaly_count}",
            "- Anomaly method: Isolation Forest",
            f"- Anomaly features: {', '.join(map(str, config.get('features', [])))}",
            "- Lower anomaly scores indicate more unusual observations.",
        ]
    else:
        lines.append("- Anomaly detection: not run for the current dataset")

    forecast = st.session_state.get("forecast_result")
    if forecast is not None:
        lines += [
            f"- Forecast target: {forecast['target']}",
            f"- Forecast horizon: {forecast['horizon']} observations",
            f"- Forecast model: Random Forest using {forecast['lags']} lags",
            f"- Forecast holdout MAE: {forecast['mae']:.6g}",
            f"- Forecast holdout RMSE: {forecast['rmse']:.6g}",
        ]
    report = "\n".join(lines)
    st.code(report, language="markdown")
    st.download_button(
        "Download report (.md)", report, "lablens_report.md", "text/markdown"
    )
    export = result if result is not None and len(result) == len(df) else df
    st.download_button(
        "Download dataset (.csv)",
        export.to_csv(index=False).encode("utf-8"),
        "lablens_analyzed_data.csv",
        "text/csv",
    )

st.divider()
st.caption(
    "LabLens MVP · Exploratory analysis only; anomaly flags and forecasts do not establish scientific validity."
)
