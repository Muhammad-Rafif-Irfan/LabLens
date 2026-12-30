import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="LabLens", page_icon="🔬", layout="wide")
st.title("🔬 LabLens")
st.subheader("Understand your experimental data, faster.")
st.caption("Profile, visualize, and inspect unusual observations in your dataset.")

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    contamination = st.slider("Expected anomaly proportion", 0.01, 0.20, 0.05, 0.01)
    seed = st.number_input("Random seed", 0, 9999, 42)

if uploaded is None:
    st.info("Upload a CSV file or load the sample dataset.")
    if st.button("Load sample dataset", type="primary"):
        st.session_state["df"] = pd.read_csv("data/sample_experiment.csv")
        st.session_state["source"] = "sample_experiment.csv"
    elif "df" not in st.session_state:
        st.markdown("### What you can do")
        st.markdown(
            "- **Profile:** inspect data types, missing values, and descriptive statistics.\n"
            "- **Visualize:** explore distributions and relationships.\n"
            "- **Detect:** flag unusual observations with Isolation Forest.\n"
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

# Clear previous results whenever the loaded dataset changes.
dataset_signature = hashlib.sha256(
    pd.util.hash_pandas_object(df, index=True).values.tobytes()
    + "|".join(map(str, df.columns)).encode("utf-8")
).hexdigest()
if st.session_state.get("dataset_signature") != dataset_signature:
    st.session_state.pop("result", None)
    st.session_state["dataset_signature"] = dataset_signature

numeric = df.select_dtypes(include=np.number).columns.tolist()


def looks_like_identifier(column: str, values: pd.Series) -> bool:
    """Suggest excluding ID-like columns from the default feature selection."""
    name = str(column).strip().lower().replace("-", "_").replace(" ", "_")
    id_tokens = ("id", "index", "trial", "sample_no", "sample_number", "row_no", "record")
    named_as_id = (
        name in {"id", "index", "trial", "row", "record"}
        or name.endswith(("_id", "_index", "_number", "_no"))
        or name.startswith(("id_", "index_", "trial_"))
    )
    non_missing = values.dropna()
    mostly_unique = len(non_missing) >= 10 and non_missing.nunique() / len(non_missing) >= 0.9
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

st.caption(f"Dataset: **{source}** · {len(df):,} rows · {len(df.columns):,} columns")
overview, visuals, detection, report_tab = st.tabs(
    ["Overview", "Visualize", "Anomaly detection", "Report"]
)

with overview:
    a, b, c, d = st.columns(4)
    a.metric("Rows", f"{len(df):,}")
    b.metric("Columns", f"{len(df.columns):,}")
    c.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    d.metric("Numeric columns", len(numeric))

    quality = pd.DataFrame({
        "Column": df.columns,
        "Type": [str(df[x].dtype) for x in df.columns],
        "Missing": [int(df[x].isna().sum()) for x in df.columns],
        "Missing (%)": [round(float(df[x].isna().mean() * 100), 2) for x in df.columns],
        "Unique": [int(df[x].nunique()) for x in df.columns],
    })
    st.subheader("Column quality")
    st.dataframe(quality, use_container_width=True, hide_index=True)
    st.subheader("Data preview")
    st.dataframe(df.head(20), use_container_width=True)
    if numeric:
        st.subheader("Descriptive statistics")
        st.dataframe(df[numeric].describe().T, use_container_width=True)

with visuals:
    if not numeric:
        st.warning("No numeric columns found.")
    else:
        col = st.selectbox("Numeric column", numeric)
        plot_data = df[[col]].replace([np.inf, -np.inf], np.nan).dropna()
        if plot_data.empty:
            st.warning("This column has no finite numeric values to visualize.")
        else:
            left, right = st.columns(2)
            left.plotly_chart(
                px.histogram(plot_data, x=col, nbins=30, title=f"Distribution: {col}"),
                use_container_width=True,
            )
            right.plotly_chart(
                px.box(plot_data, y=col, title=f"Spread: {col}"),
                use_container_width=True,
            )
        if len(numeric) >= 2:
            x = st.selectbox("X axis", numeric, index=0)
            y = st.selectbox("Y axis", numeric, index=1)
            if x != y:
                scatter_data = df[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
                if not scatter_data.empty:
                    st.plotly_chart(
                        px.scatter(scatter_data, x=x, y=y, title=f"{y} vs {x}"),
                        use_container_width=True,
                    )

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
                    medians = matrix.median()
                    matrix = matrix.fillna(medians)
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
            st.dataframe(result, use_container_width=True)
            st.caption(
                "An anomaly flag is a candidate for human review, not proof of an error "
                "or an invalid experiment."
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
    if result is not None and len(result) == len(df):
        anomaly_count = int((result["Anomaly status"] == "Potential anomaly").sum())
        lines += [
            f"- Potential anomalies: {anomaly_count}",
            "- Method: Isolation Forest",
            f"- Features: {', '.join(map(str, config.get('features', [])))}",
            f"- Expected anomaly proportion setting: {config.get('contamination', 'N/A')}",
            "- Score interpretation: lower scores indicate more unusual observations.",
            "- Interpretation: flagged rows require human review.",
        ]
    else:
        lines.append("- Anomaly detection: not run for the current dataset")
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
    "LabLens MVP · Exploratory analysis only; anomaly flags do not establish scientific validity."
)
