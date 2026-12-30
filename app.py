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
        st.markdown("- **Profile:** inspect data types, missing values, and descriptive statistics.")
        st.markdown("- **Visualize:** explore distributions and relationships.")
        st.markdown("- **Detect:** flag unusual observations with Isolation Forest.")
        st.markdown("- **Report:** export an analysis summary and annotated CSV.")
        st.stop()
else:
    try:
        st.session_state["df"] = pd.read_csv(uploaded)
        st.session_state["source"] = uploaded.name
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()

df = st.session_state["df"]
source = st.session_state["source"]
if df.empty:
    st.error("The dataset is empty.")
    st.stop()

numeric = df.select_dtypes(include=np.number).columns.tolist()
st.caption(f"Dataset: **{source}** · {len(df):,} rows · {len(df.columns):,} columns")
overview, visuals, detection, report_tab = st.tabs(["Overview", "Visualize", "Anomaly detection", "Report"])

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
        "Missing (%)": [round(float(df[x].isna().mean()*100), 2) for x in df.columns],
        "Unique": [int(df[x].nunique()) for x in df.columns]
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
        left, right = st.columns(2)
        left.plotly_chart(px.histogram(df.dropna(subset=[col]), x=col, nbins=30, title=f"Distribution: {col}"), use_container_width=True)
        right.plotly_chart(px.box(df.dropna(subset=[col]), y=col, title=f"Spread: {col}"), use_container_width=True)
        if len(numeric) >= 2:
            x = st.selectbox("X axis", numeric, index=0)
            y = st.selectbox("Y axis", numeric, index=1)
            if x != y:
                st.plotly_chart(px.scatter(df, x=x, y=y, title=f"{y} vs {x}"), use_container_width=True)

with detection:
    st.write("Isolation Forest identifies rows that are unusual relative to the selected numeric features.")
    if len(numeric) == 0 or len(df) < 10:
        st.warning("At least one numeric column and 10 rows are recommended.")
    else:
        features = st.multiselect("Features", numeric, default=numeric)
        if st.button("Run anomaly detection", type="primary") and features:
            matrix = df[features].replace([np.inf, -np.inf], np.nan)
            matrix = matrix.fillna(matrix.median()).fillna(0)
            if matrix.nunique().max() <= 1:
                st.warning("Selected features have no useful variation.")
            else:
                model = IsolationForest(contamination=contamination, random_state=int(seed), n_estimators=200)
                labels = model.fit_predict(matrix)
                result = df.copy()
                result["Anomaly status"] = np.where(labels == -1, "Potential anomaly", "Typical")
                result["Anomaly score"] = model.decision_function(matrix)
                st.session_state["result"] = result
        result = st.session_state.get("result")
        if result is not None:
            flagged = result[result["Anomaly status"] == "Potential anomaly"]
            m1, m2 = st.columns(2)
            m1.metric("Potential anomalies", len(flagged))
            m2.metric("Flagged proportion", f"{len(flagged)/len(result)*100:.1f}%")
            st.dataframe(result, use_container_width=True)
            st.caption("An anomaly flag is a candidate for human review, not proof of an error.")

with report_tab:
    result = st.session_state.get("result")
    lines = [
        "# LabLens analysis report", f"- Dataset: {source}", f"- Rows: {len(df)}",
        f"- Columns: {len(df.columns)}", f"- Numeric columns: {len(numeric)}",
        f"- Missing cells: {int(df.isna().sum().sum())}"
    ]
    if result is not None:
        lines += [f"- Potential anomalies: {int((result['Anomaly status'] == 'Potential anomaly').sum())}",
                  "- Method: Isolation Forest",
                  "- Interpretation: flagged rows require human review."]
    else:
        lines.append("- Anomaly detection: not run")
    report = "\n".join(lines)
    st.code(report, language="markdown")
    st.download_button("Download report (.md)", report, "lablens_report.md", "text/markdown")
    export = result if result is not None else df
    st.download_button("Download dataset (.csv)", export.to_csv(index=False).encode(), "lablens_analyzed_data.csv", "text/csv")

st.divider()
st.caption("LabLens MVP · Exploratory analysis only; anomaly flags do not establish scientific validity.")
